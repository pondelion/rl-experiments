"""exp00010 の学習の重み(best.pt)を、ブラウザ(ONNX Runtime Web の WebGPU)で動く ONNX に書き出す。

cv-experiments(コミット 54a6228)の segmentation/instance_segmentation/exp00301_export_runtime/export_onnx.py の GTR 系の部分を写した:
- 出力は logits (1, Q, K)(sigmoid の前)、boxes (1, Q, 4)(入力の中の 0〜1 の cx, cy, w, h)、masks (1, Q, S/4, S/4)(sigmoid の前)。
  最後の decoder の層(学習のときの評価と同じ。後処理は lib_common/vision/postprocess.py の rfdetr_to_predictions)
- WebGPU でシェーダーの準備が終わらない形の演算(3〜4 次元の行列の掛け算、5 次元の broadcast)を、書き出すときだけ同じ計算の別の形に
  差し替える(注意は頭ごとの 2 次元の行列の掛け算、deformable な注意の点の位置は 3 次元で計算)。学習のコードは変えない
- 入力は batch 1・S × S の固定。重みは 1 つのファイルに含める(ブラウザにはグラフのファイルだけ渡すため)

確認: results/gt_check の Unity の画像 1 枚を評価の変換にかけて入れ、PyTorch fp32 と ONNX Runtime(CPU)の出力の差の最大を出す。

使い方(リポジトリ直下で):
    .venv/bin/python -u unity/exp00010_greenhouse_tomato/export_onnx.py --run unity/exp00010_greenhouse_tomato/runs/<名前>
    (書き出し先は既定で runs/<名前>/model.onnx。runs/ は git に入れない)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))  # unity/(lib_common を読むため)
sys.path.insert(0, str(EXP_DIR))

from lib_common.vision.gtr_seg import GTRSeg, MSDeformableAttention  # noqa: E402
from lib_common.vision.rfdetr_parts import masks_from_parts  # noqa: E402
from lib_common.vision.transforms import eval_transforms  # noqa: E402
from train_seg import CLASSES, MODEL_KWARGS, SIZE  # noqa: E402


class GTRExport(nn.Module):
    """GTRSeg の推論の出力を、テンソル 3 つで返す形に包む。

    Args:
        model: 評価のときの GTRSeg(eval にしたもの)。
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """推論する。

        Args:
            images: 正規化した画像 (1, 3, S, S)。

        Returns:
            (クラスの値 (1, Q, K), 枠 (1, Q, 4), マスクの値 (1, Q, S/4, S/4))。
        """
        last = self.model(images)["layers"][-1]
        return last["logits"], last["boxes"], masks_from_parts(last["mask_parts"])


def mha_forward_2d(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *args, **kwargs):
    """nn.MultiheadAttention(batch_first)の forward を、頭ごとの 2 次元の行列の掛け算で計算する版(書き出しのときだけ差し替える)。

    推論のとき(マスクなし・batch 1)と計算は同じ。元の forward は ONNX で 3〜4 次元の行列の掛け算になり、WebGPU のシェーダーの
    準備が極端に遅い。GTR の encoder の AIFI と decoder の自己注意で使う。

    Args:
        query: (1, M, C)。
        key: (1, N, C)。
        value: (1, N, C)。
        *args: 元の forward の残りの引数(使わない。推論ではマスクなし)。
        **kwargs: 同上。

    Returns:
        (出力 (1, M, C), None)(元の forward の need_weights=False のときと同じ形)。
    """
    assert self.batch_first and query.shape[0] == 1 and kwargs.get("attn_mask") is None
    wq, wk, wv = self.in_proj_weight.chunk(3)  # 各 (C, C)
    bq, bk, bv = self.in_proj_bias.chunk(3)
    q, k, v = query[0] @ wq.T + bq, key[0] @ wk.T + bk, value[0] @ wv.T + bv  # (M, C), (N, C), (N, C)
    d = q.shape[-1] // self.num_heads
    heads = [torch.softmax(q[:, i * d:(i + 1) * d] @ k[:, i * d:(i + 1) * d].T * d ** -0.5, dim=-1)
             @ v[:, i * d:(i + 1) * d] for i in range(self.num_heads)]  # 頭ごとに (M, d)
    return self.out_proj(torch.cat(heads, dim=-1))[None], None  # (M, C) -> (1, M, C)


def deform_forward_low_rank(self, query: torch.Tensor, ref: torch.Tensor, values: list[torch.Tensor]) -> torch.Tensor:
    """GTR の MSDeformableAttention の forward で、点の位置を 3 次元のテンソルで計算する版(書き出しのときだけ差し替える)。

    元の forward と計算は同じ。元は位置を (B, M, 頭, P, 2) の 5 次元で、いくつもの軸を広げて(broadcast)掛け・足すが、
    WebGPU ではこの形の演算のシェーダーの準備が終わらない。(B·M, 頭·P, 2) の 3 次元で計算してから並べ替える。

    Args:
        query: (B, M, C)。
        ref: 参照の枠 (B, M, 4) cx, cy, w, h(0〜1)。
        values: 段ごとの特徴 [(B·heads, C/heads, h_l, w_l)]。

    Returns:
        (B, M, C)。
    """
    b, m, _ = query.shape
    off = rearrange(self.sampling_offsets(query), "b m (hp two) -> (b m) hp two", two=2)  # (B·M, 頭·P, 2)
    attn = rearrange(self.attention_weights(query), "b m (h p) -> b m h p", h=self.heads).softmax(-1)
    r = rearrange(ref, "b m four -> (b m) 1 four")  # (B·M, 1, 4)
    scale = self.point_scale.repeat(self.heads)[:, None] * self.offset_scale  # (頭·P, 1)
    loc = r[..., :2] + off * scale * r[..., 2:]  # (B·M, 頭·P, 2)
    grid = rearrange(2 * loc - 1, "(b m) (h p) two -> (b h) m p two", b=b, h=self.heads)  # grid_sample の座標(−1〜1)
    sampled = [F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False)
               for v, g in zip(values, grid.split(self.points, dim=2))]  # 段ごとに (B·h, c, M, P_l)
    sampled = torch.cat(sampled, dim=-1)  # (B·h, c, M, P)
    w = rearrange(attn, "b m h p -> (b h) 1 m p")
    out = (sampled * w).sum(-1)  # (B·h, c, M)
    return rearrange(out, "(b h) c m -> b m (h c)", b=b)


def main() -> None:
    """書き出しと、出力の一致の確認。"""
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True, help="学習の出力のフォルダ(runs/<名前>)。best.pt を読む")
    p.add_argument("--out", type=Path, default=None, help="書き出す ONNX のパス(省略すると runs/<名前>/model.onnx)")
    p.add_argument("--check-image", type=Path, default=EXP_DIR / "results" / "gt_check" / "00000_raw.jpg")
    p.add_argument("--opset", type=int, default=18)
    a = p.parse_args()

    ck = torch.load(a.run / "best.pt", map_location="cpu", weights_only=False)
    gtr = GTRSeg(len(CLASSES), ck["args"]["backbone"], encoder="hybrid", **MODEL_KWARGS)
    gtr.load_state_dict(ck["model"])
    model = GTRExport(gtr.eval()).eval()
    nn.MultiheadAttention.forward = mha_forward_2d
    MSDeformableAttention.forward = deform_forward_low_rank
    out = a.out or a.run / "model.onnx"

    rgb = cv2.cvtColor(cv2.imread(str(a.check_image)), cv2.COLOR_BGR2RGB)
    x = eval_transforms(SIZE)(image=rgb)["image"][None].float()  # (1, 3, S, S)
    with torch.no_grad():
        ref = [t.numpy() for t in model(x)]
    torch.onnx.export(model, (x,), str(out), dynamo=True, opset_version=a.opset, input_names=["images"],
                      output_names=["logits", "boxes", "masks"], external_data=False)
    print(f"書き出した: {out}({out.stat().st_size / 1e6:.1f}MB。step {ck['step']}、val の mask AP {ck['val_mask_AP']:.3f})", flush=True)

    import onnxruntime as ort
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"images": x.numpy()})
    # クエリはクラスの値の最大の大きい順に上位 100 個を並べて比べる(同点に近い候補の順の入れ替わりで、同じ予測が別の順に並ぶため)
    order_r, order_g = (np.argsort(-o[0][0].max(-1))[:100] for o in (ref, got))
    diffs = {n: float(np.abs(g[0][order_g] - r[0][order_r]).max()) for n, g, r in zip(["logits", "boxes", "masks"], got, ref)}
    print(f"PyTorch と ONNX Runtime(CPU)の出力の差の最大(上位 100 個のクエリ): {diffs}", flush=True)


if __name__ == "__main__":
    main()
