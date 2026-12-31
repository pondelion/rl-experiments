"""段 2 の深度のモデル(best.pt)を、ブラウザ(ONNX Runtime Web)で動く ONNX に書き出し、重みを INT8 にする(Web のデモの推定の深度用)。

- 入力 rgb (256, 256, 3) uint8: Unity の RGB24 の読み出しのまま(行は下から)。中で上下を反転し(学習の画像は 0 行目が一番上)、0〜1 にする
- 出力 depth (256, 256) float32 [m]: 物の外を 0 にした深度(train_depth.predict と同じ)。行は下から(Unity の深度と同じ向き)に戻す
- 量子化: exp00010 の quantize_onnx.quantize_weights を写したもの(畳み込み・行列の掛け算の重みを出力のチャンネルごとの対称な INT8 にし、
  DequantizeLinear で fp32 に戻して使う。使う側は session.disable_quant_qdq = 1)
- 確かめ: test のキャッシュの画像で、PyTorch(評価と同じ bf16)・ONNX fp32・ONNX INT8 の深度の誤差を並べる。
  --write-pred を付けると、INT8 の ONNX で test の全ての視点の深度を推定して depth_pred_<名前>_int8.npy に書く(eval_recon.py で形の誤差を測るため)

    .venv/bin/python -u unity/exp00011_nbv_reconstruction/export_depth_onnx.py --name depth_cnxtt_dinov3_stream_60k --write-pred
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from einops import rearrange
from torch import nn

from onnx import helper, numpy_helper

import train_depth as T


# 量子化の 2 つの関数は exp00010 の quantize_onnx.py から写した(import すると、両方の実験の stream.py の名前がぶつかるため)
def channel_axis(node: onnx.NodeProto, ndim: int) -> int | None:
    """重み(入力の 2 番目)の、出力のチャンネルの軸(量子化しない演算なら None)。"""
    if node.op_type == "Conv":
        return 0
    if node.op_type == "ConvTranspose":
        return 1
    if node.op_type == "MatMul":
        return ndim - 1
    if node.op_type == "Gemm":
        trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
        return 0 if trans_b else 1
    return None


def quantize_weights(model: onnx.ModelProto, min_size: int = 1024) -> tuple[int, int]:
    """モデルの重みをその場で INT8 + DequantizeLinear に書き換え、(INT8 にした重みの数, その要素の数) を返す。"""
    graph = model.graph
    inits = {t.name: t for t in graph.initializer}
    done, new_nodes, count, elems = set(), [], 0, 0
    for node in graph.node:
        if len(node.input) < 2 or node.input[1] in done or node.input[1] not in inits:
            continue
        w_init = inits[node.input[1]]
        if w_init.data_type != onnx.TensorProto.FLOAT or len(w_init.dims) < 2:
            continue
        axis = channel_axis(node, len(w_init.dims))
        w = numpy_helper.to_array(w_init)
        if axis is None or w.size < min_size:
            continue
        # 出力のチャンネルごとの scale: 軸以外の向きの絶対値の最大 / 127
        others = tuple(i for i in range(w.ndim) if i != axis)
        scale = (np.abs(w).max(axis=others) / 127.0).astype(np.float32)  # (チャンネルの数,)
        scale[scale == 0] = 1.0
        shape = [1] * w.ndim
        shape[axis] = -1
        q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)
        name = node.input[1]
        graph.initializer.remove(w_init)
        graph.initializer.extend([numpy_helper.from_array(q, name + "_int8"),
                                  numpy_helper.from_array(scale, name + "_scale"),
                                  numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), name + "_zero")])
        new_nodes.append(helper.make_node("DequantizeLinear", [name + "_int8", name + "_scale", name + "_zero"], [name],
                                          axis=axis, name=name + "_dequantize"))
        done.add(name)
        count += 1
        elems += w.size
    for i, n in enumerate(new_nodes):  # 重みを使う演算より前に置く(入力は初期値だけなので先頭でよい)
        graph.node.insert(i, n)
    return count, elems


class Exportable(nn.Module):
    """Unity の画像(行は下から、uint8)→ 物の外を 0 にした深度(行は下から)。"""

    def __init__(self, model: T.DepthNet):
        super().__init__()
        self.model = model

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        # (H, W, 3) uint8、行は下から → (1, 3, H, W) 0〜1、0 行目が一番上
        x = rearrange(torch.flip(rgb, dims=[0]).float() / 255, "h w c -> 1 c h w")
        mask, depth, _ = self.model(x)
        out = torch.where(mask[0, 0] > 0, depth[0, 0], torch.zeros_like(depth[0, 0]))   # (H, W)
        return torch.flip(out, dims=[0])


def session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.add_session_config_entry("session.disable_quant_qdq", "1")   # ブラウザの Worker と同じ設定
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def run_onnx(sess: ort.InferenceSession, rgb: np.ndarray) -> np.ndarray:
    """rgb (N, H, W, 3)(0 行目が一番上)→ 深度 (N, H, W)(0 行目が一番上)。Unity と同じ向きにして入れ、出力を戻す。"""
    return np.stack([sess.run(["depth"], {"rgb": np.ascontiguousarray(im[::-1])})[0][::-1] for im in rgb])


def errors(pred: np.ndarray, gt: np.ndarray) -> dict:
    """物の外を 0 にした深度の誤差 [mm](どちらかが物の画素)と、マスクの IoU(train_depth.evaluate と同じ定義)。"""
    pm, gm = pred > 0, gt > 0
    union = pm | gm
    return {"masked_depth_mae_mm": round(float(np.abs(pred - gt)[union].mean() * 1000), 2),
            "mask_iou": round(float((pm & gm).sum() / union.sum()), 4)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="depth_cnxtt_dinov3_stream_60k")
    p.add_argument("--write-pred", action="store_true")
    args = p.parse_args()
    run = T.HERE / "runs" / args.name
    model = T.DepthNet(pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu")["model"])
    model.eval()
    fp32, int8 = run / "depth_fp32.onnx", run / "depth_int8.onnx"
    torch.onnx.export(Exportable(model), (torch.zeros(256, 256, 3, dtype=torch.uint8),), str(fp32),
                      input_names=["rgb"], output_names=["depth"], opset_version=17, dynamo=False)
    m = onnx.load(str(fp32))
    n, elems = quantize_weights(m)
    onnx.save(m, str(int8))
    print(f"INT8 にした重み {n} 個({elems / 1e6:.1f} M 要素)、fp32 {fp32.stat().st_size / 1e6:.1f} MB → INT8 {int8.stat().st_size / 1e6:.1f} MB", flush=True)

    # 確かめ: test の 100 物 × 最初の 8 視点
    d = T.DATA / "test"
    rgb = np.load(d / "rgb.npy", mmap_mode="r")
    gt = np.load(d / "depth.npy", mmap_mode="r")
    pt = np.load(d / f"depth_pred_{args.name}.npy", mmap_mode="r")
    rgb8, gt8, pt8 = (np.asarray(a[:, :8]).reshape(-1, *a.shape[2:]) for a in (rgb, gt, pt))
    gt8 = gt8.astype(np.float32)
    res = {"PyTorch(bf16)": errors(pt8.astype(np.float32), gt8)}
    for label, path in (("ONNX fp32", fp32), ("ONNX INT8", int8)):
        t = time.time()
        res[label] = errors(run_onnx(session(path), rgb8), gt8)
        res[label]["cpu_ms_per_image"] = round((time.time() - t) / len(rgb8) * 1000, 1)
    for k, v in res.items():
        print(k, v, flush=True)

    if args.write_pred:
        sess = session(int8)
        pred = np.stack([run_onnx(sess, np.asarray(rgb[i])) for i in range(rgb.shape[0])]).astype(np.float16)
        np.save(d / f"depth_pred_{args.name}_int8.npy", pred)
        print("wrote", pred.shape, flush=True)


if __name__ == "__main__":
    main()
