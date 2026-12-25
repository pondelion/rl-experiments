"""学習した方策の ONNX に Cross-Layer Equalization をかけ、Unity の 8 ビット量子化で崩れにくい ONNX を作る。

確かめること(ONNX Runtime の CPU、観測の画像を --obs で渡したとき):
- fp32 のまま: 元の ONNX と、最も確率が高い行動が一致するか(計算は同じはず)
- Unity と同じ 8 ビット量子化(重みのテンソルごとに最小〜最大を 0〜255)をかけたとき: 元の fp32 との行動の一致率が、
  CLE の前後でどう変わるか

使い方:
    .venv/bin/python unity/exp00002_fps_targets/equalize_for_quantization.py \
        --src unity/exp00002_fps_targets/runs/mnv4s_ppo/policy_best.onnx \
        --dst unity/exp00002_fps_targets/runs/mnv4s_ppo/policy_best_cle.onnx [--obs 観測の .npy]
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib_common.export.cross_layer_equalization import equalize_onnx  # noqa: E402


def unity_uint8(model: onnx.ModelProto) -> onnx.ModelProto:
    """Inference Engine の Uint8 の量子化(QuantizeConstantsPass と同じ式)を、ONNX の定数にかけて戻した模型。"""
    model = copy.deepcopy(model)
    inits = {i.name: i for i in model.graph.initializer}
    names = set()
    for node in model.graph.node:
        if node.op_type in ("Conv", "Gemm", "MatMul", "Gather"):
            names |= {x for x in node.input if x in inits and numpy_helper.to_array(inits[x]).dtype == np.float32}
    for init in model.graph.initializer:
        if init.name not in names:
            continue
        x = numpy_helper.to_array(init)
        mn, mx = float(x.min()), float(x.max())
        scale = (max(0.0, mx) - min(0.0, mn)) / 255
        zero = np.clip(round(-mn / scale), 0, 255)
        q = np.clip(np.round(x / scale) + zero, 0, 255)
        init.CopyFrom(numpy_helper.from_array(((q - zero) * scale).astype(np.float32), init.name))
    return model


def greedy_actions(model: onnx.ModelProto, obs: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    masks = np.ones((len(obs), 13), np.float32)
    return session.run(["deterministic_discrete_actions"], {"obs_0": obs, "action_masks": masks})[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--obs", help="観測の画像 (N, 3, 84, 84) の uint8 の .npy(確かめるときだけ)")
    args = parser.parse_args()

    equalize_onnx(args.src, args.dst)
    if args.obs is None:
        return
    obs = np.load(args.obs).astype(np.float32) / 255
    src, dst = onnx.load(args.src), onnx.load(args.dst)
    ref = greedy_actions(src, obs)
    for name, model in [("fp32 CLE", dst), ("uint8 (CLE なし)", unity_uint8(src)), ("uint8 (CLE あり)", unity_uint8(dst))]:
        agree = greedy_actions(model, obs) == ref
        print(f"{name}: 4 つの枝すべて一致 {agree.all(1).mean():.3f}、枝ごと {agree.mean(0).round(3).tolist()}")


if __name__ == "__main__":
    main()
