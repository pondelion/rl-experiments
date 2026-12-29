"""exp00010: export_onnx.py で書き出した fp32 の ONNX の重みだけを INT8 にして、ブラウザのデモ用に小さくする(計算は fp32 のまま)。

量子化のやり方は cv-experiments(コミット 4c2a51c)の segmentation/instance_segmentation/exp00302_quantization/quantize_weights.py を写した:
畳み込み・行列の掛け算の重み(2 次元以上・1,024 要素以上)を出力のチャンネルごとの対称な INT8 にし、DequantizeLinear で fp32 に戻して使う。
使う側はセッションの設定 session.disable_quant_qdq = 1 で、戻す計算を読み込むときに 1 回だけにする(site/vision/lib/ort_worker.js に入れてある)。

--check-real を付けると、fp32 と INT8 の ONNX を ONNX Runtime(CPU)で実写の val(eval_real.py と同じ 150 枚)に通し、
mask・box の AP(3 クラスとクラスを無視)を並べて出す(後処理と AP の計算は eval_real.py と同じ)。

使い方(リポジトリ直下で):
    .venv/bin/python -u unity/exp00010_greenhouse_tomato/quantize_onnx.py --onnx <fp32 の ONNX> --out <INT8 の ONNX> [--check-real]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).parent))
import eval_real as R  # noqa: E402
import train_seg as T  # noqa: E402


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


def evaluate_onnx(path: Path, images: list[np.ndarray], gt) -> dict:
    """ONNX を ONNX Runtime(CPU)で 1 枚ずつ動かし、eval_real.py と同じ後処理・AP の計算で測る。"""
    so = ort.SessionOptions()
    so.add_session_config_entry("session.disable_quant_qdq", "1")  # ブラウザの Worker と同じ設定
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    tf, preds = T.eval_transforms(T.SIZE), []
    for k, rgb in enumerate(images):
        x = tf(image=rgb)["image"][None].numpy()  # (1, 3, S, S) 評価と同じ変換
        logits, boxes, masks = (torch.from_numpy(o) for o in sess.run(["logits", "boxes", "masks"], {"images": x}))
        preds += T.rfdetr_to_predictions(logits, boxes, masks, [{"image_id": k, "orig_size": rgb.shape[:2]}], pad_size=T.SIZE)
    seg = [{k: v for k, v in q.items() if k != "bbox"} for q in preds]
    box = [{k: v for k, v in q.items() if k != "segmentation"} for q in preds]
    g1, p1 = R.agnostic(gt, preds)
    res = {"mask": T.coco_ap(gt, seg, "segm")["AP"], "box": T.coco_ap(gt, box, "bbox")["AP"]}
    classes = T.CLASSES
    T.CLASSES = ["tomato"]
    res |= {"mask_agnostic": T.coco_ap(g1, [{k: v for k, v in q.items() if k != "bbox"} for q in p1], "segm")["AP"]}
    T.CLASSES = classes
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=Path, required=True, help="fp32 の ONNX(export_onnx.py で書き出したもの)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check-real", action="store_true")
    a = p.parse_args()
    model = onnx.load(str(a.onnx))
    count, elems = quantize_weights(model)
    onnx.save(model, str(a.out))
    onnx.checker.check_model(str(a.out))
    print(f"重みを INT8 にした: {a.out}({a.out.stat().st_size / 1e6:.1f}MB、{count} 個の重み・{elems / 1e6:.1f}M 要素)", flush=True)
    if a.check_real:
        images, gt = R.load_real("val", 150, 1280)
        res = {name: evaluate_onnx(path, images, gt) for name, path in [("fp32", a.onnx), ("int8", a.out)]}
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
