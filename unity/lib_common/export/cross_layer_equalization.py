"""テンソルごとの 8 ビット量子化で精度が落ちないよう、ONNX の重みのチャンネルごとの大きさをそろえる。

Unity の Inference Engine の 8 ビット量子化(ModelQuantizer の Uint8)は、重みのテンソル全体で 1 つの範囲
(最小〜最大)を使う。MobileNet 系では、BatchNorm を畳み込みに畳み込んだ重みの中に、1 つのチャンネルだけ
桁違いに大きいものができることがあり(分散がとても小さいチャンネル)、そのテンソルのほかのチャンネルが
ほぼ 0 に丸められてしまう。

Cross-Layer Equalization(Nagel et al. 2019 "Data-Free Quantization")で、つながった 2 つの畳み込み
(間は ReLU か何もなし)について、前の層の出力チャンネルを s で割り、次の層の入力チャンネルを s で掛けて、
チャンネルごとの大きさをそろえる。ReLU は正の数の掛け算と入れ替えられるので、fp32 の計算結果は変わらない。
実装は Qualcomm の AIMET(aimet-onnx)の equalize_model を使う。
"""

from __future__ import annotations

import onnx
from aimet_onnx.cross_layer_equalization import equalize_model


def equalize_onnx(src: str, dst: str) -> None:
    """src の ONNX に Cross-Layer Equalization をかけて dst に保存する(計算結果は src と同じ)。"""
    model = onnx.load(src)
    equalize_model(model)  # その場で書き換える
    onnx.save(model, dst)
