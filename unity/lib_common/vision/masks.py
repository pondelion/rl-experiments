# cv-experiments(コミット 54a6228)の lib_common/masks.py から写した。
"""マスクと COCO の RLE の変換。"""
import numpy as np
from pycocotools import mask as mask_utils


def mask_to_rle(mask: np.ndarray) -> dict:
    """0/1 のマスクを、JSON に書ける COCO 形式の RLE にする。

    Args:
        mask: (H, W) の bool または 0/1 の配列。

    Returns:
        {"size": [H, W], "counts": str} の辞書。
    """
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))  # pycocotools は列優先の並びを要求する
    rle["counts"] = rle["counts"].decode("ascii")  # bytes → str(JSON に書くため)
    return rle


def rle_to_mask(rle: dict) -> np.ndarray:
    """COCO 形式の RLE をマスクに戻す。

    Args:
        rle: {"size": [H, W], "counts": ...} の辞書。

    Returns:
        (H(縦), W(横)) の bool のマスク。
    """
    return mask_utils.decode(rle).astype(bool)
