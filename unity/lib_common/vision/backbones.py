# cv-experiments(コミット 54a6228)の segmentation/instance_segmentation/lib_common/backbones/__init__.py から、
# 階層型の timm の backbone(ConvNeXt など)の部分だけを写した(ViT の adapter・Swin などの特別な扱いは除いた)。
"""stride 8・16・32 の 3 段の特徴を出す timm の backbone を作る。"""
import timm
from torch import nn

STRIDES = (8, 16, 32)


def create_feature_backbone(name: str, pretrained: bool = True, img_size: int = 512,
                            strides: tuple[int, ...] = STRIDES) -> nn.Module:
    """stride 8・16・32 の 3 段(strides で stride 4 を足した 4 段にもできる)の特徴を出す timm の backbone を作る。

    Args:
        name: timm のモデルの名前(段ごとに解像度が違う階層型のもの)。
        pretrained: 学習済みの重みを読むか。
        img_size: 入力の一辺(元の実装との呼び出しの形をそろえるためだけに受け取る。階層型では使わない)。
        strides: 取り出す段の stride(細かい順)。

    Returns:
        features_only の timm のモデル(forward は段ごとの (B, C_l, H/s_l, W/s_l) の並び)。
    """
    reductions = timm.create_model(name, pretrained=False, features_only=True).feature_info.reduction()
    if len(set(reductions)) == 1:
        raise ValueError(f"{name} は全部の段が同じ解像度(素の ViT など)。この写しは階層型の backbone だけに対応する")
    out_indices = tuple(reductions.index(s) for s in strides)  # 段の番号は backbone によって違う(ConvNeXt は (1, 2, 3))
    return timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=out_indices)
