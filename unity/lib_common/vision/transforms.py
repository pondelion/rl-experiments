# cv-experiments(コミット 54a6228)の segmentation/instance_segmentation/lib_common/transforms.py から写した。
"""学習の変換(LSJ + 左右の反転)と評価の変換(長い辺を S にそろえて右と下を埋める)。"""
import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2


MEAN = (0.485, 0.456, 0.406)


STD = (0.229, 0.224, 0.225)


def _pad(size: int) -> A.PadIfNeeded:
    """S × S に足りない所を、左上に寄せて 0 で埋める変換を作る(画像もマスクも)。

    Args:
        size: 入力の一辺の画素数 S。

    Returns:
        A.PadIfNeeded。
    """
    return A.PadIfNeeded(min_height=size, min_width=size, position="top_left", border_mode=cv2.BORDER_CONSTANT,
                         fill=0, fill_mask=0)


def train_transforms(size: int = 512, scale_range: tuple[float, float] = (0.1, 2.0)) -> A.Compose:
    """学習の変換(LSJ + 左右の反転)。

    Args:
        size: 入力の一辺の画素数 S。
        scale_range: 長い辺を S の何倍にするかの範囲(Mask2Former の LSJ は 0.1〜2.0)。

    Returns:
        A.Compose。呼ぶと {"image": (3, S, S) の float32 の tensor, "masks": (物体の数, S, S) の tensor} を返す。
    """
    # 長い辺の候補を 1 画素刻みで並べ、その中からランダムに選ばせる(拡大縮小を 1 回で済ませる)
    sizes = list(range(max(1, round(size * scale_range[0])), round(size * scale_range[1]) + 1))
    return A.Compose([
        A.LongestMaxSize(max_size=sizes, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST),
        _pad(size),
        A.RandomCrop(height=size, width=size),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


def eval_transforms(size: int = 512) -> A.Compose:
    """評価の変換(長い辺を S にそろえて、右と下を埋める)。

    Args:
        size: 入力の一辺の画素数 S。

    Returns:
        A.Compose(返り値は train_transforms と同じ形)。
    """
    return A.Compose([
        A.LongestMaxSize(max_size=size, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST),
        _pad(size),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])
