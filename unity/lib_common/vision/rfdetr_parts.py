# cv-experiments(コミット 54a6228)の segmentation/instance_segmentation/lib_common/models/rfdetr_seg.py から写した。
"""GTR 系が使う、RF-DETR 系の部品(C2f・ChannelLayerNorm・マスクの head)。"""
import math
import timm
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from einops import rearrange, repeat
from torch import nn


D_MODEL = 256


class ChannelLayerNorm(nn.Module):
    """(B, C, h, w) のチャンネルの向きの LayerNorm(公式の backbone/projector.py の LayerNorm と同じ)。

    Args:
        channels: チャンネルの数 C。
        eps: 0 で割らないための小さい値。
    """

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """正規化する。

        Args:
            x: (B, C, h, w)。

        Returns:
            (B, C, h, w)。
        """
        return rearrange(self.norm(rearrange(x, "b c h w -> b h w c")), "b h w c -> b c h w")


class ConvLNSiLU(nn.Sequential):
    """畳み込み(bias なし)→ チャンネルの LayerNorm → SiLU(公式の ConvX を layer_norm=True・act="silu" で使ったもの)。

    Args:
        cin: 入力のチャンネルの数。
        cout: 出力のチャンネルの数。
        k: 畳み込みの大きさ。
    """

    def __init__(self, cin: int, cout: int, k: int):
        super().__init__(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), ChannelLayerNorm(cout), nn.SiLU(inplace=True))


class C2f(nn.Module):
    """YOLOv8 系の C2f のブロック(公式の backbone/projector.py の C2f。shortcut なし)。

    1×1 で 2 つに分け、片方を 3×3 の畳み込み 2 つの組に n 回通し、途中の結果を全部つなげて 1×1 で cout にする。

    Args:
        cin: 入力のチャンネルの数。
        cout: 出力のチャンネルの数。
        n: 3×3 の組の数(公式は 3)。
    """

    def __init__(self, cin: int, cout: int, n: int = 3):
        super().__init__()
        self.c = cout // 2
        self.cv1 = ConvLNSiLU(cin, 2 * self.c, 1)
        self.m = nn.ModuleList(nn.Sequential(ConvLNSiLU(self.c, self.c, 3), ConvLNSiLU(self.c, self.c, 3)) for _ in range(n))
        self.cv2 = ConvLNSiLU((2 + n) * self.c, cout, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """特徴を変える。

        Args:
            x: (B, cin, h, w)。

        Returns:
            (B, cout, h, w)。
        """
        y = list(self.cv1(x).split(self.c, dim=1))  # 2 つの (B, c, h, w)
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, dim=1))  # (B, (2+n)·c, h, w) -> (B, cout, h, w)


class DepthwiseConvBlock(nn.Module):
    """ConvNeXt 型のブロック(MLP なし。公式の heads/segmentation.py の DepthwiseConvBlock): 3×3 の depthwise 畳み込み →
    LayerNorm → Linear → GELU、残差。

    Args:
        dim: チャンネルの数。
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """通す。

        Args:
            x: (B, C, mh, mw)。

        Returns:
            (B, C, mh, mw)。
        """
        y = rearrange(self.dwconv(x), "b c h w -> b h w c")
        y = F.gelu(self.pwconv(self.norm(y)))
        return x + rearrange(y, "b h w c -> b c h w")


class MLPBlock(nn.Module):
    """LayerNorm → 4 倍に広げる MLP(GELU)、残差(公式の heads/segmentation.py の MLPBlock)。

    Args:
        dim: 次元。
    """

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """通す。

        Args:
            x: (..., dim)。

        Returns:
            (..., dim)。
        """
        return x + self.mlp(self.norm(x))


class SegmentationHead(nn.Module):
    """マスクの head(公式の heads/segmentation.py の SegmentationHead)。

    P4 を入力の 1/4 に拡大し、decoder の層ごとに DepthwiseConvBlock を 1 つずつ通した特徴(画素の特徴)と、クエリを
    MLPBlock に通した特徴の内積 + バイアス(1 つ)をマスクの値にする。学習では全部のクエリのマスクを作らず、
    画素の特徴とクエリの特徴を返す(割り当てたクエリの分だけ損失でマスクにする。全部作るとメモリに載らないため)。

    Args:
        layers: decoder の層の数(ブロックの数)。
        dim: 入力の特徴とクエリの次元(既定は D_MODEL)。
        stride: マスクを作る解像度の、入力に対する縮小の倍率(既定は公式と同じ 4。公式の mask_downsample_ratio)。
        mask_dim: マスクを作る画素の特徴の次元(None なら dim のまま。公式と同じ)。小さくすると、拡大する前の粗い解像度で
            1×1 の畳み込みで次元を落としてから拡大し、細かい解像度のブロックと内積をこの次元で計算する(解像度は変えずに、
            細かい解像度での計算を減らす。YOLACT・YOLO 系の原型のマスクが 32 チャンネルで作るのと同じ考え方。exp00104 の E2)。
    """

    def __init__(self, layers: int, dim: int = D_MODEL, stride: int = 4, mask_dim: int | None = None):
        super().__init__()
        self.stride = stride
        m = mask_dim or dim
        self.reduce = nn.Conv2d(dim, m, 1) if mask_dim else nn.Identity()  # 拡大する前に次元を落とす
        self.blocks = nn.ModuleList(DepthwiseConvBlock(m) for _ in range(layers))
        self.spatial_proj = nn.Conv2d(m, m, 1)
        self.query_block = MLPBlock(dim)
        self.query_proj = nn.Linear(dim, m)
        self.bias = nn.Parameter(torch.zeros(1))
        # True なら学習のとき、ブロックの途中の値を保存せず、勾配を計算するときに計算し直す(gradient checkpointing。
        # 計算の結果は同じで、GPU のメモリが減り、少し遅くなる。stride 4 の大きい特徴を層の数だけ通すので、メモリの多くを占める)
        self.checkpoint = False

    def parts(self, p4: torch.Tensor, queries: list[torch.Tensor], image_size: tuple[int, int],
              skip_blocks: bool = False, last_only: bool = False) -> list[dict]:
        """層ごとのマスクの材料(画素の特徴・クエリの特徴・バイアス)を作る。

        Args:
            p4: (B, C, h, w)。
            queries: 層ごとのクエリ (B, M, C) の並び(M = クエリの数)。
            image_size: 入力の (縦, 横)。
            skip_blocks: True ならブロックを通さない(two-stage の encoder の出力のマスク。queries は 1 つ)。
            last_only: True なら、ブロックは全部の層の分を通し(画素の特徴は層ごとに順に直していくため)、材料は最後の層の分だけ
                作る(推論では最後の層だけを使うので、結果は同じで計算が減る。exp00104 の E1)。

        Returns:
            層ごとの {"spatial": (B, C, mh, mw), "query": (B, M, C), "bias": (1,)}(last_only なら最後の層の 1 つだけ)。
        """
        size = (image_size[0] // self.stride, image_size[1] // self.stride)
        p4 = self.reduce(p4)  # mask_dim があれば (B, C, h, w) -> (B, m, h, w)
        spatial = p4 if p4.shape[-2:] == size else F.interpolate(p4, size=size, mode="bilinear", align_corners=False)
        out = []
        for i, q in enumerate(queries):
            if not skip_blocks:
                if self.checkpoint and self.training and torch.is_grad_enabled():
                    spatial = torch.utils.checkpoint.checkpoint(self.blocks[i], spatial, use_reentrant=False)
                else:
                    spatial = self.blocks[i](spatial)
            if last_only and i < len(queries) - 1:
                continue
            out.append({"spatial": self.spatial_proj(spatial), "query": self.query_proj(self.query_block(q)), "bias": self.bias})
        return out


def masks_from_parts(parts: dict) -> torch.Tensor:
    """マスクの材料から、全部のクエリのマスクの値を作る。

    Args:
        parts: SegmentationHead.parts の 1 つ。

    Returns:
        (B, M, mh, mw)。
    """
    return torch.einsum("bchw,bmc->bmhw", parts["spatial"], parts["query"]) + parts["bias"]
