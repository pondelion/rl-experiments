"""段 2: 1 枚の RGB から、物の範囲(マスク)・深度・法線を推定するモデルを、Unity の正解で学ぶ(画像は保存せず Unity から受けながら学ぶ)。

モデル: timm の ConvNeXt-T(DINOv3 の事前学習)の stride 4〜32 の 4 段の特徴を FPN のように上から足し合わせ、stride 4 の特徴から
マスク(1)・深度 [m](1)・法線(3、カメラ座標の単位ベクトル)を出して入力の解像度に拡大する。
学習のデータ: 学習・評価の物と重ならない seed(1000001 から)の物を、ランダムな視点(方位角 0〜360 度・仰角 5〜75 度・距離 1.7〜1.9 m)
から 256 px で撮る。受けた画像は直近 buffer 枚を溜めて、そこからミニバッチを取る(exp00010 と同じ受け方)。
損失: マスクの BCE + 正解の物の画素での深度の L1 [m] × 10 + 正解の物の画素(端を除く)での法線の (1 − cos)。
法線の正解は正解の深度を 3D に戻した点の隣どうしの差の外積から作る(Unity から法線は受けない)。
評価(val・test のキャッシュの 100 物 × 8 視点): 物の外を 0 にした推定の深度と正解の深度の差の平均 [mm](どちらかが物の画素)、
マスクの IoU、正解の物の画素での深度の誤差 [mm]・法線の角度の誤差 [度]。val の物の外を 0 にした深度の誤差が最も小さいときの重みを残す。
    .venv/bin/python -u unity/exp00011_nbv_reconstruction/train_depth.py --name depth_cnxtt_dinov3_stream_30k
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib_common.run_log import log  # noqa: E402
from lib_common.vision.backbones import create_feature_backbone  # noqa: E402

import common as C  # noqa: E402
from stream import UnityPool  # noqa: E402

HERE = Path(__file__).parent
DATA = HERE.parent / "data" / "exp00011"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DepthNet(nn.Module):
    """RGB (B, 3, H, W) → マスクのロジット (B, 1, H, W)、深度 [m] (B, 1, H, W)、法線 (B, 3, H, W)。"""

    def __init__(self, backbone: str = "convnext_tiny.dinov3_lvd1689m", dim: int = 128, pretrained: bool = True):
        super().__init__()
        self.backbone = create_feature_backbone(backbone, pretrained=pretrained, strides=(4, 8, 16, 32))
        chs = self.backbone.feature_info.channels()
        self.lateral = nn.ModuleList(nn.Conv2d(c, dim, 1) for c in chs)
        self.fuse = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GroupNorm(8, dim), nn.GELU(),
                                  nn.Conv2d(dim, dim, 3, padding=1), nn.GroupNorm(8, dim), nn.GELU())
        self.head = nn.Conv2d(dim, 5, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = self.backbone((x - MEAN.to(x.device)) / STD.to(x.device))   # stride 4, 8, 16, 32 の特徴
        y = self.lateral[-1](feats[-1])
        for f, lat in zip(reversed(feats[:-1]), reversed(self.lateral[:-1])):   # 粗い段から順に 2 倍にして足す
            y = F.interpolate(y, size=f.shape[-2:], mode="bilinear", align_corners=False) + lat(f)
        out = F.interpolate(self.head(self.fuse(y)), size=x.shape[-2:], mode="bilinear", align_corners=False)
        mask, depth, normal = out[:, :1], C.DIST + out[:, 1:2], F.normalize(out[:, 2:], dim=1)   # 深度は物の中心までの距離を基準に
        return mask, depth, normal


def depth_normals(depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """深度 (B, H, W) [m] から、カメラ座標の法線 (B, 3, H, W) と、使える画素の印 (B, H, W)(自分と右・下の画素が物)を作る。"""
    B, H, W = depth.shape
    eye = torch.eye(4, device=depth.device).expand(B, 4, 4)
    _, dirs = C.pixel_rays(eye, H)                                  # カメラ座標の光線 (B, H, W, 3)
    p = depth[..., None] * dirs
    dx, dy = p[:, :-1, 1:] - p[:, :-1, :-1], p[:, 1:, :-1] - p[:, :-1, :-1]
    n = F.normalize(torch.cross(dy, dx, dim=-1), dim=-1)           # カメラの方を向く(z > 0)向き
    obj = depth > 0
    ok = obj[:, :-1, :-1] & obj[:, :-1, 1:] & obj[:, 1:, :-1]
    ok &= (p[:, :-1, 1:, 2] - p[:, :-1, :-1, 2]).abs().lt(0.05) & (p[:, 1:, :-1, 2] - p[:, :-1, :-1, 2]).abs().lt(0.05)  # 段差を除く
    normals = F.pad(rearrange(n, "b h w c -> b c h w"), (0, 1, 0, 1))
    return normals, F.pad(ok, (0, 1, 0, 1))


def losses(model: DepthNet, rgb: torch.Tensor, depth: torch.Tensor) -> dict:
    mask_logit, d_pred, n_pred = model(rgb)
    gt_mask = depth > 0
    n_gt, n_ok = depth_normals(depth)
    l_mask = F.binary_cross_entropy_with_logits(mask_logit[:, 0], gt_mask.float())
    l_depth = (d_pred[:, 0] - depth).abs()[gt_mask].mean() * 10
    l_normal = (1 - (n_pred * n_gt).sum(1))[n_ok].mean()
    return {"loss": l_mask + l_depth + l_normal, "mask": l_mask, "depth": l_depth, "normal": l_normal}


@torch.no_grad()
def predict(model: DepthNet, rgb: np.ndarray, batch: int = 64) -> np.ndarray:
    """RGB (N, H, W, 3) uint8 → 物の外を 0 にした推定の深度 (N, H, W) float32 [m]。"""
    model.eval()
    out = []
    for s in range(0, len(rgb), batch):
        x = rearrange(torch.from_numpy(np.ascontiguousarray(rgb[s:s + batch])).cuda().float() / 255, "b h w c -> b c h w")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m, d, _ = model(x)
        out.append(torch.where(m[:, 0] > 0, d[:, 0].float(), 0).cpu().numpy())
    model.train()
    return np.concatenate(out)


class EvalSet:
    """キャッシュの物 × 決まった 8 視点の RGB・深度。"""

    def __init__(self, split: str, views_per_obj: int = 8):
        rng = np.random.default_rng(0)
        rgb = np.load(DATA / split / "rgb.npy", mmap_mode="r")
        depth = np.load(DATA / split / "depth.npy", mmap_mode="r")
        sel = [(i, v) for i in range(rgb.shape[0]) for v in rng.choice(C.N_VIEWS, views_per_obj, replace=False)]
        self.rgb = np.stack([rgb[i, v] for i, v in sel])
        self.depth = np.stack([depth[i, v] for i, v in sel]).astype(np.float32)


@torch.no_grad()
def evaluate(model: DepthNet, es: EvalSet) -> dict:
    model.eval()
    agg = {"masked_depth_mae_mm": [], "mask_iou_i": [], "mask_iou_u": [], "depth_mae_mm": [], "normal_deg": []}
    for s in range(0, len(es.rgb), 64):
        x = rearrange(torch.from_numpy(es.rgb[s:s + 64]).cuda().float() / 255, "b h w c -> b c h w")
        gt = torch.from_numpy(es.depth[s:s + 64]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m, d, n = model(x)
        m, d, n = m[:, 0].float() > 0, d[:, 0].float(), n.float()
        g = gt > 0
        union = m | g
        dm = torch.where(m, d, 0)
        agg["masked_depth_mae_mm"].append(((dm - gt).abs() * 1000)[union].cpu())
        agg["mask_iou_i"].append((m & g).sum().cpu()); agg["mask_iou_u"].append(union.sum().cpu())
        agg["depth_mae_mm"].append(((d - gt).abs() * 1000)[g].cpu())
        n_gt, ok = depth_normals(gt)
        agg["normal_deg"].append(torch.rad2deg(torch.arccos((n * n_gt).sum(1).clamp(-1, 1)))[ok].cpu())
    model.train()
    return {"masked_depth_mae_mm": round(torch.cat(agg["masked_depth_mae_mm"]).mean().item(), 2),
            "mask_iou": round((sum(agg["mask_iou_i"]) / sum(agg["mask_iou_u"])).item(), 4),
            "depth_mae_mm": round(torch.cat(agg["depth_mae_mm"]).mean().item(), 2),
            "normal_deg": round(torch.cat(agg["normal_deg"]).mean().item(), 2)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--backbone-lr-mult", type=float, default=0.1)
    p.add_argument("--players", type=int, default=4)
    p.add_argument("--buffer", type=int, default=20000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--port", type=int, default=5710)
    args = p.parse_args()
    torch.cuda.empty_cache()
    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    hist = out / "history.jsonl"
    log(hist, {"event": "start", "args": vars(args)})
    val, test = EvalSet("val"), EvalSet("test")

    # Unity から受け続ける(プレイヤーごとに 1 つのスレッド)
    buf: deque = deque(maxlen=args.buffer)
    lock, stop = threading.Lock(), threading.Event()
    seeds = itertools.count(1000001)
    received = [0]
    pool = UnityPool(args.players, out / "players", port=args.port)

    def receive(k: int) -> None:
        rng = np.random.default_rng(k)
        while not stop.is_set():
            with lock:
                seed = next(seeds)
            views = np.stack([rng.uniform(0, 360, 8), np.degrees(np.arcsin(rng.uniform(*np.sin(np.radians(C.EL_RANGE)), 8))),
                              rng.uniform(1.7, 1.9, 8)], 1)
            r = pool.request(seed, views, size=256, rgb=True)
            with lock:
                for i in range(len(views)):
                    if (r["depth"][i] > 0).any():
                        buf.append((r["rgb"][i], r["depth"][i].astype(np.float16)))
                received[0] += len(views)

    ex = ThreadPoolExecutor(args.players)
    futures = [ex.submit(receive, k) for k in range(args.players)]
    while len(buf) < 2000:
        time.sleep(1)

    model = DepthNet().cuda()
    bb = [p_ for n_, p_ in model.named_parameters() if n_.startswith("backbone.")]
    rest = [p_ for n_, p_ in model.named_parameters() if not n_.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": args.lr * args.backbone_lr_mult}, {"params": rest, "lr": args.lr}], weight_decay=0.05)
    base = [g["lr"] for g in opt.param_groups]
    best, t0, rng = math.inf, time.time(), np.random.default_rng(0)
    for step in range(1, args.steps + 1):
        f = min(1.0, step / 500) * 0.5 * (1 + math.cos(math.pi * step / args.steps))   # 500 回の warmup の後に cosine で下げる
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f
        with lock:
            idx = rng.integers(len(buf), size=args.batch)
            items = [buf[i] for i in idx]
        rgb = rearrange(torch.from_numpy(np.stack([a for a, _ in items])).cuda().float() / 255, "b h w c -> b c h w")
        depth = torch.from_numpy(np.stack([d for _, d in items])).cuda().float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ls = losses(model, rgb, depth)
        if not torch.isfinite(ls["loss"]):
            log(hist, {"event": "abort", "reason": "損失が NaN・inf になった", "step": step})
            raise SystemExit(1)
        opt.zero_grad()
        ls["loss"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if any(fu.done() for fu in futures):
            [fu.result() for fu in futures if fu.done()]  # 受け取りのスレッドの例外を出す
            log(hist, {"event": "abort", "reason": "Unity からの受け取りが止まった", "step": step})
            raise SystemExit(1)
        if step % 100 == 0:
            log(hist, {"step": step, **{k: round(v.item(), 4) for k, v in ls.items()}, "received": received[0],
                       "reuse": round(step * args.batch / max(1, received[0]), 2), "lr": round(opt.param_groups[1]["lr"], 7),
                       "sec": round(time.time() - t0), "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
        if step % args.eval_every == 0 or step == args.steps:
            rv, rt = evaluate(model, val), evaluate(model, test)
            if rv["masked_depth_mae_mm"] < best:
                best = rv["masked_depth_mae_mm"]
                torch.save({"model": model.state_dict(), "step": step, "args": vars(args)}, out / "best.pt")
            log(hist, {"event": "eval", "step": step, "val": rv, "test": rt, "best_val": best})
    stop.set()
    ex.shutdown(wait=True)
    pool.close()
    ck = torch.load(out / "best.pt")
    model.load_state_dict(ck["model"])
    res = {"name": args.name, "args": vars(args), "best_step": ck["step"], "val": evaluate(model, val), "test": evaluate(model, test)}
    # 段 3 のために、val・test の全ての視点の推定の深度を書き出す
    for split in ("val", "test"):
        rgb = np.load(DATA / split / "rgb.npy", mmap_mode="r")
        pred = np.stack([predict(model, np.asarray(rgb[i])) for i in range(rgb.shape[0])]).astype(np.float16)
        np.save(DATA / split / f"depth_pred_{args.name}.npy", pred)
    (HERE / "results" / f"{args.name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    log(hist, {"event": "done", "best_step": ck["step"], "val": res["val"], "test": res["test"]})
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
