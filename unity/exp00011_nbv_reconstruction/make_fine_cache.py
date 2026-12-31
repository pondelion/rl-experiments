"""細かい格子(128³ = 1 辺 9.4 mm、256³ = 1 辺 4.7 mm)で、視点ごとに見える表面のボクセルのキャッシュを作る(高解像度の報酬・覆えた割合に使う)。

細かい格子は全部を持つと大きすぎる(256³ は 32³ の 512 倍)ので、物ごとに「全ての候補の視点から見える表面のボクセル」だけに
0 から番号を振り直し、視点ごとの印をその番号の上のビット列にして詰める。
深度は 256 px の正解(1 画素の幅は 1.8 m 先で約 5.1 mm で、256³ のボクセルとほぼ同じ)。val・test は make_cache.py の depth.npy を使い、
train は深度を保存していないので Unity で撮り直す(保存はしない)。

書き出すもの(unity/data/exp00011/<split>/):
- fine<R>_bits.npy: (物, 視点, K_max / 8) uint8。視点ごとに、番号を振り直した表面のボクセルのうち見えたものの印(np.packbits)
- fine<R>_count.npy: (物,) int32。物ごとの表面のボクセルの数 K(覆えた割合の分母。K_max までの残りの印は 0)
- fine<R>_ids.npy: (物, K_max) int32。振り直した番号 → 格子の通し番号(デモの表示用。残りは -1)

    .venv/bin/python unity/exp00011_nbv_reconstruction/make_fine_cache.py --split train
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import common as C
from make_cache import DATA, HERE, SPLITS
from stream import UnityPool

RES = (128, 256)


def fine_masks(depth: torch.Tensor, c2w: torch.Tensor, res: int) -> tuple[np.ndarray, np.ndarray]:
    """1 つの物の各視点の深度 (V, H, W) から、表面のボクセルの通し番号 (K,) と視点ごとの印を詰めたもの (V, ceil(K / 8)) uint8。"""
    per_view = []
    for p in C.unproject(depth, c2w):
        i, ok = C.voxel_index(p, grid=res)
        per_view.append(torch.unique(i[ok]))
    ids = torch.unique(torch.cat(per_view))                                   # (K,) 昇順
    mask = torch.zeros(len(per_view), len(ids), dtype=torch.bool, device=depth.device)
    for v, iv in enumerate(per_view):
        mask[v, torch.searchsorted(ids, iv)] = True
    return ids.cpu().numpy().astype(np.int32), np.packbits(mask.cpu().numpy(), axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=list(SPLITS), required=True)
    parser.add_argument("--players", type=int, default=4)
    parser.add_argument("--port", type=int, default=5800)
    args = parser.parse_args()
    seeds = list(SPLITS[args.split])
    out = DATA / args.split
    c2w = torch.from_numpy(np.load(out / "cam_to_world.npy")).float().cuda()
    views = C.candidate_views()
    saved = None if args.split == "train" else np.load(out / "depth.npy", mmap_mode="r")
    pool = UnityPool(args.players, HERE / "runs" / f"fine_cache_{args.split}", port=args.port) if saved is None else None

    def fetch(i: int) -> np.ndarray:
        if saved is not None:
            return np.asarray(saved[i], np.float32)
        r = pool.request(seeds[i], views, size=256)
        assert np.abs(r["cam_to_world"] - c2w.cpu().numpy()).max() < 1e-5, "視点の姿勢がキャッシュと違う"
        return r["depth"]

    got = {r: [] for r in RES}
    t0 = time.time()
    try:
        with ThreadPoolExecutor(args.players) as ex:
            for i, depth in enumerate(ex.map(fetch, range(len(seeds)))):
                d = torch.from_numpy(depth).cuda()
                for r in RES:
                    got[r].append(fine_masks(d, c2w, r))
                if (i + 1) % 100 == 0 or i + 1 == len(seeds):
                    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {args.split} {i + 1}/{len(seeds)} {time.time() - t0:.0f}s "
                          + " ".join(f"K{r}={len(got[r][-1][0])}" for r in RES), flush=True)
    finally:
        if pool is not None:
            pool.close()
    for r in RES:
        counts = np.array([len(ids) for ids, _ in got[r]], np.int32)
        kmax = int(np.ceil(counts.max() / 8) * 8)
        bits = np.zeros((len(seeds), C.N_VIEWS, kmax // 8), np.uint8)
        ids_all = np.full((len(seeds), kmax), -1, np.int32)
        for i, (ids, packed) in enumerate(got[r]):
            bits[i, :, :packed.shape[1]] = packed   # packbits は末尾を 0 で埋めるので、右に 0 の byte を足しても同じ
            ids_all[i, :len(ids)] = ids
        np.save(out / f"fine{r}_bits.npy", bits)
        np.save(out / f"fine{r}_count.npy", counts)
        np.save(out / f"fine{r}_ids.npy", ids_all)
        print(f"res {r}: K mean {counts.mean():.0f} max {counts.max()} bits {bits.nbytes / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
