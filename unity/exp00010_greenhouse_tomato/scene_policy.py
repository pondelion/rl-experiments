"""exp00010 の段 2b の段階 1: 場面の作り方(SceneParams)を選ぶ 2 つの方策を、セグメンテーションの学習なしに PPO で学ぶ。

- 方策 A(実写との近さ。Meta-Sim と同じ考え方): 選んだ設定で描いた --frames 枚と、正解を使わない実写の画像
  (Laboro の train のうち実写の val に入らない全部。test は使わない)の、DINOv3 の特徴量の分布の違い(MMD)を小さくする
- 方策 B(多様さ): 選んだ設定で描いた --frames 枚の特徴量が、互いにどれだけ離れているか(平均のコサイン距離)を大きくする
- 1 回の試し = 1 つの行動(scene_teacher と同じ 19 次元。方策の観測は 1 つの定数なので、毎回独立に選ぶ bandit)。
  A と B を交互に試し、--rollout 回ずつ集めるごとに PPO で更新する(割引率 0: 報酬はその試しだけのもの)
- 最初に、版 3 の既定の設定を --noise-repeats 回描いて、両方の報酬の揺れ(同じ設定での標準偏差)を測る

特徴量: 学習のモデルと同じ timm の convnext_tiny.dinov3_lvd1689m(重みは固定)の、全体の平均プーリングの出力(768 次元)を
長さ 1 にそろえたもの。画像は中央の正方形を切り出して 256 × 256 にする(Unity は横長、Laboro は縦長のため)。
MMD はガウスカーネルで、幅は実写どうしの距離の中央値に固定する。

段階 2 は train_seg.py --scene-policies policy_A.pt policy_B.pt(場面ごとに A・B を半々で選ぶ)。

使い方(リポジトリ直下で):
    .venv/bin/python -u unity/exp00010_greenhouse_tomato/scene_policy.py --name scene_policy_mmd_div \\
        --exe <GreenhouseTomato.exe の WSL のパス> > unity/exp00010_greenhouse_tomato/runs/scene_policy_mmd_div.log 2>&1
    (動作確認: --trials 4 --rollout 2 --noise-repeats 2 --frames 16 --players 2)
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
sys.path.insert(0, str(EXP_DIR))

from eval_real import unlabeled_real_files  # noqa: E402
from lib_common.algorithms.ppo import PPOHyperParams  # noqa: E402
from scene_teacher import ACT_DIM, CAMERA, SceneTeacher, to_params  # noqa: E402
from stream import FrameStream  # noqa: E402

BACKBONE = "convnext_tiny.dinov3_lvd1689m"
FEAT_SIZE = 256


class Features:
    """画像(RGB の uint8)→ DINOv3 の特徴量(長さ 1)。"""

    def __init__(self):
        self.model = timm.create_model(BACKBONE, pretrained=True, num_classes=0).cuda().eval()
        cfg = self.model.pretrained_cfg
        self.mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1)

    @staticmethod
    def square(rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        s = min(h, w)
        y, x = (h - s) // 2, (w - s) // 2
        return cv2.resize(rgb[y:y + s, x:x + s], (FEAT_SIZE, FEAT_SIZE), interpolation=cv2.INTER_AREA)

    @torch.no_grad()
    def __call__(self, images: list[np.ndarray], batch: int = 32) -> torch.Tensor:
        out = []
        for i in range(0, len(images), batch):
            # (B, H, W, 3) uint8 → (B, 3, H, W) float
            x = torch.from_numpy(np.stack([self.square(im) for im in images[i:i + batch]])).cuda()
            x = (x.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = self.model(x)
            out.append(F.normalize(f.float(), dim=1))
        return torch.cat(out)  # (枚数, 768)


def mmd2(x: torch.Tensor, y: torch.Tensor, sigma: float) -> float:
    """ガウスカーネルの MMD² の不偏推定(x: 描いた画像 (n, d)、y: 実写 (m, d))。"""
    k = lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / (2 * sigma ** 2))  # noqa: E731
    n, m = len(x), len(y)
    kxx, kyy = k(x, x), k(y, y)
    return float((kxx.sum() - kxx.diag().sum()) / (n * (n - 1)) + (kyy.sum() - kyy.diag().sum()) / (m * (m - 1))
                 - 2 * k(x, y).mean())


def diversity(x: torch.Tensor) -> float:
    """描いた画像どうしの平均のコサイン距離(自分どうしは除く)。"""
    n = len(x)
    return float(((1 - x @ x.T).sum()) / (n * (n - 1)))


def log(path: Path, rec: dict) -> None:
    rec = {"time": datetime.now().isoformat(timespec="seconds")} | rec
    print(json.dumps(rec), flush=True)
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--players", type=int, default=6)
    p.add_argument("--port", type=int, default=5800)
    p.add_argument("--frames", type=int, default=64, help="1 回の試しで描く枚数")
    p.add_argument("--trials", type=int, default=150, help="方策 1 つあたりの試しの回数")
    p.add_argument("--rollout", type=int, default=16, help="方策を 1 回更新するまでの試しの回数")
    p.add_argument("--noise-repeats", type=int, default=4, help="既定の設定を描いて報酬の揺れを測る回数")
    p.add_argument("--vram-cap-gb", type=float, default=4)
    args = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_cap_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    run_dir = EXP_DIR / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    hist = run_dir / "history.jsonl"

    # 1. 実写の特徴量と、MMD のカーネルの幅。
    t0 = time.time()
    feats = Features()
    files = unlabeled_real_files()
    # 読むたびに 256 × 256 に縮める(元の 3024 × 4032 のまま 500 枚近く持つとメモリが 18 GB ほど要る)
    real = feats([Features.square(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)) for f in files])
    sigma = float(torch.cdist(real, real)[torch.triu_indices(len(real), len(real), 1).unbind()].median())
    log(hist, {"event": "real", "images": len(files), "sigma": sigma, "real_diversity": diversity(real),
               "seconds": round(time.time() - t0, 1)})

    # 2. 方策 2 つ(bandit なので割引率 0。観測は定数 1 次元)。
    hp = PPOHyperParams(gamma=0.0, gae_lambda=0.0, num_minibatches=max(1, min(2, args.rollout // 4)))
    teachers = {"A": SceneTeacher(rollout=args.rollout, obs_dim=1, hp=hp, seed=1),
                "B": SceneTeacher(rollout=args.rollout, obs_dim=1, hp=hp, seed=2)}
    obs = np.zeros(1, dtype=np.float32)

    # 3. フレームの受け取り: 今の試しの設定で求めたフレームだけを集める。
    state = {"trial": -1, "params": to_params(np.zeros(ACT_DIM)), "frames": []}
    tag: dict[int, int] = {}
    lock = threading.Lock()

    def scene_fn(seed: int) -> dict:
        with lock:
            tag[seed] = state["trial"]
            params = dict(state["params"])
        rng = np.random.default_rng(seed)
        for name, _, _, width, lo, hi in CAMERA:
            params[name] = min(hi, max(lo, params[name] + (rng.random() - 0.5) * width))
        return params

    def on_frame(f: dict) -> None:
        with lock:
            if tag.get(f["seed"]) == state["trial"] and len(state["frames"]) < args.frames:
                state["frames"].append(f["image"])

    stream = FrameStream(seeds=iter(range(10 ** 9)), on_frame=on_frame, version=3, scene_fn=scene_fn,
                         exe=args.exe, players=args.players, log_dir=run_dir / "players", port=args.port)

    def render(params: dict) -> tuple[torch.Tensor, float]:
        t = time.time()
        with lock:
            state["trial"] += 1
            state["params"], state["frames"] = params, []
        while len(state["frames"]) < args.frames:
            time.sleep(0.1)
        with lock:
            images = list(state["frames"])
        return feats(images), time.time() - t

    def score(x: torch.Tensor) -> dict:
        return {"mmd2": mmd2(x, real, sigma), "diversity": diversity(x)}

    # 4. 同じ設定(版 3 の既定)での報酬の揺れ。
    base = []
    for r in range(args.noise_repeats):
        x, sec = render(to_params(np.zeros(ACT_DIM)))
        base.append(score(x))
        log(hist, {"event": "noise", "repeat": r, **base[-1], "seconds": round(sec, 1)})
    base = {k: float(np.mean([b[k] for b in base])) for k in base[0]}

    # 5. A と B を交互に試して学ぶ。報酬は版 3 の既定の設定との差の 100 倍(A は MMD² を小さくしたいので符号を逆に)。
    # 差にするのは、価値の初期値 0 と報酬の大きさ(MMD² は約 0.5)を近づけ、価値の損失の勾配が
    # 勾配の上限(方策と価値で共通)を占めて方策の更新が小さくなるのを避けるため
    for t in range(args.trials):
        for name, tc in teachers.items():
            params = tc.act(obs)
            x, sec = render(params)
            s = score(x)
            reward = -100 * (s["mmd2"] - base["mmd2"]) if name == "A" else 100 * (s["diversity"] - base["diversity"])
            stats = tc.give_reward(reward, obs)
            log(hist, {"event": "trial", "policy": name, "trial": t, "reward": reward, **s, "seconds": round(sec, 1),
                       "ppo": stats, "params": params})
    stream.close()

    # 6. 方策を保存する(段階 2 は PolicyMixScenes で読む)。平均の行動の設定も記録する。
    for name, tc in teachers.items():
        with torch.no_grad():
            x = tc.model.obs_rms(torch.zeros(1, 1))
            mean = tc.model.actor_mean(x)[0].numpy()
        torch.save({"model": tc.model.state_dict(), "obs_dim": 1}, run_dir / f"policy_{name}.pt")
        log(hist, {"event": "final", "policy": name, "mean_params": to_params(mean),
                   "action_std": float(torch.exp(tc.model.actor_logstd).mean())})
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
