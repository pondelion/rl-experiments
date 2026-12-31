"""並列環境の速さ(1 秒あたりの判断の数)を、ランダムな行動で測る(学習の時間の見積もり用)。

    .venv/bin/python -u unity/exp00012_arm_keypoint_manip/measure_speed.py --procs 4 --areas 16 --steps 200
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
sys.path.insert(0, str(EXP_DIR))
from arm_env import TRAIN_SEEDS, ArmVecEnv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--areas", type=int, default=16)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--worker", type=int, default=600)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    env = ArmVecEnv(args.procs, args.areas, args.worker, 0,
                    lambda n: [(int(s), "random") for s in rng.integers(0, TRAIN_SEEDS, n)])
    try:
        print("obs", env.obs.shape, "nan", bool(np.isnan(env.obs).any()), flush=True)
        t = time.time()
        rewards, eps = [], []
        for _ in range(args.steps):
            res, episodes = env.step(rng.uniform(-1, 1, (env.num_envs, 7)).astype(np.float32))
            rewards.append(res.reward.mean())
            eps += episodes
        dt = time.time() - t
        print(f"envs {env.num_envs}: {args.steps * env.num_envs / dt:.0f} 判断/秒、報酬の平均 {np.mean(rewards):.3f}、"
              f"終わったエピソード {len(eps)}(成功 {sum(e.success for e in eps)}、落とした {sum(e.dropped for e in eps)})", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
