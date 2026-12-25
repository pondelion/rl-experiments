"""Unity の環境に Python からつなぎ、ランダムな行動で数エピソード回して中身を確かめる。

確かめること:
- 観測が 8 次元、行動が連続値 2 次元になっているか
- 報酬が「目標に届いたら +1、それ以外は 0」になっているか
- エピソードが終わる(目標に届く・床から落ちる・上限のステップ数)か

使い方:
    .venv/bin/python unity/exp00001_hello_world/check_env.py --num-envs 2 --steps 2000
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib_common.envs.unity_gym import make_vec_env  # noqa: E402

DEFAULT_BUILD = Path(__file__).resolve().parents[1] / "builds/exp00001/linux/HelloWorld.x86_64"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", default=str(DEFAULT_BUILD))
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2000, help="各環境で行動を決める回数")
    args = parser.parse_args()

    t0 = time.time()
    envs = make_vec_env(args.build, args.num_envs, seed=0)
    print(f"起動 {time.time() - t0:.1f} 秒  観測 {envs.single_observation_space}  行動 {envs.single_action_space}")

    obs, _ = envs.reset(seed=0)
    rng = np.random.default_rng(0)
    rewards, lengths, terminated_n, truncated_n = [], [], 0, 0
    ep_reward = np.zeros(args.num_envs)
    ep_len = np.zeros(args.num_envs, dtype=int)
    t0 = time.time()
    for _ in range(args.steps):
        actions = rng.uniform(-1, 1, size=(args.num_envs, 2)).astype(np.float32)
        obs, reward, terminated, truncated, info = envs.step(actions)
        ep_reward += reward
        ep_len += 1
        for i in np.flatnonzero(terminated | truncated):
            rewards.append(ep_reward[i])
            lengths.append(ep_len[i])
            terminated_n += int(terminated[i])
            truncated_n += int(truncated[i])
            ep_reward[i], ep_len[i] = 0, 0
    elapsed = time.time() - t0
    envs.close()

    total = args.steps * args.num_envs
    print(f"行動 {total} 回  {elapsed:.1f} 秒({total / elapsed:.0f} 回/秒)")
    print(f"終わったエピソード {len(rewards)}(終了 {terminated_n}・打ち切り {truncated_n})")
    print(f"エピソードの報酬の種類 {sorted(set(np.round(rewards, 3)))}  平均 {np.mean(rewards):.3f}")
    print(f"エピソードの長さ(行動の回数) 平均 {np.mean(lengths):.1f}  最大 {np.max(lengths)}")
    print(f"最後の観測の例 {np.round(obs[0], 2)}")


if __name__ == "__main__":
    main()
