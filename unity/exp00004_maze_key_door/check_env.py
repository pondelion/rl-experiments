"""迷路の環境に Python からつなぎ、中身と速さを確かめる。

確かめること:
- 観測が 84 個の数値、行動が離散の 2 つの枝(3, 3)になっているか
- 迷路の番号を指定すると、毎回同じ迷路になるか(順に使う設定で、layout_epoch を変えて始めに戻したとき、
  最初の観測が一致するか。違う番号なら違う観測になるか)
- ランダムな行動で、迷路の大きさごとに、鍵を拾う・扉を開ける・出口に着く割合と、1 秒あたりの行動の回数

使い方:
    .venv/bin/python unity/exp00004_maze_key_door/check_env.py --num-envs 16 --sizes 3,4,5,6 --decisions 3000
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib_common.envs.unity_gym import make_vec_env  # noqa: E402

DEFAULT_BUILD = Path(__file__).resolve().parents[1] / "builds/exp00004/linux/Maze.x86_64"
HAS_KEY, DOOR_OPENED = 80, 81  # 観測の中の「鍵を持っている」「扉が開いた」の位置


def check_layouts(envs, num_envs: int) -> None:
    """同じ番号なら同じ迷路、違う番号なら違う迷路になるかを、reset の直後の観測で確かめる。"""
    first = []
    for epoch in (1, 2):
        envs.set_attr("env_params", [
            {"maze_size": 5, "layout_count": 0, "layout_offset": 1000 * i, "layout_epoch": epoch} for i in range(num_envs)
        ])
        obs, _ = envs.reset()
        first.append(obs.copy())
    same = np.abs(first[0] - first[1]).max()
    differ = sum(not np.allclose(first[0][0], first[0][i]) for i in range(1, num_envs))
    print(f"同じ番号の 2 回の最初の観測の差の最大 {same:.2e}(0 なら同じ迷路)、"
          f"環境 0 と違う観測になった環境 {differ}/{num_envs - 1}")


def run_random(envs, num_envs: int, size: int, decisions: int, max_steps: int, rng) -> None:
    """ランダムな行動で回し、終わったエピソードの鍵・扉・出口の割合を出す。"""
    envs.set_attr("env_params", {"maze_size": size, "layout_offset": 0, "layout_count": 1_000_000,
                                 "max_steps": max_steps})
    envs.reset()
    key = door = success = episodes = 0
    t0 = time.time()
    last_obs = None
    for _ in range(decisions):
        actions = rng.integers(0, 3, size=(num_envs, 2))
        obs, reward, terminated, truncated, info = envs.step(actions)
        for i in np.flatnonzero(terminated | truncated):
            final = info["final_obs"][i]
            episodes += 1
            key += final[HAS_KEY] > 0.5
            door += final[DOOR_OPENED] > 0.5
            success += reward[i] > 0.5
        last_obs = obs
    seconds = time.time() - t0
    rate = lambda n: f"{n / max(episodes, 1):.2f}"  # noqa: E731
    print(f"大きさ {size}: エピソード {episodes}  鍵 {rate(key)}  扉 {rate(door)}  出口 {rate(success)}  "
          f"{num_envs * decisions / seconds:.0f} 回の行動/秒(全環境の合計)  観測の範囲 {last_obs.min():.2f}〜{last_obs.max():.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", default=str(DEFAULT_BUILD))
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--sizes", default="3,4,5,6")
    parser.add_argument("--decisions", type=int, default=3000, help="大きさごとに、各環境で行動を決める回数")
    parser.add_argument("--max-steps", type=int, default=4000, help="打ち切りまでの物理ステップ(判断はその 1/5)")
    parser.add_argument("--base-worker-id", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    envs = make_vec_env(args.build, args.num_envs, seed=0, base_worker_id=args.base_worker_id)
    print(f"起動 {time.time() - t0:.1f} 秒  観測 {envs.single_observation_space}  行動 {envs.single_action_space}")
    check_layouts(envs, args.num_envs)
    rng = np.random.default_rng(0)
    for size in map(int, args.sizes.split(",")):
        run_random(envs, args.num_envs, size, args.decisions, args.max_steps, rng)
    envs.close()


if __name__ == "__main__":
    main()
