"""Unity のビルドを gymnasium の環境として使うための部品。

ML-Agents の `mlagents_envs` で Unity の実行ファイルを起動してつなぎ、同じく ML-Agents の
`UnityToGymWrapper` で gymnasium の形(reset / step)にする。並列化は gymnasium の
`AsyncVectorEnv`(環境ごとに別のプロセス)に任せる。
"""

from __future__ import annotations

import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, AutoresetMode
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.envs.unity_gym_env import UnityToGymWrapper
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel


def make_unity_env(
    build_path: str,
    worker_id: int,
    seed: int,
    time_scale: float = 20.0,
) -> gym.Env:
    """Unity の実行ファイルを 1 つ起動し、gymnasium の環境として返す。

    Args:
        build_path: Unity の実行ファイルのパス(Linux 向けのビルド)。
        worker_id: 通信のポートをずらす番号。同時に起動する環境ごとに変える。
        seed: Unity の中の乱数(目標の置き場所など)の種。
        time_scale: Unity の中の時間の進み方の倍率。大きいほど速く回るが、物理の精度が落ちる。
            ML-Agents の学習器の既定値(20)に合わせる。

    Returns:
        1 体のエージェントを持つ gymnasium の環境。
    """
    engine = EngineConfigurationChannel()
    unity_env = UnityEnvironment(
        file_name=build_path,
        worker_id=worker_id,
        seed=seed,
        no_graphics=True,  # 画面を描かない(学習には観測のベクトルだけ使う)
        side_channels=[engine],
    )
    engine.set_configuration_parameters(time_scale=time_scale)
    return UnityToGymWrapper(unity_env)


def make_vec_env(
    build_path: str,
    num_envs: int,
    seed: int,
    base_worker_id: int = 0,
    time_scale: float = 20.0,
) -> AsyncVectorEnv:
    """Unity の実行ファイルを num_envs 個、別々のプロセスで起動して並列の環境にする。

    エピソードが終わった環境は、同じ step の中ですぐにリセットされる(AutoresetMode.SAME_STEP)。
    終わった時点の観測は info["final_obs"] に入るので、打ち切り(truncated)のときの価値の
    見積もり(ブートストラップ)に使える。

    Args:
        build_path: Unity の実行ファイルのパス。
        num_envs: 並列に動かす環境の数。
        seed: 乱数の種。環境ごとに seed + i を使う。
        base_worker_id: 通信のポートの番号の始まり。別の学習を同時に動かすときはずらす。
        time_scale: Unity の中の時間の進み方の倍率。

    Returns:
        num_envs 個の環境をまとめた gymnasium の並列の環境。
    """
    fns = [
        (lambda i=i: make_unity_env(build_path, base_worker_id + i, seed + i, time_scale))
        for i in range(num_envs)
    ]
    return AsyncVectorEnv(fns, autoreset_mode=AutoresetMode.SAME_STEP)
