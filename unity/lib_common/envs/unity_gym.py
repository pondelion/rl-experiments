"""Unity のビルドを gymnasium の環境として使うための部品。

ML-Agents の `mlagents_envs` で Unity の実行ファイルを起動してつなぎ、同じく ML-Agents の
`UnityToGymWrapper` で gymnasium の形(reset / step)にする。並列化は gymnasium の
`AsyncVectorEnv`(環境ごとに別のプロセス)に任せる。
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, AutoresetMode
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.envs.unity_gym_env import UnityToGymWrapper
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel


def windows_launcher(exe_path: str) -> str:
    """Windows 向けのビルド(.exe)を WSL から起動するための小さなシェルスクリプトを作り、そのパスを返す。

    ML-Agents は Linux の上では `.x86_64` などの実行ファイルしか探さないので、`.exe` を直接は渡せない。
    そこで exe と同じフォルダに「exe を同じ引数で起動するだけ」のスクリプトを `.x86_64` の名前で置く。
    Unity の側は Windows で動き、WSL の Python(ML-Agents の通信の受け手)に localhost でつなぐ
    (WSL のネットワークがミラーモードのときに使える)。

    Args:
        exe_path: Windows 向けのビルドの exe の WSL から見たパス(/mnt/c/... )。

    Returns:
        UnityEnvironment の file_name に渡すパス。
    """
    exe = Path(exe_path)
    launcher = exe.with_suffix(".x86_64")
    content = f'#!/bin/sh\nexec "{exe}" "$@"\n'
    # 中身が同じならそのまま使う(並列の環境が同時に書き換えると、実行中のファイルを書けず失敗するため)
    if not launcher.exists() or launcher.read_text() != content:
        launcher.write_text(content)
        launcher.chmod(0o755)
    return str(launcher)


def make_unity_env(
    build_path: str,
    worker_id: int,
    seed: int,
    time_scale: float = 20.0,
    graphics: bool = False,
    uint8_visual: bool = False,
    extra_args: tuple[str, ...] = (),
) -> gym.Env:
    """Unity の実行ファイルを 1 つ起動し、gymnasium の環境として返す。

    Args:
        build_path: Unity の実行ファイルのパス(Linux 向けのビルド、または Windows 向けのビルドの exe)。
        worker_id: 通信のポートをずらす番号。同時に起動する環境ごとに変える。
        seed: Unity の中の乱数(目標の置き場所など)の種。
        time_scale: Unity の中の時間の進み方の倍率。大きいほど速く回るが、物理の精度が落ちる。
            ML-Agents の学習器の既定値(20)に合わせる。
        graphics: カメラの画像を観測に使うとき True。窓は出さず(-batchmode)、GPU で画像だけ描く。
            False なら描画そのものを止める(-nographics。観測が数値だけのとき)。
        uint8_visual: 画像の観測を 0〜255 の uint8 で受け取る(プロセスの間で送る量を 1/4 にする)。
        extra_args: Unity の実行ファイルに渡す引数(例: ("-frameStack", "4"))。

    Returns:
        1 体のエージェントを持つ gymnasium の環境。
    """
    if build_path.endswith(".exe"):
        build_path = windows_launcher(build_path)
    engine = EngineConfigurationChannel()
    args = (["-batchmode"] if graphics else []) + list(extra_args)
    unity_env = UnityEnvironment(
        file_name=build_path,
        worker_id=worker_id,
        seed=seed,
        no_graphics=not graphics,
        additional_args=args or None,
        side_channels=[engine],
    )
    engine.set_configuration_parameters(time_scale=time_scale)
    return UnityToGymWrapper(unity_env, uint8_visual=uint8_visual)


def make_vec_env(
    build_path: str,
    num_envs: int,
    seed: int,
    base_worker_id: int = 0,
    time_scale: float = 20.0,
    graphics: bool = False,
    uint8_visual: bool = False,
    extra_args: tuple[str, ...] = (),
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
        graphics: カメラの画像を観測に使うとき True(make_unity_env と同じ)。
        uint8_visual: 画像の観測を uint8 で受け取る(make_unity_env と同じ)。
        extra_args: Unity の実行ファイルに渡す引数(make_unity_env と同じ)。

    Returns:
        num_envs 個の環境をまとめた gymnasium の並列の環境。
    """
    if build_path.endswith(".exe"):
        build_path = windows_launcher(build_path)  # 子のプロセスを作る前に 1 回だけ作る
    fns = [
        (lambda i=i: make_unity_env(build_path, base_worker_id + i, seed + i, time_scale,
                                    graphics, uint8_visual, extra_args))
        for i in range(num_envs)
    ]
    return AsyncVectorEnv(fns, autoreset_mode=AutoresetMode.SAME_STEP)
