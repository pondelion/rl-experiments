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
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel


class SideChannelWrapper(gym.Wrapper):
    """Unity の場面との観測・行動以外のやりとり(ML-Agents のサイドチャンネル)を、gymnasium の環境から使えるようにする。

    - 場面に渡す値(EnvironmentParameters): Unity の側は `Academy.Instance.EnvironmentParameters.GetWithDefault(名前, 既定値)`
      で読む。書き換えた値は次の通信(step / reset)で Unity に届くので、エピソードの始めに読む値なら、次のエピソードから効く。
      並列の環境では `vec_env.set_attr("env_params", [dict, dict, ...])` で、環境ごとに違う値を渡せる
    - 場面からの記録(StatsRecorder): Unity の側で `Academy.Instance.StatsRecorder.Add(名前, 値, ...)` した値を、
      `pop_stats()`(並列の環境では `vec_env.call("pop_stats")`)で受け取る。観測ではないので、方策には見えない
    """

    def __init__(self, env: gym.Env, channel: EnvironmentParametersChannel, stats: StatsSideChannel):
        super().__init__(env)
        self._channel = channel
        self._stats = stats
        self._params: dict[str, float] = {}

    def pop_stats(self) -> dict[str, list[float]]:
        """前に呼んでから Unity が送ってきた記録(名前 → 値のリスト)を返し、空にする。"""
        return {k: [v for v, _ in values] for k, values in self._stats.get_and_reset_stats().items()}

    @property
    def env_params(self) -> dict[str, float]:
        """最後に渡した値(名前 → 値)。"""
        return dict(self._params)

    @env_params.setter
    def env_params(self, params: dict[str, float]) -> None:
        for name, value in params.items():
            self._channel.set_float_parameter(name, float(value))
            self._params[name] = float(value)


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
    env_params: dict[str, float] | None = None,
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
        env_params: 最初に Unity の場面に渡す値(SideChannelWrapper を参照)。None なら渡さない。

    Returns:
        1 体のエージェントを持つ gymnasium の環境。`env_params` で場面に渡す値を書き換えられる。
    """
    if build_path.endswith(".exe"):
        build_path = windows_launcher(build_path)
    engine = EngineConfigurationChannel()
    params = EnvironmentParametersChannel()
    stats = StatsSideChannel()
    args = (["-batchmode"] if graphics else []) + list(extra_args)
    unity_env = UnityEnvironment(
        file_name=build_path,
        worker_id=worker_id,
        seed=seed,
        no_graphics=not graphics,
        additional_args=args or None,
        side_channels=[engine, params, stats],
    )
    engine.set_configuration_parameters(time_scale=time_scale)
    env = SideChannelWrapper(UnityToGymWrapper(unity_env, uint8_visual=uint8_visual), params, stats)
    if env_params:
        env.env_params = env_params
    return env


def make_vec_env(
    build_path: str,
    num_envs: int,
    seed: int,
    base_worker_id: int = 0,
    time_scale: float = 20.0,
    graphics: bool = False,
    uint8_visual: bool = False,
    extra_args: tuple[str, ...] = (),
    env_params: list[dict[str, float]] | dict[str, float] | None = None,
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
        env_params: 最初に場面に渡す値。環境ごとの dict のリスト、または全部の環境で同じ dict。
            後から変えるときは `set_attr("env_params", ...)` を使う。

    Returns:
        num_envs 個の環境をまとめた gymnasium の並列の環境。
    """
    if build_path.endswith(".exe"):
        build_path = windows_launcher(build_path)  # 子のプロセスを作る前に 1 回だけ作る
    per_env = env_params if isinstance(env_params, list) else [env_params] * num_envs
    fns = [
        (lambda i=i: make_unity_env(build_path, base_worker_id + i, seed + i, time_scale,
                                    graphics, uint8_visual, extra_args, per_env[i]))
        for i in range(num_envs)
    ]
    return AsyncVectorEnv(fns, autoreset_mode=AutoresetMode.SAME_STEP)
