"""exp00006 のコースの場面を、Python からコースを指定して動かす並列環境(exp00005 の sokoban_env.py と同じ作り)。

- コースの受け渡し(TrackChannel): Unity の TrackChannel.cs と対になるサイドチャンネル。
  Python から (コースの番号, 始め方) の列を送り、Unity は車がエピソードを始めるたびに (agent_id, コースの番号) を返す。
  始め方は "random"(コースの上のランダムな位置から。学習)か "start"(スタートの位置から。評価)。
- RaceVecEnv: MultiAgentUnityVecEnv にコースの補充と、終わったエピソードの記録(1 周したか・ぶつかったか・時間)を足したもの。

コースの番号の分け方: 学習 0〜999,999、val 1,000,000〜1,000,099、test 2,000,000〜2,000,099。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from mlagents_envs.side_channel.incoming_message import IncomingMessage
from mlagents_envs.side_channel.outgoing_message import OutgoingMessage
from mlagents_envs.side_channel.side_channel import SideChannel

from lib_common.envs.unity_gym import windows_launcher
from lib_common.envs.unity_multi_agent import MultiAgentUnityVecEnv

BUILD = Path(__file__).resolve().parents[1] / "builds" / "exp00006" / "linux" / "CarRacing.x86_64"
TRAIN_SEEDS = 1_000_000
VAL_START, TEST_START, HELD_OUT = 1_000_000, 2_000_000, 100
DECISION_SECONDS = 0.1  # 判断 1 回の時間(物理 0.02 秒 × 5)
LAP_REWARD = 10.0


class TrackChannel(SideChannel):
    """Unity の TrackChannel.cs と対になるサイドチャンネル(同じ GUID)。"""

    def __init__(self):
        super().__init__(uuid.UUID("3c9e7a41-6d2b-4f85-a1c3-7e5b9d2f4a60"))
        self.reports: list[tuple[int, int]] = []

    def on_message_received(self, msg: IncomingMessage) -> None:
        self.reports.append((msg.read_int32(), msg.read_int32()))

    def send_tracks(self, tracks: list[tuple[int, str]]) -> None:
        msg = OutgoingMessage()
        msg.write_int32(len(tracks))
        for seed, start in tracks:
            msg.write_int32(int(seed))
            msg.write_string(start)
        self.queue_message_to_send(msg)

    def pop_reports(self) -> list[tuple[int, int]]:
        reports, self.reports = self.reports, []
        return reports


@dataclass
class Episode:
    """終わったエピソードの記録。"""

    slot: int
    seed: int
    lapped: bool
    crashed: bool
    seconds: float
    ret: float


class RaceVecEnv:
    """コースの場面の並列環境。スロットの数 = num_procs × tracks。

    Args:
        num_procs: Unity の数。
        tracks: Unity 1 つあたりのコース(と車)の数。
        base_worker_id: 通信のポートの番号の始まり。
        seed: Unity の乱数の種(学習のときの始める位置に使う)。
        sample_tracks: 次に走る (コースの番号, 始め方) を n 個返す関数。
        obs: "ray"(距離センサー)か "camera"(前方カメラ)。
        margin: Unity の待ち行列に余分に積んでおくコースの数(コースの数に対する割合)。
        build: Unity のビルド。既定は Linux 向け。Windows 向けの exe(WSL から見たパス)も使える
            (カメラの描画は WSL の Linux より Windows の方が速い)。
    """

    def __init__(self, num_procs: int, tracks: int, base_worker_id: int, seed: int,
                 sample_tracks: Callable[[int], list[tuple[int, str]]], obs: str = "ray", margin: float = 0.25,
                 build: str = str(BUILD)):
        if build.endswith(".exe"):
            build = windows_launcher(build)
        self.sample_tracks = sample_tracks
        self.channels = [TrackChannel() for _ in range(num_procs)]
        initial = tracks + max(1, int(tracks * margin))

        def before_reset(i):
            self.channels[i].send_tracks(self.sample_tracks(initial))

        self.env = MultiAgentUnityVecEnv(build, num_procs, base_worker_id, seed,
                                         # カメラのときは描画が要る。窓は出さず(-batchmode)、GPU で画像だけ描く
                                         extra_args=("-tracks", str(tracks), "-obs", obs)
                                         + (("-batchmode",) if obs == "camera" else ()),
                                         side_channels=lambda i: [self.channels[i]],
                                         before_reset=before_reset, no_graphics=obs != "camera")
        self.num_envs = self.env.num_envs
        self.obs_size = self.env.obs_size
        self.current_seed = np.full(self.num_envs, -1, np.int64)
        self.ep_return = np.zeros(self.num_envs, np.float64)
        self.ep_length = np.zeros(self.num_envs, np.int64)
        self._apply_reports()
        if (self.current_seed < 0).any():
            raise RuntimeError("some cars did not report their first track")

    def _apply_reports(self) -> None:
        """Unity から届いた (agent_id, コースの番号) でスロットの今のコースを更新し、使った分のコースを補充する。"""
        for i, channel in enumerate(self.channels):
            reports = channel.pop_reports()
            for agent_id, seed in reports:
                self.current_seed[self.env.slot_of(i, agent_id)] = seed
            if reports and self.env.agent_ids is not None:
                channel.send_tracks(self.sample_tracks(len(reports)))

    @property
    def obs(self) -> np.ndarray:
        return self.env.obs

    def step(self, actions: np.ndarray):
        """1 回の判断(0.1 秒)を進める。(結果, 終わったエピソードの記録のリスト) を返す。"""
        seeds_before = self.current_seed.copy()
        result = self.env.step(actions)
        self.ep_return += result.reward
        self.ep_length += 1
        episodes = []
        done = result.terminated | result.truncated
        for slot in np.flatnonzero(done):
            # 場面の決まりで終わったのは「1 周した(+10)」か「ぶつかった(-10)」のどちらか
            lapped = bool(result.terminated[slot] and result.reward[slot] > LAP_REWARD / 2)
            crashed = bool(result.terminated[slot] and not lapped)
            episodes.append(Episode(int(slot), int(seeds_before[slot]), lapped, crashed,
                                    float(self.ep_length[slot] * DECISION_SECONDS), float(self.ep_return[slot])))
        self.ep_return[done] = 0
        self.ep_length[done] = 0
        self._apply_reports()
        return result, episodes

    def close(self) -> None:
        self.env.close()
