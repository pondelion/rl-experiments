"""exp00012 のマグカップを掛ける場面を、Python から物の番号を指定して動かす並列環境(exp00006 の race_env.py と同じ作り)。

- 物の番号の受け渡し(SeedChannel): Unity の SeedChannel.cs と対になるサイドチャンネル。
  Python から (物の番号, 始め方) の列を送り、Unity は腕がエピソードを始めるたびに (agent_id, 物の番号) を返す。
  始め方は "random"(腕の始めの姿勢の乱れはランダム。学習)か "fixed"(乱れも物の番号で決める。評価)。
- ArmVecEnv: MultiAgentUnityVecEnv に物の補充と、終わったエピソードの記録(成功したか・落としたか・時間)を足したもの。

物の番号の分け方: 学習 0〜999,999、val 1,000,000〜1,000,099、test 2,000,000〜2,000,099。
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

from lib_common.envs.unity_multi_agent import MultiAgentUnityVecEnv

BUILD = Path(__file__).resolve().parents[1] / "builds" / "exp00012" / "linux" / "ArmMug.x86_64"
TRAIN_SEEDS = 1_000_000
VAL_START, TEST_START, HELD_OUT = 1_000_000, 2_000_000, 100
DECISION_SECONDS = 0.1  # 判断 1 回の時間(物理 0.002 秒 × 50)
# 成功した判断の報酬は、その回の報酬(掛かった段で 1.25 以上)+ 残りの判断の数 × 2.75 なので 4 以上。
# 成功せずに終わる(落とした)判断の報酬は、掛かる前の段の最大 2.25 以下。その間の 3 で分ける
SUCCESS_REWARD = 3.0


class SeedChannel(SideChannel):
    """Unity の SeedChannel.cs と対になるサイドチャンネル(同じ GUID)。"""

    def __init__(self):
        super().__init__(uuid.UUID("7d4b2e19-3a6c-4f81-9b2d-5e8a1c7f3b40"))
        self.reports: list[tuple[int, int]] = []

    def on_message_received(self, msg: IncomingMessage) -> None:
        self.reports.append((msg.read_int32(), msg.read_int32()))

    def send_seeds(self, seeds: list[tuple[int, str]]) -> None:
        msg = OutgoingMessage()
        msg.write_int32(len(seeds))
        for seed, start in seeds:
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
    success: bool
    dropped: bool  # 机から落として終わった
    seconds: float
    ret: float


class ArmVecEnv:
    """マグカップを掛ける場面の並列環境。スロットの数 = num_procs × areas。

    Args:
        num_procs: Unity の数。
        areas: Unity 1 つあたりの場(机・腕・物)の数。
        base_worker_id: 通信のポートの番号の始まり。
        seed: Unity の乱数の種。
        sample_seeds: 次に使う (物の番号, 始め方) を n 個返す関数。
        margin: Unity の待ち行列に余分に積んでおく物の数(場の数に対する割合)。
    """

    def __init__(self, num_procs: int, areas: int, base_worker_id: int, seed: int,
                 sample_seeds: Callable[[int], list[tuple[int, str]]], margin: float = 0.25, build: str = str(BUILD)):
        self.sample_seeds = sample_seeds
        self.channels = [SeedChannel() for _ in range(num_procs)]
        initial = areas + max(1, int(areas * margin))

        def before_reset(i):
            self.channels[i].send_seeds(self.sample_seeds(initial))

        self.env = MultiAgentUnityVecEnv(build, num_procs, base_worker_id, seed, extra_args=("-areas", str(areas)),
                                         side_channels=lambda i: [self.channels[i]], before_reset=before_reset,
                                         no_graphics=True)
        self.num_envs = self.env.num_envs
        self.obs_size = self.env.obs_size
        self.current_seed = np.full(self.num_envs, -1, np.int64)
        self.ep_return = np.zeros(self.num_envs, np.float64)
        self.ep_length = np.zeros(self.num_envs, np.int64)
        self._apply_reports()
        if (self.current_seed < 0).any():
            raise RuntimeError("some arms did not report their first seed")

    def _apply_reports(self) -> None:
        """Unity から届いた (agent_id, 物の番号) でスロットの今の物を更新し、使った分の物を補充する。"""
        for i, channel in enumerate(self.channels):
            reports = channel.pop_reports()
            for agent_id, seed in reports:
                self.current_seed[self.env.slot_of(i, agent_id)] = seed
            if reports and self.env.agent_ids is not None:
                channel.send_seeds(self.sample_seeds(len(reports)))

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
            success = bool(result.terminated[slot] and result.reward[slot] > SUCCESS_REWARD)
            dropped = bool(result.terminated[slot] and not success)
            episodes.append(Episode(int(slot), int(seeds_before[slot]), success, dropped,
                                    float(self.ep_length[slot] * DECISION_SECONDS), float(self.ep_return[slot])))
        self.ep_return[done] = 0
        self.ep_length[done] = 0
        self._apply_reports()
        return result, episodes

    def close(self) -> None:
        self.env.close()
