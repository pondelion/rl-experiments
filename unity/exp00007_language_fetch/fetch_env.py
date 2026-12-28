"""exp00007 の部屋の場面を、Python からエピソードの中身を指定して動かす並列環境(exp00006 の race_env.py と同じ作り)。

- エピソードの受け渡し(FetchChannel): Unity の FetchChannel.cs と対になるサイドチャンネル。
  Python からエピソードの列(instructions.EpisodeSpec.message)を送り、Unity は台車がエピソードを始めるたびに
  (agent_id, 配置の番号) を返す。
- FetchVecEnv: MultiAgentUnityVecEnv に、エピソードの補充と、終わったエピソードの記録(成功したか・判断の回数)を足したもの。

観測: 1 行 = 画像 3 × 64 × 64(0〜1、(C, H, W) の順)+ 持っているか 1 + 単語の番号 12。
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from mlagents_envs.side_channel.incoming_message import IncomingMessage
from mlagents_envs.side_channel.outgoing_message import OutgoingMessage
from mlagents_envs.side_channel.side_channel import SideChannel

from instructions import EpisodeSpec
from lib_common.envs.unity_gym import windows_launcher
from lib_common.envs.unity_multi_agent import MultiAgentUnityVecEnv

# WSL の Linux の Unity は、既定ではソフトウェアの描画(llvmpipe、CPU)になって遅い。Mesa の d3d12 を通して
# NVIDIA の GPU で描かせる(64 × 64 の画像・128 台で 1 秒あたりの判断の回数が 約 1.5 倍)
os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")

# linux_v2: エピソードに距離の上限(カリキュラム)を足した版。上限 0 のときの配置は前の版と同じ
BUILD = Path(__file__).resolve().parents[1] / "builds" / "exp00007" / "linux_v2" / "LanguageFetch.x86_64"
IMAGE_SIZE = 64
IMAGE_DIM = 3 * IMAGE_SIZE * IMAGE_SIZE
MAX_DECISIONS = 150


class FetchChannel(SideChannel):
    """Unity の FetchChannel.cs と対になるサイドチャンネル(同じ GUID)。"""

    def __init__(self):
        super().__init__(uuid.UUID("8b1f5c2e-4a7d-4e93-b6f0-2d9c3e7a5b14"))
        self.reports: list[tuple[int, int, tuple[int, ...]]] = []
        # 台車の番号 → 補助の損失の正解 (目標, 色だけ同じ物, 形だけ同じ物)。linux_v6 の -aux-labels 1 では目標だけ(残りは -1)、
        # linux_v7 の -aux-labels 2 では 3 つとも。最後のものだけ残す
        self.labels: dict[int, tuple[int, int, int]] = {}

    def on_message_received(self, msg: IncomingMessage) -> None:
        agent_id, seed = msg.read_int32(), msg.read_int32()
        if agent_id in (-1, -2):  # 補助の損失の正解のまとめ(FetchChannel.ReportLabels): 台数, (台車の番号, 正解 1 つか 3 つ) × 台数
            for _ in range(seed):
                agent = msg.read_int32()
                self.labels[agent] = ((msg.read_int32(), -1, -1) if agent_id == -1
                                      else (msg.read_int32(), msg.read_int32(), msg.read_int32()))
            return
        details = []  # linux_v3 から: 前のエピソードの結果と今の部屋の中身(FetchAgent.cs の OnEpisodeBegin)。古い版では空
        while not msg._at_end_of_buffer():
            details.append(msg.read_int32())
        self.reports.append((agent_id, seed, tuple(details)))

    def send_episodes(self, episodes: list[EpisodeSpec]) -> None:
        msg = OutgoingMessage()
        msg.write_int32(len(episodes))
        for e in episodes:
            for value in e.message():
                msg.write_int32(int(value))
        self.queue_message_to_send(msg)

    def pop_reports(self) -> list[tuple[int, int, tuple[int, ...]]]:
        reports, self.reports = self.reports, []
        return reports


@dataclass
class Episode:
    """終わったエピソードの記録。"""

    slot: int
    spec: EpisodeSpec
    success: bool
    terminated: bool  # 置いて終わった(成功か、違う物・違う台)。False なら 150 回の打ち切り
    decisions: int
    ret: float
    # linux_v3 からの詳しい記録(古い版では None)。
    # scene: 物ごとに (色, 形, 最初の視界に入っているか) × 3、台ごとに (色, 最初の視界に入っているか) × 2、目標の物・台の番号
    # outcome: (置いた物の色, 形, 置いた台の色, 終わったときに持っていた物の色, 形)。ないものは -1(色・形は番号)。
    #   linux_v5 からは後ろに (進んだ道のり cm, 出発点から最も離れた cm, 動いていない判断の数) が付く
    scene: tuple[int, ...] | None = None
    outcome: tuple[int, ...] | None = None


class FetchVecEnv:
    """部屋の場面の並列環境。スロットの数 = num_procs × rooms。

    Args:
        num_procs: Unity の数。
        rooms: Unity 1 つあたりの部屋(と台車)の数。
        base_worker_id: 通信のポートの番号の始まり。
        seed: Unity の乱数の種。
        sample_episodes: 次のエピソードの中身を n 個返す関数。
        margin: Unity の待ち行列に余分に積んでおくエピソードの数(部屋の数に対する割合)。
    """

    def __init__(self, num_procs: int, rooms: int, base_worker_id: int, seed: int,
                 sample_episodes: Callable[[int], list[EpisodeSpec]], margin: float = 0.25, build: str = str(BUILD),
                 still_penalty: float = 0.0, aux_labels: int = 0):
        if build.endswith(".exe"):
            build = windows_launcher(build)
        self.sample_episodes = sample_episodes
        self.channels = [FetchChannel() for _ in range(num_procs)]
        # 送ったがまだ始まっていないエピソード(配置の番号 → 同じ番号のものの列。学習ではたまたま同じ番号が重なる)
        self.pending: list[dict[int, list[EpisodeSpec]]] = [{} for _ in range(num_procs)]
        initial = rooms + max(1, int(rooms * margin))

        def before_reset(i):
            self._send(i, initial)

        self.env = MultiAgentUnityVecEnv(build, num_procs, base_worker_id, seed,
                                         # 画像を描くので窓は出さず(-batchmode)、描画はする
                                         extra_args=("-rooms", str(rooms), "-batchmode")
                                         # 動かないことへの罰(linux_v5 から。FetchAgent.StillPenalty)
                                         + (("-still-penalty", str(still_penalty)) if still_penalty > 0 else ())
                                         # 補助の損失の正解を判断ごとに送らせる(linux_v6 から。FetchChannel.ReportLabels)
                                         + (("-aux-labels", str(int(aux_labels))) if aux_labels else ()),
                                         side_channels=lambda i: [self.channels[i]],
                                         before_reset=before_reset, no_graphics=False)
        self.num_envs = self.env.num_envs
        self.obs_size = self.env.obs_size
        self.current: list[EpisodeSpec | None] = [None] * self.num_envs
        self.scene: list[tuple[int, ...] | None] = [None] * self.num_envs
        # 今の観測の時点の補助の損失の正解 (スロット, [目標, 色だけ同じ物, 形だけ同じ物])。
        # 0 視界の外、1 左、2 中央、3 右。届いていないものは -1 = 使わない
        self.labels = np.full((self.num_envs, 3), -1, np.int64)
        self.ep_return = np.zeros(self.num_envs, np.float64)
        self.ep_length = np.zeros(self.num_envs, np.int64)
        self._apply_reports()
        if any(c is None for c in self.current):
            raise RuntimeError("some carts did not report their first episode")

    def _send(self, proc: int, n: int) -> None:
        episodes = self.sample_episodes(n)
        for e in episodes:
            self.pending[proc].setdefault(e.seed, []).append(e)
        self.channels[proc].send_episodes(episodes)

    def _apply_reports(self) -> None:
        """Unity から届いた (agent_id, 配置の番号) でスロットの今のエピソードを更新し、使った分を補充する。"""
        outcomes = {}
        for i, channel in enumerate(self.channels):
            reports = channel.pop_reports()
            for agent_id, seed, details in reports:
                same = self.pending[i][seed]
                slot = self.env.slot_of(i, agent_id)
                self.current[slot] = same.pop(0)
                if details:
                    # linux_v5 から、部屋の中身(15 個)の後ろに前のエピソードの動き(道のり cm, 出発点から最も離れた cm,
                    # 動いていない判断の数)が付く。outcome の後ろにつなげる
                    outcomes[slot], self.scene[slot] = details[:5] + details[20:], details[5:20]
                if not same:
                    del self.pending[i][seed]
            if channel.labels and self.env.agent_ids is not None:
                for agent, label in channel.labels.items():
                    try:
                        self.labels[self.env.slot_of(i, agent)] = label
                    except (KeyError, IndexError, ValueError):
                        pass  # まだスロットのない台車
                channel.labels = {}
            if reports and self.env.agent_ids is not None:
                self._send(i, len(reports))
        return outcomes

    @property
    def obs(self) -> np.ndarray:
        return self.env.obs

    def step(self, actions: np.ndarray):
        """1 回の判断(0.2 秒)を進める。(結果, 終わったエピソードの記録のリスト) を返す。"""
        before, before_scene = list(self.current), list(self.scene)
        result = self.env.step(actions)
        self.ep_return += result.reward
        self.ep_length += 1
        episodes = []
        done = result.terminated | result.truncated
        for slot in np.flatnonzero(done):
            # 成功のときだけ報酬が 0.1 を超える(1 − 0.9 × 判断の回数 / 150 ≥ 0.1、つかんだ報酬 0.1 と合わせて 0.2 以上)
            success = bool(result.terminated[slot] and result.reward[slot] > 0.05)
            episodes.append(Episode(int(slot), before[slot], success, bool(result.terminated[slot]),
                                    int(self.ep_length[slot]), float(self.ep_return[slot]), before_scene[slot]))
        self.ep_return[done] = 0
        self.ep_length[done] = 0
        outcomes = self._apply_reports()  # 終わったエピソードの結果は、同じ台車の次のエピソードの知らせに付いてくる
        for e in episodes:
            e.outcome = outcomes.get(e.slot)
        return result, episodes

    def close(self) -> None:
        self.env.close()
