"""exp00008 の 2 対 2 のボール運びの場面を、Python から試合を決めて動かす並列環境。

1 つの Unity の中に場を多数並べ(場ごとに 4 体)、全エージェントを 1 つの並列環境のスロットとして扱う
(lib_common の MultiAgentUnityVecEnv)。試合の中身(配置の乱数の種と、4 体を誰が動かすか)は Python が決め、
サイドチャンネルで場ごとに前もって送る。Unity は試合を始めるたびに (場, 試合の番号, 4 体の agent_id) を返すので、
それでスロットと「どの場の、どのチームの、何番目か」を対応づける。

4 体を誰が動かすか:
    Unity の側(Controller): POLICY(Python が送る行動を使う)、手で書いた相手(CHASER・KEEPER・SUPPORT)、RANDOM。
    POLICY の体をどの方策が動かすかは Python の側で決める(Match.players)。Unity は知らない。
"""

from __future__ import annotations

import itertools
import uuid
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable

import numpy as np
from mlagents_envs.side_channel.side_channel import IncomingMessage, OutgoingMessage, SideChannel

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib_common.envs.unity_multi_agent import MultiAgentUnityVecEnv, StepResult  # noqa: E402

BUILD = Path(__file__).resolve().parents[1] / "builds" / "exp00008" / "linux_v5" / "TeamBall.x86_64"
# 条件 5(参考): 光線の代わりに前向きのカメラの画像を観測にする場面(画像を描くので画面ありで動かす)
CAMERA_BUILD = Path(__file__).resolve().parents[1] / "builds" / "exp00008" / "linux_cam_v1" / "TeamBall.x86_64"
BRANCHES = (3, 3, 3, 14)  # 前後、左右、向き、蹴る(蹴らない + −30°〜+30° の 5° 刻み 13 方向。BallAgent.Branches)


class Controller(IntEnum):
    """1 体を誰が動かすか(BallAgent.Controller と同じ番号)。"""

    POLICY = 0
    CHASER = 1
    KEEPER = 2
    SUPPORT = 3
    RANDOM = 4


@dataclass
class Match:
    """1 試合の中身。

    Attributes:
        seed: 始まりの配置の乱数の種。
        controllers: 4 体(青 0・青 1・橙 0・橙 1)を Unity の側で誰が動かすか。
        players: 青・橙のチームを Python の側でどの方策が動かすか(方策の名前など。手で書いた相手のチームは None)。
        tag: 呼び出し側が結果の集計に使う任意の値。
        match_id: 送るときに付ける番号。
    """

    seed: int
    controllers: tuple[int, int, int, int] = (0, 0, 0, 0)
    players: tuple[Any, Any] = (None, None)
    tag: Any = None
    match_id: int = -1


@dataclass
class MatchResult:
    """終わった試合。blue = 1 青が入れた、−1 橙が入れた、0 引き分け(時間切れ)。"""

    match: Match
    blue: int
    decisions: int


class BallChannel(SideChannel):
    """team_ball の BallChannel.cs と対になるサイドチャンネル。"""

    def __init__(self):
        super().__init__(uuid.UUID("3e6a9d4b-7c21-4f58-9b0e-5a1d2c8f6e47"))
        self.reports: list[tuple[int, int, tuple[int, ...]]] = []

    def on_message_received(self, msg: IncomingMessage) -> None:
        arena, match_id = msg.read_int32(), msg.read_int32()
        self.reports.append((arena, match_id, tuple(msg.read_int32() for _ in range(4))))

    def send_matches(self, matches: list[tuple[int, Match]]) -> None:
        """(場の番号, 試合) の列を送る。"""
        msg = OutgoingMessage()
        msg.write_int32(len(matches))
        for arena, m in matches:
            for v in (arena, m.match_id, m.seed, *m.controllers):
                msg.write_int32(int(v))
        self.queue_message_to_send(msg)

    def pop_reports(self) -> list[tuple[int, int, tuple[int, ...]]]:
        reports, self.reports = self.reports, []
        return reports


class TeamBallVecEnv:
    """ボール運びの場面の並列環境。スロットの数 = num_procs × arenas × 4。

    Args:
        num_procs: Unity の数。
        arenas: Unity 1 つあたりの場の数。
        base_worker_id: 通信のポートの番号の始まり。
        seed: Unity の乱数の種。
        next_match: 場の番号(全体の通し番号)を受け取り、その場の次の試合を返す関数。
        build: Unity の実行ファイル。
        progress_reward: ボールの前進の報酬の係数(Unity の -progressReward。0 なら無し)。
        no_graphics: 画面なしで動かすか(カメラの画像を観測にするときは False)。

    Attributes:
        team, index, arena: スロットごとのチーム(0 青・1 橙)、チームの中の番号、場の通し番号。形 (num_envs,)。
        current: 場ごとの今の試合。
    """

    def __init__(self, num_procs: int, arenas: int, base_worker_id: int, seed: int,
                 next_match: Callable[[int], Match], build: str = str(BUILD), progress_reward: float = 0.0,
                 no_graphics: bool = True):
        self.next_match = next_match
        self.arenas_per_proc = arenas
        self.num_arenas = num_procs * arenas
        self.channels = [BallChannel() for _ in range(num_procs)]
        self.ids = itertools.count()
        self.pending: dict[int, Match] = {}  # 送ったがまだ始まっていない試合(番号 → 試合)
        self.current: list[Match | None] = [None] * self.num_arenas

        def before_reset(i):
            # 場ごとに 2 試合ずつ送る(1 つは最初の試合、1 つは次の試合として Unity の待ち行列に置いておく)
            for _ in range(2):
                self._send(i, range(arenas))

        self.env = MultiAgentUnityVecEnv(build, num_procs, base_worker_id, seed,
                                         extra_args=("-arenas", str(arenas), "-progressReward", str(progress_reward)),
                                         side_channels=lambda i: [self.channels[i]], before_reset=before_reset,
                                         no_graphics=no_graphics)
        self.num_envs = self.env.num_envs
        self.obs_size = self.env.obs_size
        self.team = np.full(self.num_envs, -1, np.int64)
        self.index = np.full(self.num_envs, -1, np.int64)
        self.arena = np.full(self.num_envs, -1, np.int64)
        self.slots_of_arena = np.full((self.num_arenas, 4), -1, np.int64)  # 場ごとの 4 体のスロット(青 0・青 1・橙 0・橙 1)
        self.decisions = np.zeros(self.num_arenas, np.int64)
        self._apply_reports()
        if (self.slots_of_arena < 0).any() or any(m is None for m in self.current):
            raise RuntimeError("some arenas did not report their first match")

    def _send(self, proc: int, local_arenas) -> None:
        matches = []
        for a in local_arenas:
            m = self.next_match(proc * self.arenas_per_proc + a)
            m.match_id = next(self.ids)
            self.pending[m.match_id] = m
            matches.append((a, m))
        self.channels[proc].send_matches(matches)

    def _apply_reports(self) -> None:
        """Unity から届いた試合の始まりで、場の今の試合とスロットの対応を更新し、使った分の試合を補充する。"""
        for proc, channel in enumerate(self.channels):
            started = []
            for local, match_id, agent_ids in channel.pop_reports():
                arena = proc * self.arenas_per_proc + local
                self.current[arena] = self.pending.pop(match_id)
                self.decisions[arena] = 0
                for k, agent_id in enumerate(agent_ids):
                    slot = self.env.slot_of(proc, agent_id)
                    self.slots_of_arena[arena, k] = slot
                    self.team[slot], self.index[slot], self.arena[slot] = k // 2, k % 2, arena
                started.append(local)
            if started:
                self._send(proc, started)

    @property
    def obs(self) -> np.ndarray:
        return self.env.obs

    def controllers(self) -> np.ndarray:
        """スロットごとの今の Controller。形 (num_envs,)。"""
        out = np.zeros(self.num_envs, np.int64)
        for arena, m in enumerate(self.current):
            out[self.slots_of_arena[arena]] = m.controllers
        return out

    def players(self) -> list[Any]:
        """スロットごとに、それを動かす Python の側の方策(Match.players のチームの値。手で書いた相手などは None)。"""
        out = [None] * self.num_envs
        for arena, m in enumerate(self.current):
            for k, slot in enumerate(self.slots_of_arena[arena]):
                out[slot] = m.players[k // 2] if m.controllers[k] == Controller.POLICY else None
        return out

    def step(self, actions: np.ndarray) -> tuple[StepResult, list[MatchResult]]:
        """全スロットの行動 (num_envs, 4) で 1 回の判断(0.1 秒)を進める。(結果, 終わった試合) を返す。"""
        before = list(self.current)
        result = self.env.step(actions)
        self.decisions += 1
        finished = []
        done = result.terminated | result.truncated
        for arena in np.unique(self.arena[done]):
            blue_slot = self.slots_of_arena[arena, 0]
            # 終わりの報酬はゴールの ±1 にボールの前進の報酬(1 歩で高々 0.05 ほど)が足されたものなので、0.5 で分ける
            r = result.reward[blue_slot]
            blue = (1 if r > 0.5 else -1 if r < -0.5 else 0) if result.terminated[blue_slot] else 0
            finished.append(MatchResult(before[arena], blue, int(self.decisions[arena])))
        self._apply_reports()
        return result, finished

    def close(self) -> None:
        self.env.close()
