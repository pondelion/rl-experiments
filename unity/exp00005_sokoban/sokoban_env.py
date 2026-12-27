"""exp00005 の倉庫番の場面を、Python から面を指定して動かす並列環境。

- 面の集まり(LevelBank): Boxoban(DeepMind の公開の面)と、make_levels.py で作った箱 1〜3 個の面を、
  番号(タグ)で引けるようにする。タグ = 集まりの番号 × 10,000,000 + 集まりの中の番号。
- 面の受け渡し(LevelChannel): Unity の LevelChannel.cs と対になるサイドチャンネル。
  Python から面の列を送り、Unity は盤面がエピソードを始めるたびに (agent_id, タグ) を返す。
- SokobanVecEnv: MultiAgentUnityVecEnv に面の補充と、終わったエピソードの記録(タグ・解けたか・手数・報酬の和)を足したもの。
  次の面は sample_levels(個数) が決める(学習の条件ごとに、一様・カリキュラム・Prioritized Level Replay)。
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

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
BOXOBAN_DIR = DATA_DIR / "boxoban-levels"
GENERATED_DIR = DATA_DIR / "exp00005_levels"

# 面の集まり: 名前 → ファイル(Boxoban は 1,000 面ずつのファイルの並び)。順番がタグの集まりの番号になる
LEVEL_SETS = {
    "boxoban_train": ("boxoban", "unfiltered/train"),
    "boxoban_valid": ("boxoban", "unfiltered/valid"),
    "boxoban_test": ("boxoban", "unfiltered/test"),
    "boxoban_medium_valid": ("boxoban", "medium/valid"),
    "boxoban_hard": ("boxoban", "hard"),
    **{f"boxes{n}_{split}": ("generated", f"boxes{n}/{split}.txt") for n in (1, 2, 3) for split in ("train", "valid", "test")},
}
TAG_BASE = 10_000_000


def parse_levels(text: str) -> list[str]:
    """Boxoban の形式(「; 番号」の行の後に 10 行の盤面)のテキストから、面の文字列(100 文字)の列を作る。"""
    levels, rows = [], []
    for line in text.split("\n"):
        if line.startswith(";"):
            if len(rows) == 10:
                levels.append("".join(rows))
            rows = []
        elif line.strip("\r"):
            rows.append(line.rstrip("\r").ljust(10)[:10])
    if len(rows) == 10:
        levels.append("".join(rows))
    return levels


class LevelBank:
    """面の集まりを読み込み、タグで面の文字列を引く。読み込みは使う集まりだけ、初めて使うときに行う。"""

    def __init__(self):
        self._sets: dict[str, list[str]] = {}

    def levels(self, name: str) -> list[str]:
        if name not in self._sets:
            kind, rel = LEVEL_SETS[name]
            if kind == "boxoban":
                files = sorted((BOXOBAN_DIR / rel).glob("*.txt"))
                self._sets[name] = [lv for f in files for lv in parse_levels(f.read_text())]
            else:
                self._sets[name] = parse_levels((GENERATED_DIR / rel).read_text())
            if not self._sets[name]:
                raise FileNotFoundError(f"no levels for {name}")
        return self._sets[name]

    @staticmethod
    def tag(name: str, index: int) -> int:
        return list(LEVEL_SETS).index(name) * TAG_BASE + index

    @staticmethod
    def set_name(tag: int) -> str:
        return list(LEVEL_SETS)[tag // TAG_BASE]

    def text(self, tag: int) -> str:
        return self.levels(self.set_name(tag))[tag % TAG_BASE]


class LevelChannel(SideChannel):
    """Unity の LevelChannel.cs と対になるサイドチャンネル(同じ GUID)。"""

    def __init__(self):
        super().__init__(uuid.UUID("8f5a3c2e-4b1d-4e6a-9c7f-2d3b5a6e8f10"))
        self.reports: list[tuple[int, int]] = []

    def on_message_received(self, msg: IncomingMessage) -> None:
        self.reports.append((msg.read_int32(), msg.read_int32()))

    def send_levels(self, levels: list[tuple[int, str]]) -> None:
        msg = OutgoingMessage()
        msg.write_int32(len(levels))
        for tag, text in levels:
            msg.write_int32(int(tag))
            msg.write_string(text)
        self.queue_message_to_send(msg)

    def pop_reports(self) -> list[tuple[int, int]]:
        reports, self.reports = self.reports, []
        return reports


@dataclass
class Episode:
    """終わったエピソードの記録。"""

    slot: int
    tag: int
    solved: bool
    length: int
    ret: float


class SokobanVecEnv:
    """倉庫番の場面の並列環境。スロットの数 = num_procs × boards。

    Args:
        build_path: Linux 向けのビルド。
        num_procs: Unity の数。
        boards: Unity 1 つあたりの盤面の数。
        base_worker_id: 通信のポートの番号の始まり。
        seed: Unity の乱数の種(倉庫番は乱数を使わないが、ML-Agents に渡す)。
        bank: 面の集まり。
        sample_levels: 次に出す面のタグを n 個返す関数。
        margin: Unity の待ち行列に余分に積んでおく面の数(盤面の数に対する割合)。
    """

    def __init__(self, build_path: str, num_procs: int, boards: int, base_worker_id: int, seed: int,
                 bank: LevelBank, sample_levels: Callable[[int], list[int]], margin: float = 0.25):
        self.bank = bank
        self.sample_levels = sample_levels
        self.level_channels = [LevelChannel() for _ in range(num_procs)]
        initial = boards + max(1, int(boards * margin))

        def before_reset(i):
            self.level_channels[i].send_levels(self._levels(initial))

        self.env = MultiAgentUnityVecEnv(build_path, num_procs, base_worker_id, seed,
                                         extra_args=("-boards", str(boards)),
                                         side_channels=lambda i: [self.level_channels[i]],
                                         before_reset=before_reset)
        self.num_envs = self.env.num_envs
        self.current_tag = np.full(self.num_envs, -1, np.int64)
        self.ep_return = np.zeros(self.num_envs, np.float64)
        self.ep_length = np.zeros(self.num_envs, np.int64)
        self._apply_reports()
        if (self.current_tag < 0).any():
            raise RuntimeError("some boards did not report their first level")

    def _levels(self, n: int) -> list[tuple[int, str]]:
        return [(t, self.bank.text(t)) for t in self.sample_levels(n)]

    def _apply_reports(self) -> None:
        """Unity から届いた (agent_id, タグ) で、スロットの今の面を更新し、使った分の面を補充する。"""
        for i, channel in enumerate(self.level_channels):
            reports = channel.pop_reports()
            for agent_id, tag in reports:
                self.current_tag[self.env.slot_of(i, agent_id)] = tag
            if reports and self.env.agent_ids is not None:
                channel.send_levels(self._levels(len(reports)))

    @property
    def obs(self) -> np.ndarray:
        return self.env.obs

    def step(self, actions: np.ndarray):
        """1 手進める。(結果, 終わったエピソードの記録のリスト, 終わる前の各スロットの面のタグ) を返す。"""
        tags_before = self.current_tag.copy()
        result = self.env.step(actions)
        self.ep_return += result.reward
        self.ep_length += 1
        episodes = []
        done = result.terminated | result.truncated
        for slot in np.flatnonzero(done):
            episodes.append(Episode(int(slot), int(tags_before[slot]), bool(result.terminated[slot]),
                                    int(self.ep_length[slot]), float(self.ep_return[slot])))
        self.ep_return[done] = 0
        self.ep_length[done] = 0
        self._apply_reports()
        return result, episodes, tags_before

    def close(self) -> None:
        self.env.close()
