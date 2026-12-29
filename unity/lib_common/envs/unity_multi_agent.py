"""1 つの Unity の実行の中に多数のエージェントを並べた場面を、まとめて 1 つの並列環境として使う部品。

unity_gym.py の make_vec_env は、Unity を 1 つ起動するごとにエージェント 1 体(gymnasium の環境 1 つ)にする。
Python との通信が 1 手ごとに 1 往復かかるので、観測が軽い場面では通信が律速になる。
ここでは ML-Agents の低水準の API(UnityEnvironment の get_steps / set_actions / step)を直接使い、
1 回の通信で、その Unity の中の全エージェントの 1 手を進める。Unity を複数起動し、スレッドで同時に進める。

前提(場面の側で守ること):
- エージェントは毎回の手で行動を決める(DecisionRequester の DecisionPeriod = 1)。
- エージェントの数は途中で変わらない。ML-Agents 4.2.0 では agent_id はエージェントごとに一定なので、
  (Unity の番号, agent_id の小さい順) で並べた位置を「スロット」(並列環境の何番目か)とする。
- エピソードが終わったエージェントは、同じ通信の中に、終わりの記録(TerminalSteps)と次のエピソードの最初の観測
  (DecisionSteps)の両方が来る。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.side_channel import SideChannel


@dataclass
class StepResult:
    """1 手進めた結果。どれも先頭の次元がスロット(並列環境の数)。"""

    obs: np.ndarray          # 次に行動を決めるときの観測(エピソードが終わったスロットは、次のエピソードの最初の観測)
    reward: np.ndarray       # この手の報酬
    terminated: np.ndarray   # エピソードが場面の決まりで終わった(例: 解けた)
    truncated: np.ndarray    # エピソードが打ち切られた(最大の手数)。価値の見積もりで後を補う
    final_obs: np.ndarray    # 終わったスロットの、終わった時点の観測(それ以外のスロットは obs と同じ)


class MultiAgentUnityVecEnv:
    """Unity を num_procs 個起動し、その中の全エージェントを 1 つの並列環境として扱う。

    Args:
        build_path: Unity の実行ファイルのパス(Linux 向けのビルド)。
        num_procs: 起動する Unity の数。
        base_worker_id: 通信のポートの番号の始まり。別の学習を同時に動かすときはずらす。
        seed: Unity の中の乱数の種。Unity ごとに seed + i を使う。
        extra_args: Unity の実行ファイルに渡す引数(例: ("-boards", "128"))。
        side_channels: Unity ごとのサイドチャンネルを作る関数(Unity の番号 → チャンネルのリスト)。
        before_reset: 最初のリセットの前に呼ぶ関数(Unity の番号)。リセットの前に場面へ送っておきたいものに使う。
        no_graphics: 描画なしで起動するか(カメラの画像を観測に使う場面では False)。

    観測が複数(例: カメラの画像と数値)のときは、それぞれを平らにして観測の順につないだ 1 本の数値の列にする。
    行動は、離散なら整数(枝が 1 つなら形 (num_envs,)、複数なら (num_envs, 枝の数))、連続なら実数(形 (num_envs, 行動の数))で渡す。
    """

    def __init__(self, build_path: str, num_procs: int, base_worker_id: int, seed: int,
                 extra_args: tuple[str, ...] = (), side_channels=None, before_reset=None, no_graphics: bool = True):
        self.channels = [side_channels(i) if side_channels else [] for i in range(num_procs)]
        self.pool = ThreadPoolExecutor(num_procs)

        def launch(i):
            # Unity のログは標準出力に出さない(-logFile で捨てる)
            env = UnityEnvironment(file_name=build_path, worker_id=base_worker_id + i, seed=seed + i,
                                   no_graphics=no_graphics, additional_args=["-logFile", "/dev/null", *extra_args],
                                   side_channels=self.channels[i])
            if before_reset:
                before_reset(i)
            env.reset()  # エージェントの情報(behavior_specs)は最初のリセットの後に届く
            return env

        self.envs = list(self.pool.map(launch, range(num_procs)))
        # 動いているエージェントがいる behavior を使う(場面の作りによっては、起動直後に止めたエージェントの
        # behavior も登録されて残るため)
        self.behavior = next(b for b in self.envs[0].behavior_specs if len(self.envs[0].get_steps(b)[0]) > 0)
        spec = self.envs[0].behavior_specs[self.behavior]
        self.obs_shapes = [tuple(o.shape) for o in spec.observation_specs]
        self.obs_size = int(sum(np.prod(s) for s in self.obs_shapes))
        self.continuous = spec.action_spec.continuous_size > 0
        self.action_dim = spec.action_spec.continuous_size
        self.num_actions = spec.action_spec.discrete_branches[0] if not self.continuous else 0
        # 離散の枝ごとの選択肢の数(枝が 1 つなら (num_actions,))
        self.branches = tuple(spec.action_spec.discrete_branches)
        # Unity ごとの agent_id の並び(スロットの順)
        self.agent_ids = [np.sort(env.get_steps(self.behavior)[0].agent_id) for env in self.envs]
        self.offsets = np.cumsum([0] + [len(a) for a in self.agent_ids])
        self.num_envs = int(self.offsets[-1])
        self._obs = np.zeros((self.num_envs, self.obs_size), np.float32)
        for i, env in enumerate(self.envs):
            decision, _ = env.get_steps(self.behavior)
            self._obs[self._slots(i, decision.agent_id)] = self._flat(decision.obs)

    @staticmethod
    def _flat(obs: list[np.ndarray]) -> np.ndarray:
        """観測の列(それぞれ (エージェントの数, ...))を、平らにしてつなぐ。観測が 1 つで平らならそのまま。"""
        if len(obs) == 1 and obs[0].ndim == 2:
            return obs[0]
        return np.concatenate([o.reshape(len(o), -1) for o in obs], axis=1)

    def _slots(self, proc: int, agent_ids: np.ndarray) -> np.ndarray:
        """Unity proc の agent_id の列を、スロットの番号の列にする。"""
        return self.offsets[proc] + np.searchsorted(self.agent_ids[proc], agent_ids)

    def slot_of(self, proc: int, agent_id: int) -> int:
        """Unity proc のエージェント agent_id のスロットの番号。"""
        return int(self._slots(proc, np.array([agent_id]))[0])

    @property
    def obs(self) -> np.ndarray:
        """今の観測(スロットの順)。"""
        return self._obs

    def step(self, actions: np.ndarray) -> StepResult:
        """全スロットの行動(離散: 整数、形 (num_envs,)。連続: 実数、形 (num_envs, 行動の数))で 1 手進める。"""
        n = self.num_envs
        reward = np.zeros(n, np.float32)
        terminated = np.zeros(n, bool)
        truncated = np.zeros(n, bool)
        final_obs = None

        def run(i):
            ids = self.agent_ids[i]
            a = actions[self.offsets[i]:self.offsets[i + 1]]
            # set_actions は get_steps の DecisionSteps の並び(agent_id の順とは限らない)に合わせて渡す
            decision, _ = self.envs[i].get_steps(self.behavior)
            order = np.searchsorted(ids, decision.agent_id)
            if self.continuous:
                tup = ActionTuple(continuous=a.reshape(len(a), -1).astype(np.float32)[order])
            else:
                # 枝が 1 つなら (n,)、複数なら (n, 枝の数) で渡される。どちらも (n, 枝の数) にする
                tup = ActionTuple(discrete=a.reshape(len(a), -1).astype(np.int32)[order])
            self.envs[i].set_actions(self.behavior, tup)
            self.envs[i].step()
            return self.envs[i].get_steps(self.behavior)

        results = list(self.pool.map(run, range(len(self.envs))))
        new_obs = self._obs.copy()
        for i, (decision, terminal) in enumerate(results):
            if len(terminal) > 0:
                slots = self._slots(i, terminal.agent_id)
                if final_obs is None:
                    final_obs = new_obs.copy()
                final_obs[slots] = self._flat(terminal.obs)
                reward[slots] = terminal.reward
                truncated[slots] = terminal.interrupted
                terminated[slots] = ~terminal.interrupted
            slots = self._slots(i, decision.agent_id)
            if len(slots) != len(self.agent_ids[i]):
                raise RuntimeError(f"Unity {i}: {len(slots)} of {len(self.agent_ids[i])} agents requested a decision")
            new_obs[slots] = self._flat(decision.obs)
            # 続いているスロットの報酬は DecisionSteps にある(終わったスロットは TerminalSteps の値を使う)
            cont = ~(terminated[slots] | truncated[slots])
            reward[slots[cont]] = decision.reward[cont]
        self._obs = new_obs
        return StepResult(new_obs, reward, terminated, truncated, new_obs if final_obs is None else final_obs)

    def close(self) -> None:
        for env in self.envs:
            env.close()
        self.pool.shutdown()
