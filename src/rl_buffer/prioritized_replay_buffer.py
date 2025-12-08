from dataclasses import dataclass
from typing import Mapping, Any

import numpy as np
from numpy.typing import DTypeLike

from .base_buffer import BaseBuffer, ResetStrategy
from .replay_buffer import ReplayBatch
from .stats_tracker import StatsTracker
from .utils.sum_tree import SumTree


@dataclass
class PrioritizedReplayBatch(ReplayBatch):
    """
    包含重要性采样权重和样本索引的数据批次。
    """

    indices: np.ndarray
    weights: np.ndarray


class PrioritizedReplayBuffer(BaseBuffer):
    def __init__(
        self,
        buffer_size: int,
        num_envs: int,
        obs_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        stats_tracker: StatsTracker,
        alpha: float = 0.6,
        beta: float = 0.4,
        epsilon: float = 1e-6,
        obs_dtype: DTypeLike = np.float32,
        action_dtype: DTypeLike = np.float32,
        device: str = "cpu",
        reset_strategy: ResetStrategy = ResetStrategy.RECURRENT,
    ):
        # -- Base-Inheritance ---
        super().__init__(
            buffer_size=buffer_size,
            num_envs=num_envs,
            stats_tracker=stats_tracker,
            device=device,
            reset_strategy=reset_strategy,
        )

        # --- PER 特有参数 ---
        self.obs_shape = obs_shape
        self.action_shape = action_shape

        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon

        self.sum_tree = SumTree(self.total_capacity)
        self._max_priority = 1.0

        # --- Buffer States ---
        self._observations = np.zeros(
            (buffer_size, num_envs, *obs_shape), dtype=obs_dtype
        )
        self._actions = np.zeros(
            (buffer_size, num_envs, *action_shape), dtype=action_dtype
        )
        self._rewards = np.zeros((buffer_size, num_envs), dtype=np.float32)
        self._dones = np.zeros((buffer_size, num_envs), dtype=bool)
        self._truncateds = np.zeros((buffer_size, num_envs), dtype=bool)
        self._next_observations = np.zeros(
            (buffer_size, num_envs, *obs_shape), dtype=np.float32
        )

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        truncated: np.ndarray,
        next_obs: np.ndarray,
        infos: Mapping[str, Any] = {},
        done_reasons: list[str | None] = [],
    ) -> None:
        """
        将新的 transition 添加到 buffer 中，并赋予其当前最大优先级。
        """
        with self.add_context() as pos:
            self._observations[pos] = obs
            self._actions[pos] = action
            self._rewards[pos] = reward
            self._dones[pos] = done
            self._truncateds[pos] = truncated
            self._next_observations[pos] = next_obs
            for i in range(self.num_envs):
                self.sum_tree.add(self._max_priority)

            self._stats_tracker.update(done, reward, infos, done_reasons)

    def get(self, batch_size: int, beta: float | None = None) -> PrioritizedReplayBatch:
        """
        根据优先级采样一批数据，并计算重要性采样权重。
        """
        if beta is None:
            beta = self.beta

        indices = np.zeros(batch_size, dtype=int)
        priorities = np.zeros(batch_size, dtype=float)

        # 1. 采样
        segment = self.sum_tree.total_priority / batch_size
        for i in range(batch_size):
            s = np.random.uniform(segment * i, segment * (i + 1))
            idx, p = self.sum_tree.get(s)
            indices[i] = idx
            priorities[i] = p

        # 2. 计算重要性采样权重
        sampling_probs = priorities / self.sum_tree.total_priority
        # total_current_size 是当前 buffer 中实际的样本数
        weights = np.power(self.total_current_size * sampling_probs, -beta)
        # 归一化权重
        weights /= weights.max()

        # 3. 提取数据
        # 将一维索引转回二维 (time, env) 索引
        time_indices = indices // self.num_envs
        env_indices = indices % self.num_envs

        # 3. 根据二维索引提取数据
        obs = self._observations[time_indices, env_indices]
        actions = self._actions[time_indices, env_indices]
        rewards = self._rewards[time_indices, env_indices]
        next_obs = self._next_observations[time_indices, env_indices]
        dones = self._dones[time_indices, env_indices]
        truncateds = self._truncateds[time_indices, env_indices]

        return PrioritizedReplayBatch(
            observations=obs,
            actions=actions,
            rewards=rewards,
            next_observations=next_obs,
            dones=dones,
            truncateds=truncateds,
            indices=indices,
            weights=weights.astype(np.float32),
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        """
        在训练步骤之后，根据新的 TD-Error 更新样本的优先级。
        """
        priorities = (np.abs(td_errors) + self.epsilon) ** self.alpha

        for idx, p in zip(indices, priorities):
            self.sum_tree.update(idx, p)

        # 更新记录的最大优先级
        self._max_priority = max(self._max_priority, priorities.max())
