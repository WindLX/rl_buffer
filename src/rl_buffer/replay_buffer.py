from dataclasses import dataclass
from typing import Mapping, Any

import numpy as np
from numpy.typing import DTypeLike

from .base_buffer import BaseBuffer, ResetStrategy
from .stats_tracker import StatsTracker


@dataclass
class ReplayBatch:
    """
    Data batch for training a policy.

    Attributes:
        obss (np.ndarray): Observations, shape (batch_size, *obs_shape).
        actions (np.ndarray): Actions taken, shape (batch_size, *action_shape).
        rewards (np.ndarray): Rewards received, shape (batch_size,).
        dones (np.ndarray): Done flags, shape (batch_size,).
        truncateds (np.ndarray): Truncated flags, shape (batch_size,).
        next_obss (np.ndarray): Next observations, shape (batch_size, *obs_shape).
    """

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    truncateds: np.ndarray
    next_observations: np.ndarray


class ReplayBuffer(BaseBuffer):
    """
    Replay buffer for RL with parallel environments.

    Attributes:
        _buffer_size (int): Maximum number of transitions to store in the buffer.
        _pos (int): Current position in the buffer for adding new transitions.
        _full (bool): Whether the buffer is full.
        _stats_tracker (StatsTracker): Tracker for episode statistics and metrics.

        num_envs (int): Number of parallel environments.
        device (str): Device on which to store tensors (CPU or GPU).

        obs_shape (tuple): Shape of the observation space.
        action_shape (tuple): Shape of the action space.

        gamma (float): Discount factor for future rewards.
        gae_lambda (float): Lambda parameter for Generalized Advantage Estimation (GAE).

        _observations (np.ndarray): Tensor to store observations.
        _actions (np.ndarray): Tensor to store actions.
        _rewards (np.ndarray): Tensor to store rewards.
        _dones (np.ndarray): Tensor to store done flags for each transition.
        _truncateds (np.ndarray): Tensor to store truncated flags for each transition.
        _next_observations (np.ndarray): Tensor to store next observations.
    """

    def __init__(
        self,
        buffer_size: int,
        num_envs: int,
        obs_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        stats_tracker: StatsTracker,
        obs_dtype: DTypeLike = np.float32,
        action_dtype: DTypeLike = np.float32,
        device: str = "cpu",
        reset_strategy: ResetStrategy = ResetStrategy.RECURRENT,
    ) -> None:
        # -- Base-Inheritance ---
        super().__init__(
            buffer_size=buffer_size,
            num_envs=num_envs,
            stats_tracker=stats_tracker,
            device=device,
            reset_strategy=reset_strategy,
        )

        # --- Buffer Parameters ---
        self.obs_shape = obs_shape
        self.action_shape = action_shape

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
            (buffer_size, num_envs, *obs_shape),
            dtype=np.float32,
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
        Add a transition to the buffer.
        Also updates episode-wise statistics.

        Args:
            obs: Observation at time t (np.ndarray).
            action: Action taken at time t (np.ndarray).
            reward: Reward received at time t (np.ndarray).
            done: Done flag at time t (np.ndarray).
            truncated: Truncated flag at time t (np.ndarray).
            next_obs: Next observation at time t (np.ndarray).
            done_reason: Optional list of done reasons.
            infos: Additional metrics to track per episode.

        Raises:
            RuntimeError: If the buffer is full and cannot accept more transitions.
        """
        with self.add_context() as pos:
            self._observations[pos] = obs
            self._actions[pos] = action
            self._rewards[pos] = reward
            self._dones[pos] = done
            self._truncateds[pos] = truncated
            self._next_observations[pos] = next_obs

            self._stats_tracker.update(done, reward, infos, done_reasons)

    def get(self, batch_size: int) -> ReplayBatch:
        """
        Sample a batch of transitions from the buffer.

        Args:
            batch_size: Size of each mini-batch.

        Returns:
            ReplayBatch: A batch of rollout data.
        """
        # buffer_size 是指时间步长
        upper_bound = self.current_size

        available_samples = self.total_current_size

        if available_samples == 0:
            raise ValueError("Cannot sample from empty buffer")

        if batch_size > available_samples:
            raise ValueError(
                f"Batch size {batch_size} is larger than available samples {available_samples}"
            )

        # 1. 采样时间步索引 (from [0, upper_bound-1])
        batch_inds = np.random.randint(0, upper_bound, size=(batch_size,))

        # 2. 采样环境索引 (from [0, num_envs-1])
        env_indices = np.random.randint(0, self.num_envs, size=(batch_size,))

        # 3. 根据二维索引提取数据
        obs = self._observations[batch_inds, env_indices]
        actions = self._actions[batch_inds, env_indices]
        rewards = self._rewards[batch_inds, env_indices]
        next_obs = self._next_observations[batch_inds, env_indices]
        dones = self._dones[batch_inds, env_indices]
        truncateds = self._truncateds[batch_inds, env_indices]

        return ReplayBatch(
            observations=obs,
            actions=actions,
            rewards=rewards,
            next_observations=next_obs,
            dones=dones,
            truncateds=truncateds,
        )
