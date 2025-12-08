from typing import Generator, Mapping, Any
from dataclasses import dataclass

import numpy as np
from numpy.typing import DTypeLike

from .base_buffer import BaseBuffer, ResetStrategy
from .stats_tracker import StatsTracker


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Computes fraction of variance that ypred explains about y.
    Returns 1 - Var[y-ypred] / Var[y]

    interpretation:
        ev=0  =>  might as well have predicted zero
        ev=1  =>  perfect prediction
        ev<0  =>  worse than just predicting zero

    :param y_pred: the prediction
    :param y_true: the expected value
    :return: explained variance of ypred and y
    """
    assert y_true.ndim == 1 and y_pred.ndim == 1
    var_y = np.var(y_true)
    return float("nan") if var_y == 0 else float(1 - np.var(y_true - y_pred) / var_y)


@dataclass
class RolloutBatch:
    """
    Data batch for training a policy.

    Attributes:
        obss (np.ndarray): Observations, shape (batch_size, *obs_shape).
        actions (np.ndarray): Actions taken, shape (batch_size, *action_shape).
        returns (np.ndarray): Returns (advantages + values), shape (batch_size,).
        advantages (np.ndarray): Advantages, shape (batch_size,).
        values (np.ndarray): Value function estimates, shape (batch_size,).
        log_probs (np.ndarray): Log probabilities of actions, shape (batch_size,).
    """

    observations: np.ndarray
    actions: np.ndarray
    returns: np.ndarray
    advantages: np.ndarray
    values: np.ndarray
    log_probs: np.ndarray


class RolloutBuffer(BaseBuffer):
    """
    Generalized Advantage Estimation (GAE) rollout buffer for RL with parallel environments.

    Attributes:
        obs_shape (tuple): Shape of the observation space.
        action_shape (tuple): Shape of the action space.

        gamma (float): Discount factor for future rewards.
        gae_lambda (float): Lambda parameter for Generalized Advantage Estimation (GAE).

        _observations (np.ndarray): Tensor to store observations.
        _actions (np.ndarray): Tensor to store actions.
        _rewards (np.ndarray): Tensor to store rewards.
        _dones (np.ndarray): Tensor to store done flags for each transition.
        _values (np.ndarray): Tensor to store value estimates.
        _log_probs (np.ndarray): Tensor to store log probabilities of actions.
        _advantages (np.ndarray): Tensor to store computed advantages.
        _returns (np.ndarray): Tensor to store computed returns.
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
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = "cpu",
        reset_strategy: ResetStrategy = ResetStrategy.ERROR,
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

        self.gamma = gamma
        self.gae_lambda = gae_lambda

        # --- Buffer States ---
        self._observations = np.zeros(
            (buffer_size, num_envs, *obs_shape), dtype=obs_dtype
        )
        self._actions = np.zeros(
            (buffer_size, num_envs, *action_shape), dtype=action_dtype
        )
        self._rewards = np.zeros((buffer_size, num_envs), dtype=np.float32)
        self._dones = np.zeros((buffer_size, num_envs), dtype=bool)
        self._values = np.zeros((buffer_size, num_envs), dtype=np.float32)
        self._log_probs = np.zeros((buffer_size, num_envs), dtype=np.float32)

        self._advantages = np.zeros((buffer_size, num_envs), dtype=np.float32)
        self._returns = np.zeros((buffer_size, num_envs), dtype=np.float32)

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        value: np.ndarray,
        log_prob: np.ndarray,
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
            value: Value function estimate at time t (np.ndarray).
            log_prob: Log probability of the action at time t (np.ndarray).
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
            self._values[pos] = value
            self._log_probs[pos] = log_prob

            self._stats_tracker.update(done, reward, infos, done_reasons)

    def get(
        self, batch_size: int, shuffle: bool = True
    ) -> Generator[RolloutBatch, None, None]:
        """
        Yield mini-batches of rollout data for training.

        Args:
            batch_size: Size of each mini-batch.
            shuffle: Whether to shuffle data before yielding.

        Returns:
            Generator of RolloutBatch mini-batches.
        """
        total_steps = self._buffer_size * self.num_envs
        indices = np.arange(total_steps)
        if shuffle:
            indices = np.random.permutation(total_steps)

        # Flatten the tensors for easy batching
        obss = self._observations.reshape(total_steps, *self._observations.shape[2:])
        actions = self._actions.reshape(total_steps, *self._actions.shape[2:])
        values = self._values.reshape(total_steps)
        returns = self._returns.reshape(total_steps)
        advantages = self._advantages.reshape(total_steps)
        log_probs = self._log_probs.reshape(total_steps)

        for start in range(0, total_steps, batch_size):
            end = start + batch_size
            batch_inds = indices[start:end]
            yield RolloutBatch(
                observations=obss[batch_inds],  # shape: (batch_size, *obs_shape)
                actions=actions[batch_inds],  # shape: (batch_size, *action_shape)
                returns=returns[batch_inds],  # shape: (batch_size)
                advantages=advantages[batch_inds],  # shape: (batch_size,)
                values=values[batch_inds],  # shape: (batch_size,)
                log_probs=log_probs[batch_inds],  # shape: (batch_size,)
            )

    def compute_returns_and_advantages(
        self, last_values: np.ndarray, last_dones: np.ndarray
    ) -> None:
        """
        Compute GAE advantages and returns in a vectorized manner.

        This method calculates the advantages using Generalized Advantage Estimation (GAE)
        for each transition in the buffer. It operates backwards in time, starting
        from the last transition.

        Args:
            last_values (np.ndarray): Value estimates for the final state of each env,
                                        used for bootstrapping. Shape (num_envs,).
            last_dones (np.ndarray): Done flags for the final state of each env.
                                    Shape (num_envs,).
        """
        last_values = last_values.flatten()
        last_dones = last_dones.flatten()

        # The GAE calculation requires the value of the state *after* the last action.
        # If the episode terminated at the last step, the bootstrapped value should be 0.
        last_gae_lambda = np.zeros(self.num_envs, dtype=np.float32)

        # Iterate backwards through the buffer's timesteps
        for step in reversed(range(self._buffer_size)):
            # Determine the value and done flag for the *next* state (t+1)
            if step == self._buffer_size - 1:
                next_non_terminal = 1.0 - last_dones.astype(np.float32)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self._dones[step + 1].astype(np.float32)
                next_values = self._values[step + 1]

            # Calculate the TD error (delta) for the current step t
            # delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_{t+1}) - V(s_t)
            delta = (
                self._rewards[step]
                + self.gamma * next_values * next_non_terminal
                - self._values[step]
            )

            # Update the GAE estimate using the recursive formula
            # A_t = delta_t + gamma * lambda * A_{t+1} * (1 - done_{t+1})
            last_gae_lambda = (
                delta
                + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lambda
            )
            self._advantages[step] = last_gae_lambda

        # Once advantages are computed, returns are simply advantages + values
        self._returns = self._advantages + self._values

    def normalize_advantages(self) -> None:
        """
        Normalize advantages to have zero mean and unit variance.
        This is useful for stabilizing training.
        """
        advantages_slice = self._advantages[: self._pos]
        mean_adv = np.mean(advantages_slice)
        std_adv = np.std(advantages_slice) + 1e-6
        self._advantages[: self._pos] = (advantages_slice - mean_adv) / std_adv

    def normalize_returns(self) -> None:
        """
        Normalize returns to have zero mean and unit variance.
        """
        returns_slice = self._returns[: self._pos]
        mean_return = np.mean(returns_slice)
        std_return = np.std(returns_slice) + 1e-6
        self._returns[: self._pos] = (returns_slice - mean_return) / std_return

    @property
    def explained_variance(self) -> float:
        """
        Compute explained variance for the returns.
        """
        returns_flat = self._returns[: self._pos].flatten()
        values_flat = self._values[: self._pos].flatten()
        return explained_variance(returns_flat, values_flat)

    @property
    def advantages_mean(self) -> float:
        """
        Get the mean of the advantages.

        Returns:
            float: Mean of the advantages.
        """
        return float(np.mean(self._advantages[: self._pos]))

    @property
    def advantages_std(self) -> float:
        """
        Get the standard deviation of the advantages.

        Returns:
            float: Standard deviation of the advantages.
        """
        advantages_slice = self._advantages[: self._pos]
        if advantages_slice.size <= 1:
            return 0.0
        return float(np.std(advantages_slice))

    @property
    def returns_mean(self) -> float:
        """
        Get the mean of the returns.

        Returns:
            float: Mean of the returns.
        """
        return float(np.mean(self._returns[: self._pos]))

    @property
    def returns_std(self) -> float:
        """
        Get the standard deviation of the returns.

        Returns:
            float: Standard deviation of the returns.
        """
        returns_slice = self._returns[: self._pos]
        if returns_slice.size <= 1:
            return 0.0
        return float(np.std(returns_slice))
