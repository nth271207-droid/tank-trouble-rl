"""Windows-spawn-safe Gymnasium vector environment worker (zero torch dependency)."""

from __future__ import annotations

from typing import Any, Sequence

import gymnasium as gym
import numpy as np

from rl_training.baselines import LaikaBot, RuleBasedBot, TargetBot
from rl_training.engine.maze import Mulberry32
from rl_training.engine.tank_env import TankTroubleEnv
from rl_training.numpy_actor import NumpyMLPActor


class _ActorOpponent:
    """Callable opponent wrapper around NumpyMLPActor for Self-Play."""

    def __init__(self, actor: NumpyMLPActor, rng: Mulberry32, deterministic: bool = False) -> None:
        self.actor = actor
        self.rng = rng
        self.deterministic = deterministic

    def __call__(self, obs: np.ndarray) -> list[int]:
        return self.actor.act_from_obs(obs, deterministic=self.deterministic, rng=self.rng)


class TrainingTankEnv(TankTroubleEnv):
    """TankTroubleEnv with stage-aware opponent selection and pure-NumPy Self-Play pool."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        use_bounce_raycast: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__(
            config=config,
            opponent=TargetBot(move_speed_mode="stationary", seed=seed),
            use_bounce_raycast=use_bounce_raycast,
            seed=seed,
        )
        self._stage: int = 1
        self._stage1_submode: str = "stationary"
        self._opponent_mode: str = "curriculum"
        self._worker_rng = Mulberry32(seed + 99991)
        self._current_actor: NumpyMLPActor | None = None
        self._pool_actors: list[NumpyMLPActor] = []

    def configure_stage(
        self,
        stage: int,
        wall_removal_ratio: float,
        shaping_weight: float,
        self_kill_penalty: float,
        stage1_submode: str = "stationary",
        smoothness_penalty: float = 0.002,
        unsafe_shot_penalty: float = 0.30,
        opponent_mode: str = "curriculum",
        dodge_bonus: float = 0.03,
        dodge_danger_penalty: float = 0.0,
        dodge_drill: bool = False,
    ) -> None:
        """Update curriculum stage, maze density, shaping weight, and dodge-drill settings."""
        self._stage = int(stage)
        self._stage1_submode = str(stage1_submode)
        self._opponent_mode = str(opponent_mode)
        self.set_curriculum(
            wall_removal_ratio=wall_removal_ratio,
            shaping_weight=shaping_weight,
            self_kill_penalty=self_kill_penalty,
            smoothness_penalty=smoothness_penalty,
            unsafe_shot_penalty=unsafe_shot_penalty,
            dodge_bonus=dodge_bonus,
            dodge_danger_penalty=dodge_danger_penalty,
            dodge_drill=dodge_drill,
        )

    def update_self_play_weights(
        self,
        current_params: tuple[Sequence[np.ndarray], Sequence[np.ndarray]] | None,
        pool_params: Sequence[tuple[Sequence[np.ndarray], Sequence[np.ndarray]]] | None = None,
        fire_safety_mask: bool = False,
    ) -> None:
        """Refresh pure-NumPy actor snapshots used for Stage 3 Self-Play opponents."""
        if current_params is not None:
            self._current_actor = NumpyMLPActor.from_numpy_params(
                weights=current_params[0],
                biases=current_params[1],
                obs_dim=int(self.observation_space.shape[0]),
                action_dims=tuple(int(d) for d in self.action_space.nvec),
                use_bounce_raycast=self.use_bounce_raycast,
                fire_safety_mask=fire_safety_mask,
            )
        if pool_params is not None:
            self._pool_actors = [
                NumpyMLPActor.from_numpy_params(
                    weights=w,
                    biases=b,
                    obs_dim=int(self.observation_space.shape[0]),
                    action_dims=tuple(int(d) for d in self.action_space.nvec),
                    use_bounce_raycast=self.use_bounce_raycast,
                    fire_safety_mask=fire_safety_mask,
                )
                for w, b in pool_params
            ]

    def _select_stage_opponent(self) -> Any:
        if self._opponent_mode == "rule_only":
            return RuleBasedBot(seed=self._worker_rng.next_uint32())
        if self._opponent_mode == "laika_only":
            return LaikaBot(seed=self._worker_rng.next_uint32())
        if self._opponent_mode == "dodge_drill":
            if self._worker_rng.next_float() < 0.75:
                return LaikaBot(seed=self._worker_rng.next_uint32())
            return RuleBasedBot(seed=self._worker_rng.next_uint32())
        if self._opponent_mode == "exploit_bots":
            if self._worker_rng.next_float() < 0.50:
                return LaikaBot(seed=self._worker_rng.next_uint32())
            return RuleBasedBot(seed=self._worker_rng.next_uint32())
        if self._opponent_mode == "mixed":
            roll = self._worker_rng.next_float()
            if roll < 0.40:
                return LaikaBot(seed=self._worker_rng.next_uint32())
            if roll < 0.75:
                return RuleBasedBot(seed=self._worker_rng.next_uint32())
            if roll < 0.90:
                if self._current_actor is not None:
                    return _ActorOpponent(self._current_actor, self._worker_rng)
                return LaikaBot(seed=self._worker_rng.next_uint32())
            if self._pool_actors:
                idx = self._worker_rng.next_int(len(self._pool_actors))
                return _ActorOpponent(self._pool_actors[idx], self._worker_rng)
            return RuleBasedBot(seed=self._worker_rng.next_uint32())
        if self._opponent_mode == "curriculum":
            if self._stage == 1:
                return TargetBot(move_speed_mode=self._stage1_submode, seed=self._worker_rng.next_uint32())
            if self._stage == 2:
                return RuleBasedBot(seed=self._worker_rng.next_uint32())

        # Stage 3 / self_play: 45% current, 20% past pool, 15% RuleBasedBot, 20% LaikaBot
        roll = self._worker_rng.next_float()
        if roll < 0.45:
            if self._current_actor is not None:
                return _ActorOpponent(self._current_actor, self._worker_rng)
            return LaikaBot(seed=self._worker_rng.next_uint32())
        if roll < 0.65:
            if self._pool_actors:
                idx = self._worker_rng.next_int(len(self._pool_actors))
                return _ActorOpponent(self._pool_actors[idx], self._worker_rng)
            if self._current_actor is not None:
                return _ActorOpponent(self._current_actor, self._worker_rng)
            return LaikaBot(seed=self._worker_rng.next_uint32())
        if roll < 0.80:
            return RuleBasedBot(seed=self._worker_rng.next_uint32())
        return LaikaBot(seed=self._worker_rng.next_uint32())

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self.set_opponent(self._select_stage_opponent())
        return super().reset(seed=seed, options=options)


class _EnvThunk:
    """Top-level picklable factory for Windows spawn AsyncVectorEnv."""

    def __init__(
        self,
        seed: int,
        use_bounce_raycast: bool,
        config: dict[str, Any] | None,
    ) -> None:
        self.seed = int(seed)
        self.use_bounce_raycast = bool(use_bounce_raycast)
        self.config = config

    def __call__(self) -> TrainingTankEnv:
        return TrainingTankEnv(
            config=self.config,
            use_bounce_raycast=self.use_bounce_raycast,
            seed=self.seed,
        )


def make_vec_env(
    num_envs: int,
    seed: int,
    use_bounce_raycast: bool = True,
    config: dict[str, Any] | None = None,
) -> gym.vector.VectorEnv:
    """Create AsyncVectorEnv (num_envs > 1) or SyncVectorEnv (num_envs == 1)."""
    thunks = [
        _EnvThunk(seed=seed + i * 1009, use_bounce_raycast=use_bounce_raycast, config=config)
        for i in range(num_envs)
    ]
    if num_envs > 1:
        return gym.vector.AsyncVectorEnv(thunks, autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP)
    return gym.vector.SyncVectorEnv(thunks, autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP)
