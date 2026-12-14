"""Unit tests for TankTroubleEnv, 58-dim ego-centric observations, and baseline bots."""

from __future__ import annotations

import numpy as np
import pytest

from rl_training.baselines import RandomBot, RuleBasedBot, TargetBot
from rl_training.engine import OBS_DIM, TankTroubleEnv


def test_env_spaces_and_observation_bounds() -> None:
    env = TankTroubleEnv(opponent=RandomBot(seed=10), seed=42)
    assert env.observation_space.shape == (OBS_DIM,)
    assert env.observation_space.dtype == np.float32
    assert list(env.action_space.nvec) == [3, 3, 2]

    obs, info = env.reset(seed=123)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
    assert info["outcome"] == "ongoing"

    rng = RandomBot(seed=99)
    for _ in range(120):
        assert env.world is not None
        act = rng.act(env.world, env.agent_id)
        obs, reward, terminated, truncated, info = env.step(act)
        assert obs.shape == (OBS_DIM,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
        assert np.isfinite(reward)
        if terminated or truncated:
            break


def test_ablation_no_bounce_raycast_zeros_slice() -> None:
    env_full = TankTroubleEnv(opponent=TargetBot(), use_bounce_raycast=True, seed=7)
    env_no_bounce = TankTroubleEnv(opponent=TargetBot(), use_bounce_raycast=False, seed=7)

    obs_full, _ = env_full.reset(seed=7)
    obs_no, _ = env_no_bounce.reset(seed=7)

    assert obs_no.shape == (OBS_DIM,)
    assert np.all(obs_no[12:24] == 0.0)
    assert np.all(obs_no[58:62] == 0.0)
    assert np.all(obs_no[71:74] == 0.0)
    assert obs_no[99] == 0.0
    assert obs_no[101] == 0.0
    assert obs_no[103] == 0.0
    # Non-bounce groups should match identically on the same seed
    assert np.allclose(obs_full[:12], obs_no[:12])
    assert np.allclose(obs_full[24:58], obs_no[24:58])
    assert np.allclose(obs_full[62:71], obs_no[62:71])
    assert np.allclose(obs_full[74:99], obs_no[74:99])
    assert obs_full[100] == pytest.approx(obs_no[100])
    assert obs_full[102] == pytest.approx(obs_no[102])


def test_env_seed_determinism_and_curriculum_hooks() -> None:
    env1 = TankTroubleEnv(opponent=RandomBot(), seed=0)
    env2 = TankTroubleEnv(opponent=RandomBot(), seed=0)

    obs1, _ = env1.reset(seed=555)
    obs2, _ = env2.reset(seed=555)
    assert np.allclose(obs1, obs2)

    actions = [[2, 0, 1], [2, 2, 0], [1, 1, 1], [0, 1, 0], [2, 1, 1]]
    for act in actions:
        o1, r1, t1, tr1, i1 = env1.step(act)
        o2, r2, t2, tr2, i2 = env2.step(act)
        assert np.allclose(o1, o2)
        assert r1 == pytest.approx(r2)
        assert (t1, tr1, i1["outcome"]) == (t2, tr2, i2["outcome"])

    # Curriculum parameter overrides & callable opponent (Self-Play hook)
    env1.set_curriculum(wall_removal_ratio=0.75, shaping_weight=0.25, self_kill_penalty=-5.0)
    assert env1.wall_removal_ratio == pytest.approx(0.75)
    assert env1.shaping_weight == pytest.approx(0.25)
    assert env1.reward_self_kill == pytest.approx(-5.0)

    called_obs_shapes: list[tuple[int, ...]] = []

    def callable_opp(opp_obs: np.ndarray) -> list[int]:
        called_obs_shapes.append(opp_obs.shape)
        return [1, 1, 0]

    env1.set_opponent(callable_opp)
    env1.reset(seed=88)
    env1.step([1, 1, 0])
    assert called_obs_shapes == [(OBS_DIM,)]


def test_rule_bot_beats_random_bot_sanity() -> None:
    rule_bot = RuleBasedBot(seed=0)
    random_bot = RandomBot(seed=0)
    env = TankTroubleEnv(opponent=random_bot, seed=0)

    wins = 0
    num_games = 20
    for seed in range(num_games):
        rule_bot.reset(seed=seed)
        _, _ = env.reset(seed=seed)
        done = False
        while not done:
            assert env.world is not None
            act = rule_bot.act(env.world, env.agent_id)
            obs, reward, terminated, truncated, info = env.step(act)
            assert np.all(np.isfinite(obs))
            assert np.isfinite(reward)
            done = terminated or truncated
        if info["outcome"] == "win":
            wins += 1

    assert wins >= 12
