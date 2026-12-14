"""Unit tests for Stage 3 PPO model, JSON export parity, and parity fixture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_training.engine import OBS_DIM, TankTroubleEnv
from rl_training.export_weights import export_single_checkpoint
from rl_training.model import ActorCritic
from rl_training.numpy_actor import NumpyMLPActor
from rl_training.pretrain_bc import collect_expert_dataset
from rl_training.train_ppo import compute_curriculum_params, save_checkpoint


def test_actor_critic_shapes_and_export_parity(tmp_path: Path) -> None:
    model = ActorCritic(obs_dim=OBS_DIM, action_dims=(3, 3, 2), hidden_dims=(256, 256))
    obs = torch.randn(4, OBS_DIM)
    action, log_prob, entropy, value = model.get_action_and_value(obs)

    assert action.shape == (4, 3)
    assert log_prob.shape == (4,)
    assert entropy.shape == (4,)
    assert value.shape == (4,)
    assert torch.all(action[:, 0] < 3)
    assert torch.all(action[:, 1] < 3)
    assert torch.all(action[:, 2] < 2)

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    ckpt_path = tmp_path / "test_ckpt.pt"
    json_path = tmp_path / "test_actor.json"
    save_checkpoint(ckpt_path, model, optimizer, 1024, 1, 2, True, [])

    size_kb, max_diff = export_single_checkpoint(ckpt_path, json_path, name="test_bot")
    assert size_kb > 0.0
    assert max_diff < 1e-4

    actor = NumpyMLPActor.from_json(json_path)
    sample_obs = np.zeros(OBS_DIM, dtype=np.float32)
    logits = actor.forward_logits(sample_obs)
    assert logits.shape == (8,)
    probs = actor.action_probs(logits)
    assert [len(p) for p in probs] == [3, 3, 2]
    for p in probs:
        assert np.isclose(np.sum(p), 1.0, atol=1e-5)


def test_curriculum_schedule_transitions() -> None:
    s1, w1, sh1, sk1, _ = compute_curriculum_params(0.05)
    s2, w2, sh2, sk2, _ = compute_curriculum_params(0.35)
    s3, w3, sh3, sk3, _ = compute_curriculum_params(0.85)
    assert s1 == 1 and w1 > w2 and sk1 > sk2 and sh1 >= sh2
    assert s2 == 2 and w2 == 0.25 and sk2 == -12.0
    assert s3 == 3 and w3 == 0.25 and sk3 == -12.0 and sh3 < sh2


def test_exported_models_and_parity_fixture_valid_if_present() -> None:
    models_dir = Path("web_app/public/models")
    for fname in ("bot_easy.json", "bot_medium.json", "bot_hard.json"):
        path = models_dir / fname
        if path.exists():
            actor = NumpyMLPActor.from_json(path)
            assert actor.obs_dim in (58, 66, 69, 76, OBS_DIM)
            assert actor.action_dims == (3, 3, 2)
            assert actor.activation == "tanh"

    fixture_path = Path("shared/parity_fixture.json")
    if fixture_path.exists():
        with fixture_path.open("r", encoding="utf-8") as fh:
            fixture = json.load(fh)
        assert fixture["num_steps"] == 100
        assert len(fixture["steps"]) == 100
        assert len(fixture["steps"][0]["obs_tank0"]) == OBS_DIM
        assert len(fixture["steps"][0]["logits_tank0"]) == 8


def test_smoothness_penalty_triggers_on_abrupt_flip() -> None:
    env_smooth = TankTroubleEnv(shaping_weight=0.0, smoothness_penalty=0.01, seed=10)
    env_base = TankTroubleEnv(shaping_weight=0.0, smoothness_penalty=0.0, seed=10)

    env_smooth.reset(seed=10)
    env_base.reset(seed=10)

    # Steady forward movement -> zero smoothness penalty difference
    _, r_s1, _, _, _ = env_smooth.step([2, 1, 0])
    _, r_b1, _, _, _ = env_base.step([2, 1, 0])
    assert r_s1 == r_b1

    _, r_s2, _, _, _ = env_smooth.step([2, 1, 0])
    _, r_b2, _, _, _ = env_base.step([2, 1, 0])
    assert r_s2 == r_b2

    # Abrupt move + turn flip (2 -> 0) incurs penalty relative to baseline
    env_smooth.step([2, 2, 0])
    env_base.step([2, 2, 0])
    _, r_s_flip, _, _, _ = env_smooth.step([0, 0, 0])
    _, r_b_flip, _, _, _ = env_base.step([0, 0, 0])
    assert r_s_flip < r_b_flip


def test_bc_expert_collection_shape_and_bounds() -> None:
    obs_arr, act_arr = collect_expert_dataset(num_samples=64, seed=12345)
    assert obs_arr.shape == (64, OBS_DIM)
    assert obs_arr.dtype == np.float32
    assert act_arr.shape == (64, 3)
    assert np.all(np.isfinite(obs_arr))
    assert np.all((act_arr[:, 0] >= 0) & (act_arr[:, 0] < 3))
    assert np.all((act_arr[:, 1] >= 0) & (act_arr[:, 1] < 3))
    assert np.all((act_arr[:, 2] >= 0) & (act_arr[:, 2] < 2))


def test_unsafe_shot_penalty_when_aiming_into_close_wall() -> None:
    from rl_training.engine.maze import build_maze_from_walls
    from rl_training.engine.physics import PhysicsWorld, Tank

    h_walls = np.array([[True], [True]], dtype=bool)
    v_walls = np.array([[True, True]], dtype=bool)
    box = build_maze_from_walls(1, 1, 100.0, h_walls, v_walls, seed=0)

    env_pen = TankTroubleEnv(shaping_weight=0.0, smoothness_penalty=0.0, unsafe_shot_penalty=0.30, seed=0)
    env_no = TankTroubleEnv(shaping_weight=0.0, smoothness_penalty=0.0, unsafe_shot_penalty=0.0, seed=0)
    env_pen.reset(seed=0)
    env_no.reset(seed=0)

    for env in (env_pen, env_no):
        env.world = PhysicsWorld(box, env.config)
        env.world.set_tanks(
            [
                Tank(tank_id=0, x=45.0, y=50.0, angle=0.0),
                Tank(tank_id=1, x=20.0, y=20.0, angle=0.0),
            ]
        )

    _, r_pen, _, _, _ = env_pen.step([1, 1, 1])
    _, r_no, _, _, _ = env_no.step([1, 1, 1])
    assert r_pen < r_no
    assert abs((r_no - r_pen) - 0.30) < 1e-6


def test_laika_bot_sanity_and_predictive_dodge() -> None:
    from rl_training.baselines import LaikaBot, RandomBot

    laika = LaikaBot(seed=0)
    rand = RandomBot(seed=0)
    env = TankTroubleEnv(opponent=rand, seed=0)
    wins = 0
    for s in range(10):
        laika.reset(seed=s)
        obs, _ = env.reset(seed=s)
        assert obs.shape == (OBS_DIM,)
        done = False
        while not done:
            assert env.world is not None
            obs, reward, term, trunc, info = env.step(laika.act(env.world, 0))
            assert np.all(np.isfinite(obs))
            assert np.isfinite(reward)
            done = term or trunc
        if info["outcome"] == "win":
            wins += 1
    assert wins >= 7


def test_obs76_features_and_3layer_export_parity(tmp_path: Path) -> None:
    from rl_training.baselines import TargetBot

    env = TankTroubleEnv(opponent=TargetBot(move_speed_mode="slow_wander", seed=5), seed=5)
    obs0, _ = env.reset(seed=5)
    assert obs0.shape == (OBS_DIM,)
    # Initial self previous action defaults to [1, 1] -> [0.0, 0.0]
    assert obs0[74] == 0.0 and obs0[75] == 0.0

    obs1, _, _, _, _ = env.step([2, 2, 0])
    assert obs1.shape == (OBS_DIM,)
    assert np.isclose(obs1[74], 1.0)
    assert np.isclose(obs1[75], 1.0)
    assert np.all(np.isfinite(obs1))
    assert np.all(obs1 >= -1.0) and np.all(obs1 <= 1.0)

    model3 = ActorCritic(obs_dim=OBS_DIM, action_dims=(3, 3, 2), hidden_dims=(256, 256, 128))
    opt3 = torch.optim.Adam(model3.parameters(), lr=3e-4)
    ckpt3 = tmp_path / "ckpt3.pt"
    json3 = tmp_path / "actor3.json"
    save_checkpoint(ckpt3, model3, opt3, 100, 1, 2, True, [])
    _, max_diff = export_single_checkpoint(ckpt3, json3, name="test_3layer")
    assert max_diff < 1e-4
    reloaded3 = NumpyMLPActor.from_json(json3)
    assert reloaded3.hidden_dims == [256, 256, 128]
    assert reloaded3.obs_dim == OBS_DIM


def test_dodge_drill_and_danger_exempt_smoothness() -> None:
    from rl_training.baselines import TargetBot

    env_pen = TankTroubleEnv(
        opponent=TargetBot(),
        shaping_weight=0.0,
        smoothness_penalty=0.02,
        dodge_bonus=0.12,
        dodge_danger_penalty=0.015,
        dodge_drill=True,
        seed=12,
    )
    env_no = TankTroubleEnv(
        opponent=TargetBot(),
        shaping_weight=0.0,
        smoothness_penalty=0.0,
        dodge_bonus=0.12,
        dodge_danger_penalty=0.015,
        dodge_drill=True,
        seed=12,
    )
    env_pen.reset(seed=12)
    env_no.reset(seed=12)

    # First step forward+right, then simulate imminent bullet danger before flipping move+turn
    env_pen.step([2, 2, 0])
    env_no.step([2, 2, 0])
    env_pen._prev_dodge_urgency = 0.60
    env_no._prev_dodge_urgency = 0.60

    _, r_pen, _, _, _ = env_pen.step([0, 0, 0])
    _, r_no, _, _, _ = env_no.step([0, 0, 0])
    assert np.isclose(r_pen, r_no)

    # Verify dodge_drill accelerates enemy fire cooldown & set_curriculum updates hooks
    env_drill = TankTroubleEnv(
        opponent=lambda _: [1, 1, 1],
        dodge_drill=False,
        seed=9,
    )
    env_drill.set_curriculum(dodge_bonus=0.12, dodge_danger_penalty=0.015, dodge_drill=True)
    assert env_drill.dodge_bonus == 0.12
    assert env_drill.dodge_danger_penalty == 0.015
    assert env_drill.dodge_drill is True

    env_drill.reset(seed=9)
    assert env_drill.world is not None
    env_drill.step([1, 1, 0])
    enemy = env_drill.world.tanks[env_drill.enemy_id]
    assert enemy.fire_cooldown_timer <= env_drill.world.fire_cooldown * 0.45 + 1e-9


def test_obs104_bounce_threat_and_large_3layer_parity(tmp_path: Path) -> None:
    from rl_training.engine.maze import build_maze_from_walls
    from rl_training.engine.physics import Bullet, PhysicsWorld, Tank
    from rl_training.engine.tank_env import extract_observation
    from rl_training.vec_env_worker import TrainingTankEnv

    assert OBS_DIM == 104

    h_walls = np.array([[True], [True]], dtype=bool)
    v_walls = np.array([[True, True]], dtype=bool)
    box = build_maze_from_walls(1, 1, 100.0, h_walls, v_walls, seed=0)
    world = PhysicsWorld(box)
    world.set_tanks(
        [
            Tank(tank_id=0, x=40.0, y=50.0, angle=0.0),
            Tank(tank_id=1, x=80.0, y=20.0, angle=0.0),
        ]
    )
    # Bullet starts past tank 0 moving right toward x=100 wall; it will bounce back left into tank 0
    b = Bullet(owner_id=1, x=85.0, y=50.0, vx=world.bullet_speed, vy=0.0, age=0.0, bounces=0)
    world.bullets.append(b)
    threat, t_norm = world.compute_bullet_bounce_threat_from_tank(b, 0, lookahead_time=2.0)
    assert threat > 0.5
    assert 0.0 < t_norm < 1.0

    obs = extract_observation(world, 0, use_bounce_raycast=True)
    assert obs.shape == (104,)
    assert np.all(np.isfinite(obs))
    assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
    assert obs[88] > 0.5

    model_big = ActorCritic(obs_dim=OBS_DIM, action_dims=(3, 3, 2), hidden_dims=(384, 384, 192))
    opt_big = torch.optim.Adam(model_big.parameters(), lr=1.5e-4)
    ckpt_big = tmp_path / "ckpt_384.pt"
    json_big = tmp_path / "actor_384.json"
    save_checkpoint(ckpt_big, model_big, opt_big, 100, 1, 3, True, [])
    _, max_diff = export_single_checkpoint(ckpt_big, json_big, name="test_384")
    assert max_diff < 1e-4
    reloaded = NumpyMLPActor.from_json(json_big)
    assert reloaded.hidden_dims == [384, 384, 192]
    assert reloaded.obs_dim == 104

    mixed_env = TrainingTankEnv(seed=7)
    mixed_env.configure_stage(
        stage=3,
        wall_removal_ratio=0.25,
        shaping_weight=0.12,
        self_kill_penalty=-15.0,
        opponent_mode="mixed",
    )
    o_mix, _ = mixed_env.reset(seed=7)
    assert o_mix.shape == (104,)
    o_next, _, _, _, _ = mixed_env.step([2, 1, 0])
    assert o_next.shape == (104,)


def test_exploit_bots_and_fire_safety_mask_parity(tmp_path: Path) -> None:
    from torch.distributions import Categorical, kl_divergence

    from rl_training.vec_env_worker import TrainingTankEnv

    model_masked = ActorCritic(
        obs_dim=OBS_DIM,
        action_dims=(3, 3, 2),
        hidden_dims=(384, 384, 192),
        fire_safety_mask=True,
    )
    model_ref = ActorCritic(
        obs_dim=OBS_DIM,
        action_dims=(3, 3, 2),
        hidden_dims=(384, 384, 192),
        fire_safety_mask=False,
    )
    model_ref.load_state_dict(model_masked.state_dict())

    obs_batch = torch.zeros((4, OBS_DIM), dtype=torch.float32)
    obs_batch[0, 101] = 0.0  # unsafe
    obs_batch[1, 101] = 0.4  # unsafe (< 0.5)
    obs_batch[2, 101] = 1.0  # safe
    obs_batch[3, 101] = 1.0  # safe

    logits = model_masked.forward_actor(obs_batch)
    assert logits[0, 7].item() == pytest.approx(-10000.0)
    assert logits[1, 7].item() == pytest.approx(-10000.0)
    assert logits[2, 7].item() > -100.0
    assert logits[3, 7].item() > -100.0

    action, log_prob, entropy, value = model_masked.get_action_and_value(obs_batch, deterministic=True)
    assert int(action[0, 2].item()) == 0
    assert int(action[1, 2].item()) == 0
    assert torch.all(torch.isfinite(log_prob))
    assert torch.all(torch.isfinite(entropy))
    assert torch.all(torch.isfinite(value))

    with torch.no_grad():
        ref_logits = model_ref.forward_actor(obs_batch)
    kl = sum(
        kl_divergence(Categorical(logits=ch), Categorical(logits=rh))
        for ch, rh in zip(
            torch.split(logits, model_masked.action_dims, dim=-1),
            torch.split(ref_logits, model_ref.action_dims, dim=-1),
        )
    )
    assert torch.all(torch.isfinite(kl))

    opt = torch.optim.Adam(model_masked.parameters(), lr=1e-4)
    ckpt_path = tmp_path / "masked.pt"
    json_path = tmp_path / "masked.json"
    save_checkpoint(ckpt_path, model_masked, opt, 100, 1, 2, True, [])
    _, max_diff = export_single_checkpoint(ckpt_path, json_path, name="masked_bot")
    assert max_diff < 1e-4

    reloaded = NumpyMLPActor.from_json(json_path)
    assert reloaded.fire_safety_mask is True
    np_logits_unsafe = reloaded.forward_logits(obs_batch[0].numpy())
    assert np_logits_unsafe[7] == pytest.approx(-10000.0)
    assert reloaded.act_from_obs(obs_batch[0].numpy(), deterministic=True)[2] == 0

    env_exp = TrainingTankEnv(seed=21)
    env_exp.configure_stage(
        stage=2,
        wall_removal_ratio=0.25,
        shaping_weight=0.08,
        self_kill_penalty=-18.0,
        opponent_mode="exploit_bots",
    )
    for ep_seed in (1, 2, 3):
        o, _ = env_exp.reset(seed=ep_seed)
        assert o.shape == (OBS_DIM,)
        assert env_exp.opponent.__class__.__name__ in ("LaikaBot", "RuleBasedBot")
        o_next, r, _, _, _ = env_exp.step([2, 1, 0])
        assert o_next.shape == (OBS_DIM,)
        assert np.isfinite(r)
