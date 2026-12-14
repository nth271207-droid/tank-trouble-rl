"""Curriculum & Self-Play PPO training pipeline for Tank Trouble (Windows + CUDA optimized)."""

from __future__ import annotations

import argparse
from collections import deque
import copy
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
_existing_pp = os.environ.get("PYTHONPATH", "")
if _PROJECT_ROOT not in _existing_pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = f"{_PROJECT_ROOT}{os.pathsep}{_existing_pp}" if _existing_pp else _PROJECT_ROOT

import numpy as np
import torch
from torch.distributions import Categorical, kl_divergence
import torch.nn as nn
import torch.optim as optim

from rl_training.baselines import LaikaBot, RuleBasedBot
from rl_training.engine.config import load_config
from rl_training.engine.tank_env import OBS_DIM, TankTroubleEnv
from rl_training.model import ActorCritic
from rl_training.numpy_actor import NumpyMLPActor
from rl_training.vec_env_worker import make_vec_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Tank Trouble 1v1 PPO with Curriculum & Self-Play")
    parser.add_argument("--num-envs", type=int, default=8, help="Number of parallel vector environments")
    parser.add_argument("--rollout-steps", type=int, default=256, help="Rollout steps per env per update")
    parser.add_argument("--batch-size", type=int, default=256, help="Minibatch size for PPO updates")
    parser.add_argument("--update-epochs", type=int, default=4, help="Number of PPO epochs per rollout")
    parser.add_argument("--total-timesteps", type=int, default=1_500_000, help="Total environment timesteps")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--clip-coef", type=float, default=0.2, help="PPO clipping coefficient")
    parser.add_argument("--ent-coef", type=float, default=None, help="Initial entropy bonus coef (auto: 0.001 with --init-weights, else 0.012)")
    parser.add_argument("--ent-coef-end", type=float, default=None, help="Final entropy bonus coef (auto: 0.0002 with --init-weights, else 0.002)")
    parser.add_argument("--kl-coef", type=float, default=-1.0, help="KL anchor coef to --init-weights (-1 = auto: 0.02 with --init-weights, else 0.0)")
    parser.add_argument("--kl-coef-end", type=float, default=0.0, help="Final KL anchor coef after decay")
    parser.add_argument("--kl-decay-frac", type=float, default=0.35, help="Fraction of total training steps over which KL decays to --kl-coef-end")
    parser.add_argument("--self-kill-penalty", type=float, default=None, help="Optional override for stage self-kill penalty")
    parser.add_argument("--vf-coef", type=float, default=0.5, help="Value loss coefficient")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="Gradient clipping norm")
    parser.add_argument("--smoothness-penalty", type=float, default=0.002, help="Action jitter penalty weight")
    parser.add_argument("--unsafe-shot-penalty", type=float, default=0.30, help="Immediate penalty for firing when center ray predicts self-hit")
    parser.add_argument("--eval-interval", type=int, default=25, help="Run mini-eval vs RuleBasedBot every N updates (0=disable)")
    parser.add_argument("--eval-matches", type=int, default=30, help="Matches per mini-eval on unseen validation seeds")
    parser.add_argument("--hidden-size", type=int, default=256, help="MLP hidden layer width")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of MLP hidden layers (2 or 3)")
    parser.add_argument(
        "--hidden-dims",
        type=str,
        default=None,
        help="Comma-separated hidden layer sizes, e.g. 256,256,128 (overrides --hidden-size/--num-layers)",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Compute device")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--checkpoint-dir", type=str, default="rl_training/checkpoints", help="Checkpoint output dir")
    parser.add_argument("--save-interval", type=int, default=25, help="Save periodic checkpoint every N updates")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume from")
    parser.add_argument("--init-weights", type=str, default=None, help="Initialize model weights (e.g. BC pretrain) with fresh PPO optimizer")
    parser.add_argument("--start-stage", type=int, default=1, choices=[1, 2, 3], help="Starting curriculum stage (useful with --init-weights)")
    parser.add_argument(
        "--opponent-mode",
        type=str,
        default="curriculum",
        choices=["curriculum", "rule_only", "laika_only", "self_play", "dodge_drill", "mixed", "exploit_bots"],
        help="Opponent schedule mode",
    )
    parser.add_argument(
        "--fire-safety-mask",
        action="store_true",
        help="Mask fire=1 logit when obs[101] (<0.5) indicates unsafe self-hit cone",
    )
    parser.add_argument(
        "--dodge-drill",
        action="store_true",
        help="High-pressure dodge drill: faster enemy fire rate, stronger dodge bonus/danger penalty, sharpshooter opponents",
    )
    parser.add_argument(
        "--dodge-bonus",
        type=float,
        default=None,
        help="Reward when escaping imminent bullet danger (auto: 0.12 with --dodge-drill, else 0.03)",
    )
    parser.add_argument(
        "--dodge-danger-penalty",
        type=float,
        default=None,
        help="Per-step penalty while lingering in bullet danger >0.45 (auto: 0.015 with --dodge-drill, else 0.0)",
    )
    parser.add_argument("--critic-warmup-updates", type=int, default=-1, help="Critic-only warmup updates (-1 = auto: 5 with --init-weights, else 0)")
    parser.add_argument("--no-bounce-rays", action="store_true", help="Ablation: zero out bounce raycast features")
    parser.add_argument("--smoke-test", action="store_true", help="Quick 3-stage pipeline smoke test")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available.")
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_curriculum_params(progress: float) -> tuple[int, float, float, float, str]:
    """Return (stage, wall_removal_ratio, shaping_weight, self_kill_penalty, stage1_submode)."""
    p = max(0.0, min(1.0, progress))
    if p < 0.20:
        submode = "stationary" if p < 0.10 else "slow_wander"
        return 1, 0.65, 1.0, -4.0, submode
    if p < 0.55:
        local_p = (p - 0.20) / 0.35
        shaping = 0.6 - 0.5 * local_p
        return 2, 0.25, shaping, -12.0, "slow_wander"
    local_p = (p - 0.55) / 0.45
    shaping = max(0.0, 0.1 * (1.0 - local_p))
    return 3, 0.25, shaping, -12.0, "slow_wander"


def resolve_stage_config(
    opponent_mode: str,
    progress: float,
    raw_progress: float,
) -> tuple[int, float, float, float, str]:
    """Resolve stage parameters respecting --opponent-mode."""
    if opponent_mode in ("rule_only", "laika_only", "dodge_drill"):
        shaping = max(0.0, 0.15 * (1.0 - max(0.0, min(1.0, raw_progress))))
        return 2, 0.25, shaping, -12.0, "slow_wander"
    if opponent_mode == "exploit_bots":
        shaping = max(0.0, 0.08 * (1.0 - max(0.0, min(1.0, raw_progress))))
        return 2, 0.25, shaping, -18.0, "slow_wander"
    if opponent_mode == "mixed":
        shaping = max(0.0, 0.12 * (1.0 - max(0.0, min(1.0, raw_progress))))
        return 3, 0.25, shaping, -15.0, "slow_wander"
    if opponent_mode == "self_play":
        shaping = max(0.0, 0.10 * (1.0 - max(0.0, min(1.0, raw_progress))))
        return 3, 0.25, shaping, -12.0, "slow_wander"
    return compute_curriculum_params(progress)


def evaluate_vs_rule_bot(
    model: ActorCritic,
    num_matches: int = 30,
    seed_offset: int = 5000,
    use_bounce_raycast: bool = True,
    use_laika: bool = False,
) -> dict[str, float]:
    """Run deterministic mini-evaluation vs RuleBasedBot or LaikaBot on unseen validation seeds."""
    weights, biases = model.export_actor_numpy()
    actor = NumpyMLPActor.from_numpy_params(
        weights=weights,
        biases=biases,
        obs_dim=model.obs_dim,
        action_dims=model.action_dims,
        use_bounce_raycast=use_bounce_raycast,
        fire_safety_mask=model.fire_safety_mask,
    )
    env = TankTroubleEnv(use_bounce_raycast=use_bounce_raycast, seed=seed_offset)
    wins = 0
    self_kills = 0
    lengths: list[int] = []

    for i in range(num_matches):
        s = seed_offset + i
        opp = LaikaBot(seed=s + 999) if use_laika else RuleBasedBot(seed=s + 999)
        env.set_opponent(opp)
        obs, _ = env.reset(seed=s)
        done = False
        while not done:
            act = actor.act_from_obs(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        lengths.append(int(info["steps"]))
        if info["outcome"] == "win":
            wins += 1
        elif info["outcome"] == "self_kill":
            self_kills += 1

    return {
        "win_rate": wins / max(1, num_matches),
        "self_kill_rate": self_kills / max(1, num_matches),
        "avg_steps": float(np.mean(lengths)) if lengths else 0.0,
    }


def save_checkpoint(
    path: Path,
    model: ActorCritic,
    optimizer: optim.Optimizer,
    global_step: int,
    update_idx: int,
    stage: int,
    use_bounce_raycast: bool,
    history: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": int(global_step),
            "update_idx": int(update_idx),
            "stage": int(stage),
            "obs_dim": model.obs_dim,
            "action_dims": list(model.action_dims),
            "hidden_dims": list(model.hidden_dims),
            "use_bounce_raycast": bool(use_bounce_raycast),
            "fire_safety_mask": bool(model.fire_safety_mask),
            "history": history,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    use_bounce_raycast = not args.no_bounce_rays

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    if args.smoke_test:
        args.rollout_steps = min(args.rollout_steps, 128)
        args.batch_size = min(args.batch_size, 256)
        args.total_timesteps = args.num_envs * args.rollout_steps * 4

    steps_per_update = args.num_envs * args.rollout_steps
    total_updates = max(1, (args.total_timesteps + steps_per_update - 1) // steps_per_update)
    total_timesteps = total_updates * steps_per_update

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    config = load_config()
    if args.resume is not None and args.init_weights is not None:
        raise ValueError("Cannot pass both --resume and --init-weights.")

    loaded_ckpt: dict[str, Any] | None = None
    if args.resume is not None:
        loaded_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
    elif args.init_weights is not None:
        loaded_ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)

    if args.hidden_dims is not None:
        hidden_dims = tuple(int(x.strip()) for x in args.hidden_dims.split(",") if x.strip())
    elif loaded_ckpt is not None and "hidden_dims" in loaded_ckpt:
        hidden_dims = tuple(int(x) for x in loaded_ckpt["hidden_dims"])
    else:
        hidden_dims = tuple([int(args.hidden_size)] * int(args.num_layers))
    action_dims = (3, 3, 2)
    fire_safety_mask = bool(
        args.fire_safety_mask
        or (loaded_ckpt is not None and bool(loaded_ckpt.get("fire_safety_mask", False)))
    ) and use_bounce_raycast

    model = ActorCritic(
        obs_dim=OBS_DIM,
        action_dims=action_dims,
        hidden_dims=hidden_dims,
        fire_safety_mask=fire_safety_mask,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    global_step = 0
    start_update = 1
    history: list[dict[str, Any]] = []

    ref_model: ActorCritic | None = None
    if args.resume is not None:
        assert loaded_ckpt is not None
        model.load_state_dict(loaded_ckpt["model_state_dict"])
        optimizer.load_state_dict(loaded_ckpt["optimizer_state_dict"])
        global_step = int(loaded_ckpt.get("global_step", 0))
        start_update = int(loaded_ckpt.get("update_idx", 0)) + 1
        history = list(loaded_ckpt.get("history", []))
        print(f"[Resume] Loaded {args.resume} at global_step={global_step}, next update={start_update}")
    elif args.init_weights is not None:
        assert loaded_ckpt is not None
        model.load_state_dict(loaded_ckpt["model_state_dict"], strict=False)
        print(f"[InitWeights] Loaded initial weights from {args.init_weights} (fresh PPO optimizer)")

    ent_coef = float(args.ent_coef) if args.ent_coef is not None else (0.001 if args.init_weights is not None else 0.012)
    ent_coef_end = float(args.ent_coef_end) if args.ent_coef_end is not None else (0.0002 if args.init_weights is not None else 0.002)
    kl_coef = float(args.kl_coef) if args.kl_coef >= 0.0 else (0.02 if args.init_weights is not None else 0.0)

    if kl_coef > 0.0 and args.init_weights is not None:
        ref_model = copy.deepcopy(model).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False

    if args.critic_warmup_updates >= 0:
        critic_warmup_updates = int(args.critic_warmup_updates)
    elif args.init_weights is not None:
        critic_warmup_updates = 1 if args.smoke_test else 5
    else:
        critic_warmup_updates = 0

    start_progress_map = {1: 0.0, 2: 0.20, 3: 0.55}
    start_progress = start_progress_map[int(args.start_stage)]

    dodge_drill = bool(args.dodge_drill or args.opponent_mode == "dodge_drill")
    if args.dodge_drill and args.opponent_mode == "curriculum":
        args.opponent_mode = "dodge_drill"
    dodge_bonus = float(args.dodge_bonus) if args.dodge_bonus is not None else (0.12 if dodge_drill else 0.03)
    dodge_danger_penalty = (
        float(args.dodge_danger_penalty)
        if args.dodge_danger_penalty is not None
        else (0.015 if dodge_drill else 0.0)
    )

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"[Config] device={device} ({gpu_name}) | obs_dim={OBS_DIM} | hidden_dims={list(hidden_dims)} | "
        f"num_envs={args.num_envs} | rollout_steps={args.rollout_steps} | batch_size={args.batch_size} | "
        f"total_updates={total_updates} ({total_timesteps:,} steps) | "
        f"start_stage={args.start_stage} | opponent_mode={args.opponent_mode} | "
        f"critic_warmup={critic_warmup_updates} | "
        f"ent={ent_coef}->{ent_coef_end} | kl={kl_coef}->{args.kl_coef_end}@{args.kl_decay_frac:.2f} | "
        f"smooth_pen={args.smoothness_penalty} | unsafe_shot_pen={args.unsafe_shot_penalty} | "
        f"dodge_drill={dodge_drill} | dodge_bonus={dodge_bonus} | dodge_danger_pen={dodge_danger_penalty} | "
        f"use_bounce_raycast={use_bounce_raycast} | fire_safety_mask={fire_safety_mask}"
    )

    vec_env = make_vec_env(
        num_envs=args.num_envs,
        seed=args.seed,
        use_bounce_raycast=use_bounce_raycast,
        config=config,
    )

    pool_snapshots: deque[tuple[list[np.ndarray], list[np.ndarray]]] = deque(maxlen=10)
    saved_milestones: set[str] = set()
    for name in ("easy", "medium", "hard"):
        if (ckpt_dir / f"bot_{name}.pt").exists() and (
            args.resume is not None or args.start_stage > 1 or args.opponent_mode != "curriculum"
        ):
            saved_milestones.add(name)

    try:
        # Configure initial stage before first reset
        init_raw_progress = global_step / max(1, total_timesteps)
        init_progress = start_progress + (1.0 - start_progress) * init_raw_progress
        init_stage, init_wall, init_shaping, init_sk, init_sub = resolve_stage_config(
            args.opponent_mode, init_progress, init_raw_progress
        )
        if args.self_kill_penalty is not None:
            init_sk = float(args.self_kill_penalty)
        vec_env.call(
            "configure_stage",
            init_stage,
            init_wall,
            init_shaping,
            init_sk,
            init_sub,
            args.smoothness_penalty,
            args.unsafe_shot_penalty,
            args.opponent_mode,
            dodge_bonus,
            dodge_danger_penalty,
            dodge_drill,
        )
        if init_stage == 3:
            cur_params = model.export_actor_numpy()
            pool_snapshots.append(cur_params)
            vec_env.call("update_self_play_weights", cur_params, list(pool_snapshots), fire_safety_mask)

        obs_np, _ = vec_env.reset(seed=args.seed)
        next_obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
        next_done = torch.zeros(args.num_envs, dtype=torch.float32, device=device)

        obs_buf = torch.zeros((args.rollout_steps, args.num_envs, OBS_DIM), dtype=torch.float32, device=device)
        actions_buf = torch.zeros((args.rollout_steps, args.num_envs, len(action_dims)), dtype=torch.long, device=device)
        logprobs_buf = torch.zeros((args.rollout_steps, args.num_envs), dtype=torch.float32, device=device)
        rewards_buf = torch.zeros((args.rollout_steps, args.num_envs), dtype=torch.float32, device=device)
        dones_buf = torch.zeros((args.rollout_steps, args.num_envs), dtype=torch.float32, device=device)
        values_buf = torch.zeros((args.rollout_steps, args.num_envs), dtype=torch.float32, device=device)

        ep_outcomes: deque[str] = deque(maxlen=100)
        ep_lengths: deque[int] = deque(maxlen=100)
        ep_returns: deque[float] = deque(maxlen=100)
        running_returns = np.zeros(args.num_envs, dtype=np.float64)

        prev_stage = init_stage
        train_start_time = time.perf_counter()
        best_eval_score = -1e9
        best_rule_score = -1e9
        best_laika_score = -1e9
        has_best_checkpoint = False

        if args.eval_interval > 0 and args.init_weights is not None:
            rule0 = evaluate_vs_rule_bot(model, args.eval_matches, 5000, use_bounce_raycast, use_laika=False)
            laika0 = evaluate_vs_rule_bot(model, args.eval_matches, 5000, use_bounce_raycast, use_laika=True)
            best_rule_score = rule0["win_rate"] - 0.5 * rule0["self_kill_rate"]
            best_laika_score = laika0["win_rate"] - 0.5 * laika0["self_kill_rate"]
            if args.opponent_mode in ("mixed", "exploit_bots", "laika_only", "self_play", "dodge_drill"):
                best_eval_score = (
                    0.45 * laika0["win_rate"]
                    + 0.45 * rule0["win_rate"]
                    + 0.10 * min(laika0["win_rate"], rule0["win_rate"])
                    - 0.60 * max(laika0["self_kill_rate"], rule0["self_kill_rate"])
                )
            else:
                best_eval_score = best_rule_score
            has_best_checkpoint = True
            save_checkpoint(
                ckpt_dir / "best_vs_rule.pt", model, optimizer, 0, 0, init_stage, use_bounce_raycast, history
            )
            save_checkpoint(
                ckpt_dir / "best_vs_laika.pt", model, optimizer, 0, 0, init_stage, use_bounce_raycast, history
            )
            save_checkpoint(
                ckpt_dir / "bot_hard.pt", model, optimizer, 0, 0, init_stage, use_bounce_raycast, history
            )
            print(
                f"[Eval @ step=       0] vs Rule ({args.eval_matches}g): win={rule0['win_rate']*100:5.1f}% sk={rule0['self_kill_rate']*100:4.1f}% | "
                f"vs Laika: win={laika0['win_rate']*100:5.1f}% sk={laika0['self_kill_rate']*100:4.1f}% | score={best_eval_score:.3f}"
            )

        for update in range(start_update, total_updates + 1):
            update_t0 = time.perf_counter()
            raw_progress = global_step / max(1, total_timesteps)
            progress = start_progress + (1.0 - start_progress) * raw_progress
            stage, wall_ratio, shaping_w, sk_pen, s1_sub = resolve_stage_config(
                args.opponent_mode, progress, raw_progress
            )
            if args.self_kill_penalty is not None:
                sk_pen = float(args.self_kill_penalty)

            in_critic_warmup = update <= critic_warmup_updates
            for param in model.actor.parameters():
                param.requires_grad = not in_critic_warmup

            # Save stage transition milestones
            if prev_stage == 1 and stage >= 2 and "easy" not in saved_milestones:
                save_checkpoint(
                    ckpt_dir / "bot_easy.pt", model, optimizer, global_step, update - 1, prev_stage, use_bounce_raycast, history
                )
                saved_milestones.add("easy")
                print(f"[Milestone] Saved Stage-1 checkpoint -> {ckpt_dir / 'bot_easy.pt'}")
            if prev_stage <= 2 and stage == 3 and "medium" not in saved_milestones:
                save_checkpoint(
                    ckpt_dir / "bot_medium.pt", model, optimizer, global_step, update - 1, prev_stage, use_bounce_raycast, history
                )
                saved_milestones.add("medium")
                print(f"[Milestone] Saved Stage-2 checkpoint -> {ckpt_dir / 'bot_medium.pt'}")
            prev_stage = stage

            vec_env.call(
                "configure_stage",
                stage,
                wall_ratio,
                shaping_w,
                sk_pen,
                s1_sub,
                args.smoothness_penalty,
                args.unsafe_shot_penalty,
                args.opponent_mode,
                dodge_bonus,
                dodge_danger_penalty,
                dodge_drill,
            )
            if stage == 3:
                cur_params = model.export_actor_numpy()
                if update == 1 or len(pool_snapshots) == 0 or update % max(1, total_updates // 12) == 0:
                    pool_snapshots.append(cur_params)
                vec_env.call("update_self_play_weights", cur_params, list(pool_snapshots), fire_safety_mask)

            # Linear LR, Entropy & KL annealing
            frac = 1.0 - (update - 1.0) / max(1, total_updates)
            optimizer.param_groups[0]["lr"] = max(1e-5, frac * args.lr)
            cur_ent_coef = ent_coef_end + frac * (ent_coef - ent_coef_end)
            if kl_coef > 0.0:
                kl_t = min(1.0, raw_progress / max(1e-6, float(args.kl_decay_frac)))
                cur_kl_coef = kl_coef + kl_t * (float(args.kl_coef_end) - kl_coef)
            else:
                cur_kl_coef = 0.0

            # Rollout phase
            model.eval()
            for step in range(args.rollout_steps):
                global_step += args.num_envs
                obs_buf[step] = next_obs
                dones_buf[step] = next_done

                with torch.no_grad():
                    action, logprob, _, value = model.get_action_and_value(next_obs)
                values_buf[step] = value
                actions_buf[step] = action
                logprobs_buf[step] = logprob

                next_obs_np, rewards_np, terminated_np, truncated_np, infos = vec_env.step(action.cpu().numpy())
                rewards_buf[step] = torch.as_tensor(rewards_np, dtype=torch.float32, device=device)

                done_np = np.logical_or(terminated_np, truncated_np)
                running_returns += rewards_np

                if np.any(done_np) and "outcome" in infos:
                    outcomes_arr = infos["outcome"]
                    steps_arr = infos["steps"]
                    for env_i in range(args.num_envs):
                        if done_np[env_i]:
                            ep_outcomes.append(str(outcomes_arr[env_i]))
                            ep_lengths.append(int(steps_arr[env_i]))
                            ep_returns.append(float(running_returns[env_i]))
                            running_returns[env_i] = 0.0

                next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
                next_done = torch.as_tensor(done_np, dtype=torch.float32, device=device)

            # Compute GAE advantages and returns
            model.train()
            with torch.no_grad():
                next_value = model.get_value(next_obs)
                advantages = torch.zeros_like(rewards_buf, device=device)
                last_gae_lam = torch.zeros(args.num_envs, dtype=torch.float32, device=device)
                for t in reversed(range(args.rollout_steps)):
                    if t == args.rollout_steps - 1:
                        next_non_terminal = 1.0 - next_done
                        next_values = next_value
                    else:
                        next_non_terminal = 1.0 - dones_buf[t + 1]
                        next_values = values_buf[t + 1]
                    delta = rewards_buf[t] + args.gamma * next_values * next_non_terminal - values_buf[t]
                    last_gae_lam = delta + args.gamma * args.gae_lambda * next_non_terminal * last_gae_lam
                    advantages[t] = last_gae_lam
                returns = advantages + values_buf

            b_obs = obs_buf.reshape((-1, OBS_DIM))
            b_actions = actions_buf.reshape((-1, len(action_dims)))
            b_logprobs = logprobs_buf.reshape(-1)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values_buf.reshape(-1)

            total_batch = b_obs.shape[0]
            minibatch_size = min(args.batch_size, total_batch)
            b_inds = np.arange(total_batch)

            pg_losses: list[float] = []
            v_losses: list[float] = []
            entropies: list[float] = []

            for _ in range(args.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, total_batch, minibatch_size):
                    mb_inds = b_inds[start : start + minibatch_size]
                    _, new_logprob, entropy, new_value = model.get_action_and_value(
                        b_obs[mb_inds], b_actions[mb_inds]
                    )
                    logratio = new_logprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    mb_adv = b_advantages[mb_inds]
                    if mb_adv.numel() > 1:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_loss_unclipped = (new_value - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        new_value - b_values[mb_inds], -args.clip_coef, args.clip_coef
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                    entropy_loss = entropy.mean()
                    if in_critic_warmup:
                        loss = args.vf_coef * v_loss
                    else:
                        loss = pg_loss - cur_ent_coef * entropy_loss + args.vf_coef * v_loss
                        if ref_model is not None and cur_kl_coef > 0.0:
                            cur_logits = model.forward_actor(b_obs[mb_inds])
                            with torch.no_grad():
                                ref_logits = ref_model.forward_actor(b_obs[mb_inds])
                            cur_heads = torch.split(cur_logits, model.action_dims, dim=-1)
                            ref_heads = torch.split(ref_logits, model.action_dims, dim=-1)
                            kl_loss = sum(
                                kl_divergence(Categorical(logits=ch), Categorical(logits=rh))
                                for ch, rh in zip(cur_heads, ref_heads)
                            ).mean()
                            loss = loss + cur_kl_coef * kl_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    entropies.append(float(entropy_loss.item()))

            update_elapsed = max(1e-9, time.perf_counter() - update_t0)
            sps = steps_per_update / update_elapsed

            n_eps = len(ep_outcomes)
            win_rate = sum(1 for o in ep_outcomes if o == "win") / n_eps if n_eps > 0 else 0.0
            sk_rate = sum(1 for o in ep_outcomes if o == "self_kill") / n_eps if n_eps > 0 else 0.0
            avg_ret = float(np.mean(ep_returns)) if ep_returns else 0.0
            avg_len = float(np.mean(ep_lengths)) if ep_lengths else 0.0

            record = {
                "update": update,
                "global_step": global_step,
                "stage": stage,
                "win_rate": round(win_rate, 4),
                "self_kill_rate": round(sk_rate, 4),
                "avg_return": round(avg_ret, 4),
                "avg_ep_len": round(avg_len, 2),
                "pg_loss": round(float(np.mean(pg_losses)), 5),
                "v_loss": round(float(np.mean(v_losses)), 5),
                "entropy": round(float(np.mean(entropies)), 4),
                "sps": round(sps, 1),
            }
            history.append(record)

            if update == 1 or update % 5 == 0 or update == total_updates or args.smoke_test:
                print(
                    f"[Update {update:4d}/{total_updates}] step={global_step:8d} | stage={stage} | "
                    f"sps={sps:7.1f} | win={win_rate*100:5.1f}% | self_kill={sk_rate*100:4.1f}% | "
                    f"ret={avg_ret:6.2f} | ent={record['entropy']:.3f}"
                )

            if args.eval_interval > 0 and (update % args.eval_interval == 0 or update == total_updates):
                rule_res = evaluate_vs_rule_bot(model, args.eval_matches, 5000, use_bounce_raycast, use_laika=False)
                laika_res = evaluate_vs_rule_bot(model, args.eval_matches, 5000, use_bounce_raycast, use_laika=True)
                rule_score = rule_res["win_rate"] - 0.5 * rule_res["self_kill_rate"]
                laika_score = laika_res["win_rate"] - 0.5 * laika_res["self_kill_rate"]
                if rule_score >= best_rule_score:
                    best_rule_score = rule_score
                    save_checkpoint(
                        ckpt_dir / "best_vs_rule.pt", model, optimizer, global_step, update, stage, use_bounce_raycast, history
                    )
                if laika_score >= best_laika_score:
                    best_laika_score = laika_score
                    save_checkpoint(
                        ckpt_dir / "best_vs_laika.pt", model, optimizer, global_step, update, stage, use_bounce_raycast, history
                    )
                if args.opponent_mode in ("mixed", "exploit_bots", "laika_only", "self_play", "dodge_drill"):
                    eval_score = (
                        0.45 * laika_res["win_rate"]
                        + 0.45 * rule_res["win_rate"]
                        + 0.10 * min(laika_res["win_rate"], rule_res["win_rate"])
                        - 0.60 * max(laika_res["self_kill_rate"], rule_res["self_kill_rate"])
                    )
                else:
                    eval_score = rule_score
                improved = ""
                if eval_score >= best_eval_score:
                    best_eval_score = eval_score
                    has_best_checkpoint = True
                    save_checkpoint(
                        ckpt_dir / "bot_hard.pt", model, optimizer, global_step, update, stage, use_bounce_raycast, history
                    )
                    improved = " [NEW BEST -> bot_hard.pt]"
                print(
                    f"[Eval @ step={global_step:8d}] vs Rule ({args.eval_matches}g): win={rule_res['win_rate']*100:5.1f}% sk={rule_res['self_kill_rate']*100:4.1f}% | "
                    f"vs Laika: win={laika_res['win_rate']*100:5.1f}% sk={laika_res['self_kill_rate']*100:4.1f}% | score={eval_score:.3f}{improved}"
                )

            if update % args.save_interval == 0 or update == total_updates:
                save_checkpoint(
                    ckpt_dir / f"ckpt_step_{global_step}.pt",
                    model,
                    optimizer,
                    global_step,
                    update,
                    stage,
                    use_bounce_raycast,
                    history,
                )
                save_checkpoint(
                    ckpt_dir / "latest.pt",
                    model,
                    optimizer,
                    global_step,
                    update,
                    stage,
                    use_bounce_raycast,
                    history,
                )

        # Guarantee all 3 difficulty checkpoints exist upon completion
        if "easy" not in saved_milestones:
            save_checkpoint(
                ckpt_dir / "bot_easy.pt", model, optimizer, global_step, total_updates, 1, use_bounce_raycast, history
            )
        if "medium" not in saved_milestones:
            save_checkpoint(
                ckpt_dir / "bot_medium.pt", model, optimizer, global_step, total_updates, 2, use_bounce_raycast, history
            )
        save_checkpoint(
            ckpt_dir / "final_hard.pt", model, optimizer, global_step, total_updates, 3, use_bounce_raycast, history
        )
        if not has_best_checkpoint:
            save_checkpoint(
                ckpt_dir / "bot_hard.pt", model, optimizer, global_step, total_updates, 3, use_bounce_raycast, history
            )

        with (ckpt_dir / "training_history.json").open("w", encoding="utf-8") as fh:
            json.dump(history, fh, indent=2)

        total_elapsed = max(1e-9, time.perf_counter() - train_start_time)
        avg_sps = (total_updates - start_update + 1) * steps_per_update / total_elapsed
        print(
            f"[Done] Finished {total_updates - start_update + 1} updates in {total_elapsed:.2f}s "
            f"(avg {avg_sps:.1f} steps/sec). Checkpoints saved in {ckpt_dir}"
        )
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
