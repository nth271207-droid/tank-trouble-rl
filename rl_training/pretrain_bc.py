"""Behavior Cloning (BC) warm-start from RuleBasedBot expert trajectories."""

from __future__ import annotations

import argparse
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
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from rl_training.baselines import LaikaBot, RandomBot, RuleBasedBot, TargetBot
from rl_training.engine import OBS_DIM, TankTroubleEnv, extract_observation
from rl_training.engine.maze import Mulberry32
from rl_training.model import ActorCritic
from rl_training.numpy_actor import NumpyMLPActor


def collect_expert_dataset(
    num_samples: int,
    seed: int = 10000,
    noise_prob: float = 0.08,
    use_bounce_raycast: bool = True,
    expert: str = "rule",
    keep_only_wins: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect (obs, expert_action) pairs from RuleBasedBot or LaikaBot across diverse matchups."""
    obs_list: list[np.ndarray] = []
    act_list: list[list[int]] = []

    rng = Mulberry32(seed)
    env = TankTroubleEnv(use_bounce_raycast=use_bounce_raycast, seed=seed)
    episode_idx = 0

    while len(obs_list) < num_samples:
        ep_seed = seed + episode_idx * 13
        episode_idx += 1

        roll = rng.next_float()
        if expert == "laika":
            expert0: Any = LaikaBot(seed=ep_seed + 1)
            if roll < 0.45:
                matchup = "mirror"
                opp: Any = LaikaBot(seed=ep_seed + 2)
            elif roll < 0.80:
                matchup = "vs_rule"
                opp = RuleBasedBot(seed=ep_seed + 2)
            elif roll < 0.92:
                matchup = "vs_random"
                opp = RandomBot(seed=ep_seed + 2)
            else:
                matchup = "vs_target"
                opp = TargetBot(move_speed_mode="slow_wander", seed=ep_seed + 2)
        else:
            expert0 = RuleBasedBot(seed=ep_seed + 1)
            if roll < 0.65:
                matchup = "mirror"
                opp = RuleBasedBot(seed=ep_seed + 2)
            elif roll < 0.85:
                matchup = "vs_random"
                opp = RandomBot(seed=ep_seed + 2)
            else:
                matchup = "vs_target"
                opp = TargetBot(move_speed_mode="slow_wander", seed=ep_seed + 2)

        env.set_opponent(opp)
        _, _ = env.reset(seed=ep_seed)
        assert env.world is not None

        ep_obs0: list[np.ndarray] = []
        ep_act0: list[list[int]] = []
        ep_obs1: list[np.ndarray] = []
        ep_act1: list[list[int]] = []

        done = False
        while not done and (keep_only_wins or len(obs_list) + len(ep_obs0) + len(ep_obs1) < num_samples):
            world = env.world
            obs0 = extract_observation(world, 0, use_bounce_raycast=use_bounce_raycast)
            exp_act0 = expert0.act(world, 0)
            ep_obs0.append(obs0)
            ep_act0.append(exp_act0)

            if matchup == "mirror" and world.tanks[1].alive:
                obs1 = extract_observation(world, 1, use_bounce_raycast=use_bounce_raycast)
                exp_act1 = opp.act(world, 1)
                ep_obs1.append(obs1)
                ep_act1.append(exp_act1)
                exec_act1 = list(exp_act1)
            else:
                exec_act1 = opp.act(world, 1) if world.tanks[1].alive else [1, 1, 0]

            # Mild move/turn execution noise reduces BC covariate shift while keeping expert labels clean
            exec_act0 = list(exp_act0)
            if rng.next_float() < noise_prob:
                exec_act0[0] = rng.next_int(3)
                exec_act0[1] = rng.next_int(3)

            step_res = world.step([exec_act0, exec_act1])
            done = (
                not world.tanks[0].alive
                or not world.tanks[1].alive
                or world.step_count >= env.max_episode_steps
                or len(step_res["killed_ids"]) > 0
            )

        assert env.world is not None
        t0_alive = env.world.tanks[0].alive
        t1_alive = env.world.tanks[1].alive
        if (not keep_only_wins) or (t0_alive and not t1_alive):
            obs_list.extend(ep_obs0)
            act_list.extend(ep_act0)
        if ep_obs1 and ((not keep_only_wins) or (t1_alive and not t0_alive)):
            obs_list.extend(ep_obs1)
            act_list.extend(ep_act1)

    obs_arr = np.asarray(obs_list[:num_samples], dtype=np.float32)
    act_arr = np.asarray(act_list[:num_samples], dtype=np.int64)
    return obs_arr, act_arr


def validate_bc_policy(
    model: ActorCritic,
    num_matches: int = 50,
    seed_offset: int = 5000,
    use_bounce_raycast: bool = True,
) -> dict[str, dict[str, float]]:
    """Evaluate BC policy on unseen validation seeds against RandomBot and RuleBasedBot."""
    weights, biases = model.export_actor_numpy()
    actor = NumpyMLPActor.from_numpy_params(
        weights=weights,
        biases=biases,
        obs_dim=model.obs_dim,
        action_dims=model.action_dims,
        use_bounce_raycast=use_bounce_raycast,
    )

    results: dict[str, dict[str, float]] = {}
    env = TankTroubleEnv(use_bounce_raycast=use_bounce_raycast, seed=seed_offset)

    for opp_name in ("RandomBot", "RuleBasedBot", "LaikaBot"):
        wins = 0
        draws = 0
        self_kills = 0
        lengths: list[int] = []

        for i in range(num_matches):
            s = seed_offset + i
            if opp_name == "RandomBot":
                opp: Any = RandomBot(seed=s + 999)
            elif opp_name == "RuleBasedBot":
                opp = RuleBasedBot(seed=s + 999)
            else:
                opp = LaikaBot(seed=s + 999)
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
            elif info["outcome"] == "draw":
                draws += 1

        results[opp_name] = {
            "win_rate": round(100.0 * wins / num_matches, 1),
            "draw_rate": round(100.0 * draws / num_matches, 1),
            "self_kill_rate": round(100.0 * self_kills / num_matches, 1),
            "avg_steps": round(float(np.mean(lengths)), 1),
        }
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Behavior Cloning warm-start from RuleBasedBot")
    parser.add_argument("--num-samples", type=int, default=80000, help="Expert state-action samples to collect")
    parser.add_argument("--epochs", type=int, default=25, help="BC training epochs")
    parser.add_argument("--batch-size", type=int, default=512, help="BC minibatch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate")
    parser.add_argument("--fire-pos-weight", type=float, default=1.3, help="Class weight for fire=1")
    parser.add_argument("--noise-prob", type=float, default=0.08, help="Execution noise during expert collection")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument(
        "--hidden-dims",
        type=str,
        default=None,
        help="Comma-separated hidden layer sizes, e.g. 256,256,128 (overrides --hidden-size/--num-layers)",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=10000, help="Collection seed (>=10000 disjoint from eval)")
    parser.add_argument("--output", type=str, default="rl_training/checkpoints/bc_pretrain.pt")
    parser.add_argument("--expert", type=str, default="rule", choices=["rule", "laika"], help="Expert policy for BC collection")
    parser.add_argument("--keep-only-wins", action="store_true", help="Keep only trajectories from clean winning episodes (filters out losses/self-kills)")
    parser.add_argument("--no-bounce-rays", action="store_true")
    parser.add_argument("--val-matches", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    )
    use_bounce_raycast = not args.no_bounce_rays

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    t0 = time.perf_counter()
    print(f"[BC] Collecting {args.num_samples:,} expert samples from expert={args.expert} (seed>={args.seed})...")
    obs_np, act_np = collect_expert_dataset(
        num_samples=args.num_samples,
        seed=args.seed,
        noise_prob=args.noise_prob,
        use_bounce_raycast=use_bounce_raycast,
        expert=args.expert,
        keep_only_wins=args.keep_only_wins,
    )
    collect_sec = time.perf_counter() - t0
    fire_rate = float(np.mean(act_np[:, 2])) * 100.0
    print(f"[BC] Collected {len(obs_np):,} samples in {collect_sec:.2f}s (fire_rate={fire_rate:.2f}%)")

    dataset = TensorDataset(torch.from_numpy(obs_np), torch.from_numpy(act_np))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    if args.hidden_dims is not None:
        hidden_dims = tuple(int(x.strip()) for x in args.hidden_dims.split(",") if x.strip())
    else:
        hidden_dims = tuple([int(args.hidden_size)] * int(args.num_layers))
    print(f"[BC] Model architecture: obs_dim={OBS_DIM}, hidden_dims={list(hidden_dims)}")
    model = ActorCritic(obs_dim=OBS_DIM, action_dims=(3, 3, 2), hidden_dims=hidden_dims).to(device)
    optimizer = torch.optim.AdamW(model.actor.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    ce_move = nn.CrossEntropyLoss()
    ce_turn = nn.CrossEntropyLoss()
    ce_fire = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, float(args.fire_pos_weight)], dtype=torch.float32, device=device)
    )

    train_t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        correct_move = 0
        correct_turn = 0
        correct_fire = 0
        total_items = 0

        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            logits = model.forward_actor(bx)
            l_move, l_turn, l_fire = torch.split(logits, model.action_dims, dim=-1)
            loss = ce_move(l_move, by[:, 0]) + ce_turn(l_turn, by[:, 1]) + ce_fire(l_fire, by[:, 2])

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.actor.parameters(), 1.0)
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1
            with torch.no_grad():
                correct_move += int((l_move.argmax(dim=-1) == by[:, 0]).sum().item())
                correct_turn += int((l_turn.argmax(dim=-1) == by[:, 1]).sum().item())
                correct_fire += int((l_fire.argmax(dim=-1) == by[:, 2]).sum().item())
                total_items += int(bx.shape[0])

        scheduler.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"[BC Epoch {epoch:2d}/{args.epochs}] loss={total_loss / max(1, n_batches):.4f} | "
                f"acc(move={100*correct_move/total_items:.1f}%, "
                f"turn={100*correct_turn/total_items:.1f}%, "
                f"fire={100*correct_fire/total_items:.1f}%)"
            )

    train_sec = time.perf_counter() - train_t0
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "global_step": 0,
            "update_idx": 0,
            "stage": 2,
            "obs_dim": model.obs_dim,
            "action_dims": list(model.action_dims),
            "hidden_dims": list(model.hidden_dims),
            "use_bounce_raycast": bool(use_bounce_raycast),
            "history": [],
        },
        out_path,
    )
    print(f"[BC] Saved warm-start checkpoint -> {out_path} ({train_sec:.2f}s train)")

    if args.val_matches > 0:
        val_res = validate_bc_policy(
            model,
            num_matches=args.val_matches,
            seed_offset=5000,
            use_bounce_raycast=use_bounce_raycast,
        )
        for opp_name, metrics in val_res.items():
            print(
                f"[BC Val vs {opp_name:<12}] win={metrics['win_rate']:5.1f}% | "
                f"draw={metrics['draw_rate']:4.1f}% | self_kill={metrics['self_kill_rate']:4.1f}% | "
                f"avg_steps={metrics['avg_steps']}"
            )


if __name__ == "__main__":
    main()
