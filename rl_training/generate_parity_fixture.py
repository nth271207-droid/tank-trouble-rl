"""Generate 100-step Python-TypeScript parity fixture in shared/parity_fixture.json."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
_existing_pp = os.environ.get("PYTHONPATH", "")
if _PROJECT_ROOT not in _existing_pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = f"{_PROJECT_ROOT}{os.pathsep}{_existing_pp}" if _existing_pp else _PROJECT_ROOT

from rl_training.baselines import RuleBasedBot, TargetBot
from rl_training.engine import TankTroubleEnv, extract_observation
from rl_training.numpy_actor import NumpyMLPActor


def _run_episode_trace(
    actor: NumpyMLPActor,
    seed: int,
    num_steps: int,
    opponent: Any,
) -> tuple[dict[str, Any], bool, int]:
    env = TankTroubleEnv(
        opponent=opponent,
        use_bounce_raycast=actor.use_bounce_raycast,
        seed=seed,
    )
    _, _ = env.reset(seed=seed)
    assert env.world is not None
    world = env.world
    maze = world.maze

    initial_tanks = [
        {
            "tank_id": int(t.tank_id),
            "x": float(t.x),
            "y": float(t.y),
            "angle": float(t.angle),
        }
        for t in world.tanks
    ]

    steps_log: list[dict[str, Any]] = []
    bullets_fired = 0
    survived_full = True

    for step_idx in range(num_steps):
        obs0 = extract_observation(world, 0, use_bounce_raycast=actor.use_bounce_raycast)
        logits0 = actor.forward_logits(obs0)
        act0 = actor.act_from_obs(obs0, deterministic=True)
        act1 = opponent.act(world, 1) if world.tanks[1].alive else [1, 1, 0]

        step_res = world.step([act0, act1])
        bullets_fired += len(step_res["fired_by"])

        steps_log.append(
            {
                "step": step_idx,
                "obs_tank0": [float(v) for v in obs0.tolist()],
                "logits_tank0": [float(v) for v in logits0.tolist()],
                "action_tank0": [int(v) for v in act0],
                "action_tank1": [int(v) for v in act1],
                "tanks_after": [
                    {
                        "tank_id": int(t.tank_id),
                        "x": float(t.x),
                        "y": float(t.y),
                        "angle": float(t.angle),
                        "alive": bool(t.alive),
                        "fire_cooldown_timer": float(t.fire_cooldown_timer),
                        "active_bullets": int(t.active_bullets),
                    }
                    for t in world.tanks
                ],
                "bullets_after": [
                    {
                        "owner_id": int(b.owner_id),
                        "x": float(b.x),
                        "y": float(b.y),
                        "vx": float(b.vx),
                        "vy": float(b.vy),
                        "age": float(b.age),
                        "bounces": int(b.bounces),
                    }
                    for b in world.bullets
                ],
                "hits": [[int(k), int(v)] for k, v in step_res["hits"]],
            }
        )

        if not (world.tanks[0].alive and world.tanks[1].alive):
            survived_full = False

    fixture = {
        "seed": int(seed),
        "model_file": "bot_hard.json",
        "use_bounce_raycast": bool(actor.use_bounce_raycast),
        "num_steps": int(num_steps),
        "maze": {
            "cols": int(maze.cols),
            "rows": int(maze.rows),
            "cell_size": float(maze.cell_size),
            "wall_removal_ratio": float(maze.wall_removal_ratio),
            "h_walls": maze.h_walls.astype(int).tolist(),
            "v_walls": maze.v_walls.astype(int).tolist(),
            "segments": [[float(c) for c in seg] for seg in maze.segments.tolist()],
            "dist_table": maze.dist_table.astype(int).tolist(),
        },
        "initial_tanks": initial_tanks,
        "steps": steps_log,
    }
    return fixture, survived_full, bullets_fired


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate 100-step Python-TS parity fixture")
    parser.add_argument("--model", type=str, default="web_app/public/models/bot_hard.json")
    parser.add_argument("--output", type=str, default="shared/parity_fixture.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    out_path = Path(args.output)

    actor = NumpyMLPActor.from_json(model_path)

    chosen_fixture: dict[str, Any] | None = None
    for candidate_seed in range(args.seed, args.seed + 50):
        opp = RuleBasedBot(seed=candidate_seed)
        fixture, survived_full, bullets_fired = _run_episode_trace(
            actor, candidate_seed, args.steps, opp
        )
        if survived_full and bullets_fired >= 1:
            chosen_fixture = fixture
            break

    if chosen_fixture is None:
        # Fallback: slow-wandering target bot ensures full 100-step active physics trace
        opp = TargetBot(move_speed_mode="slow_wander", seed=args.seed)
        chosen_fixture, _, bullets_fired = _run_episode_trace(actor, args.seed, args.steps, opp)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(chosen_fixture, fh, separators=(",", ":"))

    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"[ParityFixture] Saved {out_path} ({size_kb:.2f} KB) | "
        f"seed={chosen_fixture['seed']} | steps={len(chosen_fixture['steps'])}"
    )


if __name__ == "__main__":
    main()
