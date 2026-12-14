"""Evaluate baselines and trained RL checkpoints over 200 fixed-seed matches -> metrics.json."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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

import numpy as np

from rl_training.baselines import LaikaBot, RandomBot, RuleBasedBot
from rl_training.engine import TankTroubleEnv, extract_observation
from rl_training.numpy_actor import NumpyMLPActor


class _ActorAgentWrapper:
    """Adapter exposing .act(world, tank_id) for NumpyMLPActor."""

    def __init__(self, actor: NumpyMLPActor, deterministic: bool = True) -> None:
        self.actor = actor
        self.deterministic = deterministic

    def reset(self, seed: int | None = None) -> None:
        del seed

    def act(self, world: Any, tank_id: int) -> list[int]:
        obs = extract_observation(
            world, tank_id, use_bounce_raycast=self.actor.use_bounce_raycast
        )
        return self.actor.act_from_obs(obs, deterministic=self.deterministic)


def evaluate_matchup(
    agent: Any,
    opponent_factory: Any,
    num_matches: int = 200,
    use_bounce_raycast: bool = True,
) -> dict[str, Any]:
    """Run num_matches fixed-seed matches (0..num_matches-1) and aggregate metrics."""
    env = TankTroubleEnv(use_bounce_raycast=use_bounce_raycast, seed=0)
    wins = 0
    losses = 0
    draws = 0
    self_kills = 0
    lengths: list[int] = []

    for seed in range(num_matches):
        opp = opponent_factory(seed)
        env.set_opponent(opp)
        if hasattr(agent, "reset"):
            agent.reset(seed=seed)
        _, _ = env.reset(seed=seed)

        done = False
        while not done:
            assert env.world is not None
            act = agent.act(env.world, env.agent_id)
            _, _, terminated, truncated, info = env.step(act)
            done = terminated or truncated

        lengths.append(int(info["steps"]))
        outcome = info["outcome"]
        if outcome == "win":
            wins += 1
        elif outcome == "self_kill":
            self_kills += 1
            losses += 1
        elif outcome == "loss":
            losses += 1
        else:
            draws += 1

    dt = float(env.config["simulation"]["dt"])
    avg_len = float(np.mean(lengths)) if lengths else 0.0
    return {
        "matches": num_matches,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "self_kills": self_kills,
        "win_rate": round(wins / num_matches, 4),
        "loss_rate": round(losses / num_matches, 4),
        "draw_rate": round(draws / num_matches, 4),
        "self_kill_rate": round(self_kills / num_matches, 4),
        "avg_episode_length_steps": round(avg_len, 2),
        "avg_episode_length_sec": round(avg_len * dt, 3),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Tank Trouble bots and export metrics.json")
    parser.add_argument("--models-dir", type=str, default="web_app/public/models")
    parser.add_argument("--checkpoint-dir", type=str, default="rl_training/checkpoints")
    parser.add_argument("--output", type=str, default="web_app/public/models/metrics.json")
    parser.add_argument("--num-matches", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models_dir = Path(args.models_dir)
    ckpt_dir = Path(args.checkpoint_dir)
    out_path = Path(args.output)

    baselines: dict[str, Any] = {
        "RandomBot_vs_RandomBot": evaluate_matchup(
            RandomBot(seed=0), lambda s: RandomBot(seed=s + 10000), args.num_matches
        ),
        "RuleBasedBot_vs_RandomBot": evaluate_matchup(
            RuleBasedBot(seed=0), lambda s: RandomBot(seed=s + 10000), args.num_matches
        ),
        "RuleBasedBot_vs_RuleBasedBot": evaluate_matchup(
            RuleBasedBot(seed=0), lambda s: RuleBasedBot(seed=s + 10000), args.num_matches
        ),
        "LaikaBot_vs_RandomBot": evaluate_matchup(
            LaikaBot(seed=0), lambda s: RandomBot(seed=s + 10000), args.num_matches
        ),
        "LaikaBot_vs_RuleBasedBot": evaluate_matchup(
            LaikaBot(seed=0), lambda s: RuleBasedBot(seed=s + 10000), args.num_matches
        ),
        "LaikaBot_vs_LaikaBot": evaluate_matchup(
            LaikaBot(seed=0), lambda s: LaikaBot(seed=s + 10000), args.num_matches
        ),
    }

    rl_models: dict[str, Any] = {}
    for model_key, filename in (
        ("rl_easy", "bot_easy.json"),
        ("rl_medium", "bot_medium.json"),
        ("rl_hard", "bot_hard.json"),
    ):
        model_path = models_dir / filename
        if not model_path.exists():
            print(f"[Skip] Missing exported model: {model_path}")
            continue
        actor = NumpyMLPActor.from_json(model_path)
        wrapper = _ActorAgentWrapper(actor, deterministic=True)
        rl_models[model_key] = {
            "model_file": filename,
            "use_bounce_raycast": actor.use_bounce_raycast,
            "vs_RandomBot": evaluate_matchup(
                wrapper,
                lambda s: RandomBot(seed=s + 10000),
                args.num_matches,
                use_bounce_raycast=actor.use_bounce_raycast,
            ),
            "vs_RuleBasedBot": evaluate_matchup(
                wrapper,
                lambda s: RuleBasedBot(seed=s + 10000),
                args.num_matches,
                use_bounce_raycast=actor.use_bounce_raycast,
            ),
            "vs_LaikaBot": evaluate_matchup(
                wrapper,
                lambda s: LaikaBot(seed=s + 10000),
                args.num_matches,
                use_bounce_raycast=actor.use_bounce_raycast,
            ),
        }

    history_path = ckpt_dir / "training_history.json"
    training_history: list[dict[str, Any]] = []
    if history_path.exists():
        with history_path.open("r", encoding="utf-8") as fh:
            training_history = json.load(fh)

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eval_matches": int(args.num_matches),
        "baselines": baselines,
        "rl_models": rl_models,
        "training_history": training_history,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    size_kb = out_path.stat().st_size / 1024.0
    print(f"[Evaluate] Saved {out_path} ({size_kb:.2f} KB)")
    for name, res in baselines.items():
        print(
            f"  Baseline {name:<30} | win={res['win_rate']*100:5.1f}% | "
            f"draw={res['draw_rate']*100:4.1f}% | sk={res['self_kill_rate']*100:4.1f}% | len={res['avg_episode_length_steps']}"
        )
    for name, bundle in rl_models.items():
        for vs_name in ("vs_RandomBot", "vs_RuleBasedBot", "vs_LaikaBot"):
            res = bundle[vs_name]
            print(
                f"  {name:<9} {vs_name:<16} | win={res['win_rate']*100:5.1f}% | "
                f"draw={res['draw_rate']*100:4.1f}% | sk={res['self_kill_rate']*100:4.1f}% | len={res['avg_episode_length_steps']}"
            )


if __name__ == "__main__":
    main()
