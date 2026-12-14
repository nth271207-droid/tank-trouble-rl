"""Speed benchmark and 200-match stability evaluation for TankTroubleEnv & RuleBasedBot."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
_existing_pp = os.environ.get("PYTHONPATH", "")
if _PROJECT_ROOT not in _existing_pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = f"{_PROJECT_ROOT}{os.pathsep}{_existing_pp}" if _existing_pp else _PROJECT_ROOT

import numpy as np

from rl_training.baselines import RandomBot, RuleBasedBot
from rl_training.engine import HAS_NUMBA, TankTroubleEnv


def benchmark_throughput(
    name: str,
    env: TankTroubleEnv,
    agent_bot: object,
    num_steps: int = 10_000,
) -> float:
    """Measure environment + agent throughput in steps/sec."""
    # Warmup (triggers Numba JIT compilation if active)
    obs, _ = env.reset(seed=0)
    for _ in range(100):
        assert env.world is not None
        act = agent_bot.act(env.world, env.agent_id)  # type: ignore[attr-defined]
        obs, _, terminated, truncated, _ = env.step(act)
        if terminated or truncated:
            obs, _ = env.reset()

    seed = 1000
    obs, _ = env.reset(seed=seed)
    t0 = time.perf_counter()
    for _ in range(num_steps):
        assert env.world is not None
        act = agent_bot.act(env.world, env.agent_id)  # type: ignore[attr-defined]
        obs, _, terminated, truncated, _ = env.step(act)
        if terminated or truncated:
            seed += 1
            if hasattr(agent_bot, "reset"):
                agent_bot.reset(seed=seed)  # type: ignore[attr-defined]
            obs, _ = env.reset(seed=seed)
    elapsed = time.perf_counter() - t0
    sps = num_steps / max(1e-9, elapsed)
    print(f"[Throughput] {name:<42} | {sps:9.1f} steps/sec ({elapsed:.2f}s / {num_steps} steps)")
    return sps


def run_200_match_stability_test(num_matches: int = 200) -> dict[str, float]:
    """Run 200 fixed-seed matches of RuleBasedBot vs RandomBot and check stability/win-rate."""
    rule_bot = RuleBasedBot(seed=0)
    random_bot = RandomBot(seed=0)
    env = TankTroubleEnv(opponent=random_bot, seed=0)

    wins = 0
    losses = 0
    draws = 0
    rule_self_kills = 0
    enemy_self_kills = 0
    lengths: list[int] = []
    total_steps = 0

    t0 = time.perf_counter()
    for seed in range(num_matches):
        rule_bot.reset(seed=seed)
        obs, _ = env.reset(seed=seed)
        assert np.all(np.isfinite(obs)), f"Non-finite initial obs at seed {seed}"
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0), f"Obs out of bounds at seed {seed}"

        done = False
        steps = 0
        while not done:
            assert env.world is not None
            act = rule_bot.act(env.world, env.agent_id)
            obs, reward, terminated, truncated, info = env.step(act)
            steps += 1
            total_steps += 1

            if not np.all(np.isfinite(obs)) or not np.isfinite(reward):
                raise AssertionError(f"NaN/Inf detected at seed={seed}, step={steps}")
            if np.any(obs < -1.0) or np.any(obs > 1.0):
                raise AssertionError(f"Obs out of [-1, 1] at seed={seed}, step={steps}")
            if steps > env.max_episode_steps + 1:
                raise AssertionError(f"Episode hang detected at seed={seed}")

            done = terminated or truncated

        lengths.append(steps)
        outcome = info["outcome"]
        if outcome == "win":
            wins += 1
        elif outcome == "loss":
            losses += 1
        elif outcome == "self_kill":
            rule_self_kills += 1
            losses += 1
        else:
            draws += 1

        if info["enemy_self_killed"]:
            enemy_self_kills += 1

    elapsed = time.perf_counter() - t0
    dt = env.config["simulation"]["dt"]
    win_rate = 100.0 * wins / num_matches
    loss_rate = 100.0 * losses / num_matches
    draw_rate = 100.0 * draws / num_matches
    self_kill_rate = 100.0 * rule_self_kills / num_matches
    enemy_self_kill_rate = 100.0 * enemy_self_kills / num_matches
    avg_len = float(np.mean(lengths))
    min_len = int(np.min(lengths))
    max_len = int(np.max(lengths))

    print("\n=== 200-Match Stability Report: RuleBasedBot vs RandomBot ===")
    print(f"Matches          : {num_matches} (seeds 0..{num_matches - 1})")
    print(f"NaN / Hang       : 0 / 0 (PASS)")
    print(f"Win Rate         : {wins}/{num_matches} ({win_rate:.1f}%)")
    print(f"Loss Rate (incl) : {losses}/{num_matches} ({loss_rate:.1f}%)")
    print(f"Draw / Timeout   : {draws}/{num_matches} ({draw_rate:.1f}%)")
    print(f"RuleBot SelfKill : {rule_self_kills}/{num_matches} ({self_kill_rate:.1f}%)")
    print(f"Random SelfKill  : {enemy_self_kills}/{num_matches} ({enemy_self_kill_rate:.1f}%)")
    print(f"Avg Ep Length    : {avg_len:.1f} steps ({avg_len * dt:.2f}s) | min={min_len}, max={max_len}")
    print(f"Eval Throughput  : {total_steps / max(1e-9, elapsed):.1f} steps/sec ({elapsed:.2f}s total)")

    return {
        "win_rate": win_rate,
        "loss_rate": loss_rate,
        "draw_rate": draw_rate,
        "self_kill_rate": self_kill_rate,
        "avg_length": avg_len,
    }


def main() -> None:
    print(f"Numba JIT Active (HAS_NUMBA): {HAS_NUMBA}")
    benchmark_throughput(
        "Env (use_bounce=True)  vs RandomBot",
        TankTroubleEnv(opponent=RandomBot(seed=1), use_bounce_raycast=True, seed=1),
        RandomBot(seed=2),
    )
    benchmark_throughput(
        "Env (use_bounce=False) vs RandomBot",
        TankTroubleEnv(opponent=RandomBot(seed=1), use_bounce_raycast=False, seed=1),
        RandomBot(seed=2),
    )
    benchmark_throughput(
        "Env (use_bounce=True)  vs RuleBasedBot",
        TankTroubleEnv(opponent=RuleBasedBot(seed=1), use_bounce_raycast=True, seed=1),
        RuleBasedBot(seed=2),
    )
    run_200_match_stability_test(200)


if __name__ == "__main__":
    main()
