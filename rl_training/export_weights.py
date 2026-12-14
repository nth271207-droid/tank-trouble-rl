"""Export PyTorch ActorCritic checkpoints to lightweight JSON for browser inference."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
_existing_pp = os.environ.get("PYTHONPATH", "")
if _PROJECT_ROOT not in _existing_pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = f"{_PROJECT_ROOT}{os.pathsep}{_existing_pp}" if _existing_pp else _PROJECT_ROOT

import numpy as np
import torch

from rl_training.model import ActorCritic
from rl_training.numpy_actor import NumpyMLPActor


def export_single_checkpoint(
    ckpt_path: Path,
    out_path: Path,
    name: str,
    decimals: int = 6,
    force_fire_safety_mask: bool = False,
) -> tuple[float, float]:
    """Export one .pt checkpoint to JSON and verify PyTorch-vs-NumPy logit parity."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    obs_dim = int(ckpt.get("obs_dim", 104))
    action_dims = tuple(int(d) for d in ckpt.get("action_dims", (3, 3, 2)))
    hidden_dims = tuple(int(h) for h in ckpt.get("hidden_dims", (256, 256)))
    use_bounce_raycast = bool(ckpt.get("use_bounce_raycast", True))
    fire_safety_mask = bool(force_fire_safety_mask or ckpt.get("fire_safety_mask", False)) and use_bounce_raycast

    model = ActorCritic(
        obs_dim=obs_dim,
        action_dims=action_dims,
        hidden_dims=hidden_dims,
        fire_safety_mask=fire_safety_mask,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    actor_dict = model.export_actor_json_dict(
        name=name,
        use_bounce_raycast=use_bounce_raycast,
        decimals=decimals,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(actor_dict, fh, separators=(",", ":"))

    # Verify numerical parity between PyTorch model and reloaded JSON actor
    reloaded = NumpyMLPActor.from_json(out_path)
    rng = np.random.default_rng(0)
    test_obs = rng.uniform(-1.0, 1.0, size=(3, obs_dim)).astype(np.float32)
    with torch.no_grad():
        torch_logits = model.forward_actor(torch.from_numpy(test_obs)).numpy()
    numpy_logits = np.stack([reloaded.forward_logits(o) for o in test_obs], axis=0)
    max_diff = float(np.max(np.abs(torch_logits - numpy_logits)))
    if max_diff >= 1e-4:
        raise AssertionError(f"Export parity error too high ({max_diff:.6e}) for {out_path}")

    size_kb = out_path.stat().st_size / 1024.0
    print(f"[Export] {ckpt_path} -> {out_path} ({size_kb:.2f} KB, max_diff={max_diff:.2e})")
    return size_kb, max_diff


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export PPO Actor weights to web_app/public/models/*.json")
    parser.add_argument("--checkpoint-dir", type=str, default="rl_training/checkpoints")
    parser.add_argument("--output-dir", type=str, default="web_app/public/models")
    parser.add_argument("--decimals", type=int, default=6)
    parser.add_argument("--input", type=str, default=None, help="Optional single .pt input path")
    parser.add_argument("--output", type=str, default=None, help="Optional single .json output path")
    parser.add_argument("--name", type=str, default="custom_bot", help="Model name for single export")
    parser.add_argument(
        "--fire-safety-mask",
        action="store_true",
        help="Force enable fire-safety mask on obs[101] during export",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input is not None:
        out = Path(args.output) if args.output is not None else Path(args.output_dir) / f"{args.name}.json"
        export_single_checkpoint(
            Path(args.input),
            out,
            name=args.name,
            decimals=args.decimals,
            force_fire_safety_mask=args.fire_safety_mask,
        )
        return

    ckpt_dir = Path(args.checkpoint_dir)
    out_dir = Path(args.output_dir)
    milestones = [
        ("bot_easy.pt", "bot_easy.json", "rl_easy"),
        ("bot_medium.pt", "bot_medium.json", "rl_medium"),
        ("bot_hard.pt", "bot_hard.json", "rl_hard"),
    ]
    exported = 0
    for src_name, dst_name, model_name in milestones:
        src_path = ckpt_dir / src_name
        if not src_path.exists():
            print(f"[Skip] Missing checkpoint: {src_path}")
            continue
        export_single_checkpoint(
            src_path,
            out_dir / dst_name,
            name=model_name,
            decimals=args.decimals,
            force_fire_safety_mask=args.fire_safety_mask,
        )
        exported += 1

    if exported == 0:
        raise FileNotFoundError(f"No milestone checkpoints (bot_easy/medium/hard.pt) found in {ckpt_dir}")


if __name__ == "__main__":
    main()
