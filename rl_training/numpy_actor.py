"""Pure-NumPy MLP Actor inference and JSON serialization (zero torch dependency)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rl_training.engine.maze import Mulberry32


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


class NumpyMLPActor:
    """Lightweight pure-NumPy MLP actor matching PyTorch ActorCritic and TypeScript inference."""

    def __init__(
        self,
        weights: Sequence[np.ndarray | Sequence[Sequence[float]]],
        biases: Sequence[np.ndarray | Sequence[float]],
        activation: str = "tanh",
        obs_dim: int = 104,
        action_dims: Sequence[int] = (3, 3, 2),
        use_bounce_raycast: bool = True,
        fire_safety_mask: bool = False,
    ) -> None:
        self.weights: list[np.ndarray] = [np.asarray(w, dtype=np.float32) for w in weights]
        self.biases: list[np.ndarray] = [np.asarray(b, dtype=np.float32) for b in biases]
        self.activation = str(activation).lower()
        self.obs_dim = int(obs_dim)
        self.action_dims = tuple(int(d) for d in action_dims)
        self.use_bounce_raycast = bool(use_bounce_raycast)
        self.fire_safety_mask = bool(fire_safety_mask)

        if len(self.weights) != len(self.biases) or len(self.weights) == 0:
            raise ValueError("weights and biases must be non-empty lists of equal length.")

    @property
    def hidden_dims(self) -> list[int]:
        return [int(w.shape[0]) for w in self.weights[:-1]]

    @classmethod
    def from_numpy_params(
        cls,
        weights: Sequence[np.ndarray],
        biases: Sequence[np.ndarray],
        activation: str = "tanh",
        obs_dim: int = 104,
        action_dims: Sequence[int] = (3, 3, 2),
        use_bounce_raycast: bool = True,
        fire_safety_mask: bool = False,
    ) -> NumpyMLPActor:
        return cls(
            weights=[np.array(w, dtype=np.float32, copy=True) for w in weights],
            biases=[np.array(b, dtype=np.float32, copy=True) for b in biases],
            activation=activation,
            obs_dim=obs_dim,
            action_dims=action_dims,
            use_bounce_raycast=use_bounce_raycast,
            fire_safety_mask=fire_safety_mask,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> NumpyMLPActor:
        with Path(path).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(
            weights=data["weights"],
            biases=data["biases"],
            activation=data.get("activation", "tanh"),
            obs_dim=int(data.get("obs_dim", 104)),
            action_dims=data.get("action_dims", [3, 3, 2]),
            use_bounce_raycast=bool(data.get("use_bounce_raycast", True)),
            fire_safety_mask=bool(data.get("fire_safety_mask", False)),
        )

    def forward_logits(self, obs: np.ndarray) -> np.ndarray:
        """Compute concatenated action head logits of shape (sum(action_dims),)."""
        x = np.asarray(obs[: self.obs_dim], dtype=np.float32)
        for idx in range(len(self.weights) - 1):
            z = x @ self.weights[idx].T + self.biases[idx]
            if self.activation == "tanh":
                x = np.tanh(z)
            elif self.activation == "relu":
                x = np.maximum(0.0, z)
            else:
                raise ValueError(f"Unsupported activation: {self.activation}")
        logits = np.asarray(x @ self.weights[-1].T + self.biases[-1], dtype=np.float32)
        if (
            self.fire_safety_mask
            and self.use_bounce_raycast
            and len(obs) > 101
            and float(obs[101]) < 0.5
        ):
            logits = logits.copy()
            fire_idx = self.action_dims[0] + self.action_dims[1] + 1
            logits[fire_idx] = -10000.0
        return logits

    def action_probs(self, logits: np.ndarray) -> list[np.ndarray]:
        """Split logits by action_dims and return per-head probability distributions."""
        probs: list[np.ndarray] = []
        offset = 0
        for dim in self.action_dims:
            head_logits = logits[offset : offset + dim]
            probs.append(_softmax(head_logits))
            offset += dim
        return probs

    def act_from_obs(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
        rng: Mulberry32 | None = None,
    ) -> list[int]:
        """Select MultiDiscrete action from an observation vector."""
        logits = self.forward_logits(obs)
        if deterministic:
            actions: list[int] = []
            offset = 0
            for dim in self.action_dims:
                actions.append(int(np.argmax(logits[offset : offset + dim])))
                offset += dim
            return actions

        probs_list = self.action_probs(logits)
        sampled: list[int] = []
        for probs in probs_list:
            u = rng.next_float() if rng is not None else float(np.random.random())
            cdf = 0.0
            chosen = len(probs) - 1
            for idx, p in enumerate(probs):
                cdf += float(p)
                if u <= cdf:
                    chosen = idx
                    break
            sampled.append(chosen)
        return sampled

    def to_json_dict(self, name: str, decimals: int = 6) -> dict[str, Any]:
        """Serialize actor weights into compact JSON-friendly dictionary."""
        rounded_weights = [
            [[round(float(val), decimals) for val in row] for row in w]
            for w in self.weights
        ]
        rounded_biases = [
            [round(float(val), decimals) for val in b]
            for b in self.biases
        ]
        return {
            "name": name,
            "obs_dim": self.obs_dim,
            "action_dims": list(self.action_dims),
            "hidden_dims": self.hidden_dims,
            "activation": self.activation,
            "use_bounce_raycast": self.use_bounce_raycast,
            "fire_safety_mask": self.fire_safety_mask,
            "weights": rounded_weights,
            "biases": rounded_biases,
        }
