"""PyTorch Actor-Critic MLP architecture for MultiDiscrete([3, 3, 2]) PPO."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from rl_training.numpy_actor import NumpyMLPActor


def _layer_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def _build_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    out_std: float,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev_dim = in_dim
    for h_dim in hidden_dims:
        layers.append(_layer_init(nn.Linear(prev_dim, h_dim), std=math.sqrt(2.0)))
        layers.append(nn.Tanh())
        prev_dim = h_dim
    layers.append(_layer_init(nn.Linear(prev_dim, out_dim), std=out_std))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Separate-trunk MLP Actor-Critic supporting MultiDiscrete action heads."""

    def __init__(
        self,
        obs_dim: int = 104,
        action_dims: Sequence[int] = (3, 3, 2),
        hidden_dims: Sequence[int] = (256, 256),
        fire_safety_mask: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dims = tuple(int(d) for d in action_dims)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.fire_safety_mask = bool(fire_safety_mask)
        total_logits = sum(self.action_dims)

        self.actor = _build_mlp(self.obs_dim, self.hidden_dims, total_logits, out_std=0.01)
        self.critic = _build_mlp(self.obs_dim, self.hidden_dims, 1, out_std=1.0)

    def forward_actor(self, obs: torch.Tensor) -> torch.Tensor:
        logits = self.actor(obs)
        if self.fire_safety_mask and obs.shape[-1] > 101:
            unsafe = obs[..., 101] < 0.5
            if torch.any(unsafe):
                logits = logits.clone()
                fire_idx = self.action_dims[0] + self.action_dims[1] + 1
                logits[..., fire_idx] = torch.where(
                    unsafe,
                    torch.full_like(logits[..., fire_idx], -10000.0),
                    logits[..., fire_idx],
                )
        return logits

    def forward_critic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward_critic(obs).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.forward_actor(obs)
        head_logits = torch.split(logits, self.action_dims, dim=-1)
        dists = [Categorical(logits=hl) for hl in head_logits]

        if action is None:
            if deterministic:
                action = torch.stack([torch.argmax(hl, dim=-1) for hl in head_logits], dim=-1)
            else:
                action = torch.stack([d.sample() for d in dists], dim=-1)

        log_prob = sum(d.log_prob(action[..., i]) for i, d in enumerate(dists))
        entropy = sum(d.entropy() for d in dists)
        value = self.forward_critic(obs).squeeze(-1)
        return action, log_prob, entropy, value

    def export_actor_numpy(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Extract actor Linear layer weights and biases as float32 NumPy arrays."""
        weights: list[np.ndarray] = []
        biases: list[np.ndarray] = []
        with torch.no_grad():
            for module in self.actor:
                if isinstance(module, nn.Linear):
                    weights.append(module.weight.detach().cpu().numpy().astype(np.float32, copy=True))
                    biases.append(module.bias.detach().cpu().numpy().astype(np.float32, copy=True))
        return weights, biases

    def export_actor_json_dict(
        self,
        name: str,
        use_bounce_raycast: bool = True,
        decimals: int = 6,
    ) -> dict[str, Any]:
        weights, biases = self.export_actor_numpy()
        actor = NumpyMLPActor.from_numpy_params(
            weights=weights,
            biases=biases,
            activation="tanh",
            obs_dim=self.obs_dim,
            action_dims=self.action_dims,
            use_bounce_raycast=use_bounce_raycast,
            fire_safety_mask=self.fire_safety_mask,
        )
        return actor.to_json_dict(name=name, decimals=decimals)
