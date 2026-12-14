"""Neural network architectures for Q(s, a) and pi(a | s) / V(s)."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn


def _ortho_init(layer: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    return layer


class CTPolicyBackbone(nn.Module):
    """Dual-branch ConvNet + MLP backbone fusing spatial CT maps and diagnostic stats."""

    def __init__(self, in_channels: int, stats_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            _ortho_init(nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2)),
            nn.ReLU(inplace=True),
            _ortho_init(nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(inplace=True),
            _ortho_init(nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(inplace=True),
            _ortho_init(nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            _ortho_init(nn.Linear(128 * 4 * 4, 256)),
            nn.ReLU(inplace=True),
        )
        self.stats_mlp = nn.Sequential(
            _ortho_init(nn.Linear(stats_dim, 64)),
            nn.ReLU(inplace=True),
            _ortho_init(nn.Linear(64, 64)),
            nn.ReLU(inplace=True),
        )
        self.fusion = nn.Sequential(
            _ortho_init(nn.Linear(256 + 64, hidden_dim)),
            nn.ReLU(inplace=True),
        )

    def forward(self, image: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        img_feat = self.cnn(image)
        stats_feat = self.stats_mlp(stats)
        return self.fusion(torch.cat([img_feat, stats_feat], dim=-1))


class QNetwork(nn.Module):
    """Standard or Dueling Q(s, a) network."""

    def __init__(
        self,
        in_channels: int,
        stats_dim: int,
        num_actions: int,
        dueling: bool = False,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.dueling = dueling
        self.backbone = CTPolicyBackbone(in_channels, stats_dim, hidden_dim=hidden_dim)

        if dueling:
            self.value_head = nn.Sequential(
                _ortho_init(nn.Linear(hidden_dim, 128)),
                nn.ReLU(inplace=True),
                _ortho_init(nn.Linear(128, 1), gain=1.0),
            )
            self.adv_head = nn.Sequential(
                _ortho_init(nn.Linear(hidden_dim, 128)),
                nn.ReLU(inplace=True),
                _ortho_init(nn.Linear(128, num_actions), gain=1.0),
            )
        else:
            self.q_head = nn.Sequential(
                _ortho_init(nn.Linear(hidden_dim, 128)),
                nn.ReLU(inplace=True),
                _ortho_init(nn.Linear(128, num_actions), gain=1.0),
            )

    def forward(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        feat = self.backbone(obs["image"], obs["stats"])
        if not self.dueling:
            return self.q_head(feat)
        val = self.value_head(feat)
        adv = self.adv_head(feat)
        return val + adv - adv.mean(dim=-1, keepdim=True)


class ActorCriticNetwork(nn.Module):
    """PPO Actor-Critic sharing the multimodal CT feature backbone."""

    def __init__(
        self,
        in_channels: int,
        stats_dim: int,
        num_actions: int,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.backbone = CTPolicyBackbone(in_channels, stats_dim, hidden_dim=hidden_dim)
        self.actor = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim, 128)),
            nn.ReLU(inplace=True),
            _ortho_init(nn.Linear(128, num_actions), gain=0.01),
        )
        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim, 128)),
            nn.ReLU(inplace=True),
            _ortho_init(nn.Linear(128, 1), gain=1.0),
        )

    def forward(self, obs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(obs["image"], obs["stats"])
        return self.actor(feat), self.critic(feat).squeeze(-1)

    def get_action_and_value(
        self,
        obs: Dict[str, torch.Tensor],
        action: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    def get_value(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        _, value = self.forward(obs)
        return value


class SpatialActorCriticNetwork(nn.Module):
    """
    Convolutional Actor-Critic over a 4x4 patch grid with per-patch diagnostic stats.

    Produces (B, 16, num_actions) logits and (B, 4, 4) localized value predictions.
    """

    def __init__(
        self,
        in_channels: int = 7,
        stats_channels: int = 10,
        num_actions: int = 13,
        grid_size: int = 4,
        hidden_ch: int = 160,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_patches = grid_size * grid_size
        self.num_actions = num_actions

        conv4_stride = 1 if grid_size > 8 else 2
        self.img_encoder = nn.Sequential(
            _ortho_init(nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2)),
            nn.ReLU(inplace=True),
            _ortho_init(nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(inplace=True),
            _ortho_init(nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(inplace=True),
            _ortho_init(nn.Conv2d(128, 128, kernel_size=3, stride=conv4_stride, padding=1)),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((grid_size, grid_size)),
        )
        self.stats_encoder = nn.Sequential(
            _ortho_init(nn.Conv2d(stats_channels, 32, kernel_size=1)),
            nn.ReLU(inplace=True),
            _ortho_init(nn.Conv2d(32, 32, kernel_size=1)),
            nn.ReLU(inplace=True),
        )
        self.spatial_mix = nn.Sequential(
            _ortho_init(nn.Conv2d(128 + 32, hidden_ch, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
            _ortho_init(nn.Conv2d(hidden_ch, hidden_ch, kernel_size=1)),
            nn.ReLU(inplace=True),
        )
        self.actor_head = _ortho_init(nn.Conv2d(hidden_ch, num_actions, kernel_size=1), gain=0.01)
        self.critic_head = _ortho_init(nn.Conv2d(hidden_ch, 1, kernel_size=1), gain=1.0)

    def forward(
        self, obs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        img_f = self.img_encoder(obs["image"])
        stat_f = self.stats_encoder(obs["patch_stats"])
        fused = self.spatial_mix(torch.cat([img_f, stat_f], dim=1))  # (B, H, 4, 4)

        logits_map = self.actor_head(fused)  # (B, A, 4, 4)
        logits = logits_map.permute(0, 2, 3, 1).reshape(-1, self.num_patches, self.num_actions)
        if "action_mask" in obs:
            mask = obs["action_mask"].bool()
            logits = logits.masked_fill(~mask, -1e9)

        values = self.critic_head(fused).squeeze(1)  # (B, 4, 4)
        return logits, values

    def get_action_and_value(
        self,
        obs: Dict[str, torch.Tensor],
        action: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, values = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()  # (B, 16)
        log_prob = dist.log_prob(action).view(-1, self.grid_size, self.grid_size)
        entropy = dist.entropy().view(-1, self.grid_size, self.grid_size)
        return action, log_prob, entropy, values

    def get_value(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        _, values = self.forward(obs)
        return values
