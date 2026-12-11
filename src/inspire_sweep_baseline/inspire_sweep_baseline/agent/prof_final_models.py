"""Independent Prof Final models with separate actor/critic OBB encoders."""

from __future__ import annotations

import copy

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import HiddenState, MLP
from tensordict import TensorDict
from torch import nn


class ProfFinalObstacleEncoder(nn.Module):
    """Trainable 176D to 16D compression; masked coordinates never enter the MLP."""

    def __init__(self, hidden_dims=(128, 64, 32), embedding_dim=16, activation="relu", observation_slots=16):
        super().__init__()
        self.observation_slots = observation_slots
        self.mlp = MLP(11 * observation_slots, embedding_dim, hidden_dims, activation)

    def forward(self, obstacles: torch.Tensor) -> torch.Tensor:
        rows = obstacles.unflatten(-1, (self.observation_slots, 11))
        rows = torch.where(rows[..., :1] > 0.5, rows, torch.zeros_like(rows))
        return self.mlp(rows.flatten(start_dim=-2))


class ProfFinalModel(MLPModel):
    """Actor and Critic: policy108 (102/91/85 for ablations) + initial OBB176.

    Obstacle embeddings are recomputed from rollout observations during PPO,
    so each model's independent encoder participates in its own gradients.
    No task configuration or model class appears in the inheritance.
    """

    raw_observation_dim = 108
    obstacle_feature_dim = 11
    observation_groups = {'actor': ('policy', 'obstacles'), 'critic': ('policy', 'obstacles')}

    def __init__(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str,
        output_dim: int, hidden_dims=(256, 128, 64), activation="elu",
        obs_normalization=False, distribution_cfg=None, obstacle_group=None,
        encoder_hidden_dims=(128, 64, 32), embedding_dim=16, encoder_activation="relu",
        obstacle_observation_slots=16, raw_observation_dim=108,
    ):
        if obs_set not in ("actor", "critic"):
            raise ValueError("Prof Final observation set must be actor or critic")
        required_obstacle_group = self.observation_groups[obs_set][1]
        if obstacle_group is not None and obstacle_group != required_obstacle_group:
            raise ValueError(f"{obs_set} must use {required_obstacle_group}")
        if obstacle_observation_slots != 16 or embedding_dim != 16:
            raise ValueError("Prof Final requires 16 obstacle slots and a 16D embedding")
        if raw_observation_dim not in (108, 102, 91, 85):
            raise ValueError("Unsupported Prof-Final policy observation dimension")
        self.raw_observation_dim = raw_observation_dim
        self.obstacle_group = required_obstacle_group
        self.obstacle_observation_slots = obstacle_observation_slots
        self.embedding_dim = embedding_dim
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation,
            obs_normalization, distribution_cfg,
        )
        self.obstacle_encoder = ProfFinalObstacleEncoder(
            encoder_hidden_dims, embedding_dim, encoder_activation, obstacle_observation_slots,
        )

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        raw_group = self.observation_groups[obs_set][0]
        expected = [raw_group, self.obstacle_group]
        if obs_groups[obs_set] != expected:
            raise ValueError(f"{obs_set} observation groups must be {expected} in order")
        if obs[raw_group].ndim != 2 or obs[raw_group].shape[-1] != self.raw_observation_dim:
            raise ValueError(f"Prof Final requires {self.raw_observation_dim}D policy observations")
        obstacles = obs[self.obstacle_group]
        if obstacles.ndim != 2 or obstacles.shape[-1] != 176:
            raise ValueError("Prof Final requires 176D obstacle observations")
        direct = [name for name in expected if name != self.obstacle_group]
        return super()._get_obs_dim(obs, {obs_set: direct}, obs_set)

    def _get_latent_dim(self):
        return self.obs_dim + self.embedding_dim

    def get_latent(self, obs, masks: torch.Tensor | None = None, hidden_state: HiddenState = None):
        direct = super().get_latent(obs, masks, hidden_state)
        obstacles = self.obstacle_encoder(obs[self.obstacle_group])
        return torch.cat((direct, obstacles), dim=-1)

    def as_jit(self):
        return _ExportProfFinalModel(self)

    def as_onnx(self, verbose=False):
        return _ExportProfFinalModel(self, verbose=verbose)


class ProfFinalFlattenObstacleEncoder(nn.Module):
    """Preserve all 176 valid-slot values without trainable compression."""

    def forward(self, obstacles: torch.Tensor) -> torch.Tensor:
        rows = obstacles.unflatten(-1, (16, 11))
        rows = torch.where(rows[..., :1] > 0.5, rows, torch.zeros_like(rows))
        return rows.flatten(start_dim=-2)


class ProfFinalFlattenModel(ProfFinalModel):
    """V6 test-v1: direct108 + masked, flattened OBB176 = 284D head input."""

    def __init__(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str,
        output_dim: int, hidden_dims=(256, 128, 64), activation="elu",
        obs_normalization=False, distribution_cfg=None,
    ):
        if obs_set not in ("actor", "critic"):
            raise ValueError("Prof Final observation set must be actor or critic")
        self.obstacle_group = self.observation_groups[obs_set][1]
        self.obstacle_observation_slots = 16
        self.embedding_dim = 176
        # Reuse V6's observation validation, concatenation and export protocol.
        # Initialize the head at its actual input width; there is no encoder MLP.
        MLPModel.__init__(
            self, obs, obs_groups, obs_set, output_dim, hidden_dims, activation,
            obs_normalization, distribution_cfg,
        )
        self.obstacle_encoder = ProfFinalFlattenObstacleEncoder()


class _ExportProfFinalModel(nn.Module):
    """Export the configured policy inputs plus the 176D initial obstacle OBBs."""

    is_recurrent: bool = False

    def __init__(self, model, verbose=False):
        super().__init__()
        self.verbose = verbose
        self.direct_dim = model.obs_dim
        self.input_size = model.obs_dim + 11 * model.obstacle_observation_slots
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.obstacle_encoder = copy.deepcopy(model.obstacle_encoder)
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output = (
            model.distribution.as_deterministic_output_module()
            if model.distribution is not None else nn.Identity()
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        direct = self.obs_normalizer(obs[..., :self.direct_dim])
        obstacles = self.obstacle_encoder(obs[..., self.direct_dim:])
        return self.deterministic_output(self.mlp(torch.cat((direct, obstacles), dim=-1)))

    @torch.jit.export
    def reset(self) -> None:
        """Stateless RSL-RL export interface."""

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]
