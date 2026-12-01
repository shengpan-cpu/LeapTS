from __future__ import annotations

import torch
import torch.nn as nn


class RevIN(nn.Module):
    """Normalize each variable per input window and reverse the transform."""

    def __init__(self, num_features: int, eps=1e-5, affine=True, subtract_last=False):
        """
        :param num_features: the number of features or channels
        :param eps: a value added for numerical stability
        :param affine: if True, RevIN has learnable affine parameters
        """
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if self.affine:
            self._init_params()

    def forward(self, x, mode:str):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else: raise NotImplementedError
        return x

    def _init_params(self):
        # initialize RevIN params: (C,)
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim-1))
        if self.subtract_last:
            self.last = x[:,-1,:].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps*self.eps)
        x = x * self.stdev
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x


class NeuralCDEController(nn.Module):
    """Neural CDE block that couples control and time increments."""

    def __init__(
        self,
        hidden_dim: int,
        control_dim: int,
        activation: str = "gelu",
        controller_hidden_dim: int | None = None,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.control_dim = int(control_dim)
        self.controller_hidden_dim = int(controller_hidden_dim) if controller_hidden_dim else self.hidden_dim
        self.num_layers = max(1, int(num_layers))

        act = self._make_activation(activation)
        aug_dim = self.hidden_dim + self.control_dim

        def _build_field() -> nn.Sequential:
            layers = []
            depth = self.num_layers
            hidden_width = self.controller_hidden_dim
            if depth == 1:
                layers.append(nn.Linear(aug_dim, self.hidden_dim))
            else:
                layers.append(nn.Linear(aug_dim, hidden_width))
                layers.append(act)
                for _ in range(depth - 2):
                    layers.append(nn.Linear(hidden_width, hidden_width))
                    layers.append(act)
                layers.append(nn.Linear(hidden_width, self.hidden_dim))
            return nn.Sequential(*layers)

        self.vector_field = _build_field()
        self.time_field = _build_field()
        self.control_proj = nn.Linear(self.control_dim, self.hidden_dim)

    @staticmethod
    def _make_activation(name: str) -> nn.Module:
        name = name.lower()
        if name == "gelu":
            return nn.GELU()
        if name == "relu":
            return nn.ReLU()
        if name == "tanh":
            return nn.Tanh()
        raise ValueError(f"Unsupported activation '{name}'.")

    def forward(
        self,
        state: torch.Tensor,
        control: torch.Tensor,
        delta_control: torch.Tensor,
        delta_t: torch.Tensor,
        min_dt: float,
        max_dt: float,
    ) -> torch.Tensor:
        if delta_t.dim() == 1:
            delta_t = delta_t.unsqueeze(-1)
        delta_t = delta_t.to(state.dtype)
        delta_t = torch.clamp(delta_t, min=min_dt, max=max_dt)

        aug = torch.cat([state, control], dim=-1)
        vf = self.vector_field(aug)
        tf = self.time_field(aug)
        control_step = self.control_proj(delta_control.to(state.dtype))

        # Take one Euler-style step with separate control and time contributions.
        delta_h = vf * control_step + tf * delta_t
        return state + delta_h


class ClusteredNeuralCDEController(nn.Module):
    """Collection of Neural CDE controllers shared by variable clusters."""

    def __init__(
        self,
        num_clusters: int,
        hidden_dim: int,
        control_dim: int,
        activation: str = "gelu",
        controller_hidden_dim: int | None = None,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.num_clusters = max(1, int(num_clusters))
        self.controllers = nn.ModuleList(
            [
                NeuralCDEController(
                    hidden_dim=hidden_dim,
                    control_dim=control_dim,
                    activation=activation,
                    controller_hidden_dim=controller_hidden_dim,
                    num_layers=num_layers,
                )
                for _ in range(self.num_clusters)
            ]
        )

    def forward(
        self,
        state: torch.Tensor,
        control: torch.Tensor,
        delta_control: torch.Tensor,
        delta_t: torch.Tensor,
        min_dt: float,
        max_dt: float,
        cluster_assignments: torch.Tensor,
    ) -> torch.Tensor:
        if cluster_assignments.dim() != 1 or cluster_assignments.numel() != state.shape[0]:
            raise ValueError(
                "cluster_assignments must be 1D with same number of rows as state; "
                f"got {tuple(cluster_assignments.shape)} for state shape {tuple(state.shape)}"
            )
        updated = state.clone()
        for cluster_id, controller in enumerate(self.controllers):
            mask = cluster_assignments == cluster_id
            if not mask.any():
                continue
            mask_flat = mask.nonzero(as_tuple=False).squeeze(-1)
            next_state = controller(
                state[mask_flat],
                control[mask_flat],
                delta_control[mask_flat],
                delta_t[mask_flat],
                min_dt,
                max_dt,
            )
            updated[mask_flat] = next_state
        return updated


__all__ = ["RevIN", "NeuralCDEController", "ClusteredNeuralCDEController"]
