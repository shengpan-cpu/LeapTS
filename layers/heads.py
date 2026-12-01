from __future__ import annotations

import math
from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .components import NeuralCDEController


def _build_mlp(input_dim: int, hidden_dim: int, output_dim: int, num_layers: int, dropout: float) -> nn.Sequential:
    layers: List[nn.Module] = []
    depth = max(1, int(num_layers))
    if depth == 1:
        layers.append(nn.Linear(input_dim, output_dim))
    else:
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.GELU())
        layers.append(nn.Dropout(dropout))
        for _ in range(depth - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)


def derive_segment_lengths(target_window: int, context_window: int, seasonal_cycle: Optional[int]) -> List[int]:
    if target_window <= 0:
        return [1, 1, 1]
    if target_window == 1:
        return [1, 1, 1]
    if target_window == 2:
        return [1, 1, 2]

    context_window = max(1, context_window)
    target_minus_one = max(1, target_window - 1)

    if seasonal_cycle and seasonal_cycle > 0:
        base = int(seasonal_cycle)
        while base > context_window and base > 1:
            base //= 2
        while base > target_window and base > 1:
            base //= 2
        base = max(1, base)

        short = max(1, min(base // 2, target_minus_one))
        mid = max(short + 1, min(base, target_minus_one))
        segments = [short, mid, target_window]
    else:
        base = max(1, min(context_window // 4, target_minus_one))
        short = max(1, base)
        mid = max(short + 1, min(context_window // 2, target_minus_one))
        if mid <= short:
            mid = min(target_minus_one, short + 1)
        segments = [short, mid, target_window]

    segments = [max(1, min(int(s), target_window)) for s in segments]
    segments[1] = max(min(target_minus_one, segments[1]), min(target_minus_one, segments[0] + 1))
    if segments[1] <= segments[0]:
        segments[1] = min(target_minus_one, segments[0] + 1)
    segments[2] = target_window

    if segments[1] > segments[2]:
        segments[1] = min(target_minus_one, segments[2] - 1)
    if segments[1] <= segments[0]:
        segments[1] = min(target_minus_one, segments[0] + 1)
    if segments[1] <= segments[0]:
        segments[1] = segments[0]

    return segments


class HierarchicalAdaptiveHead(nn.Module):
    """Define shared layers and segment length ranges for adaptive scheduling heads."""

    def __init__(
        self,
        n_vars: int,
        nf: int,
        target_window: int,
        context_window: int,
        hidden_dim: int = 256,
        head_mlp_layers: int = 2,
        temperature: float = 1.0,
        seasonal_cycle: Optional[int] = None,
        head_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.n_vars = n_vars
        self.nf = nf
        self.target_window = int(target_window)
        self.context_window = int(context_window)
        self.hidden_dim = int(hidden_dim)
        self.head_mlp_layers = max(1, int(head_mlp_layers))
        self.temperature = max(1e-3, float(temperature))
        self.categories = ["short", "mid", "long"]

        base_lengths = derive_segment_lengths(self.target_window, self.context_window, seasonal_cycle)
        self.max_lengths = [
            max(1, int(base_lengths[0])),
            max(1, int(base_lengths[1])),
            max(1, int(self.target_window)),
        ]
        self.min_lengths = [
            1,
            max(2, min(self.max_lengths[1], self.max_lengths[0] + 1)),
            max(3, min(self.max_lengths[2], max(self.max_lengths[1] + 1, self.max_lengths[2] // 2))),
        ]
        self.max_iterations = max(3, self.target_window // max(1, self.min_lengths[0]) + 3)

        self.state_init = nn.Linear(nf, self.hidden_dim)
        self.state_norm = nn.LayerNorm(self.hidden_dim)
        self.state_dropout = nn.Dropout(head_dropout)
        self.context_norm = nn.LayerNorm(nf)
        self.context_dropout = nn.Dropout(head_dropout)

        self.category_proj = nn.Linear(self.hidden_dim, len(self.categories))
        self.length_heads = nn.ModuleList([nn.Linear(self.hidden_dim, 1) for _ in self.categories])
        self.segment_heads = nn.ModuleList(
            [
                _build_mlp(
                    input_dim=self.hidden_dim,
                    hidden_dim=self.hidden_dim,
                    output_dim=self.target_window,
                    num_layers=self.head_mlp_layers,
                    dropout=head_dropout,
                )
                for _ in self.max_lengths
            ]
        )
        self.summary_proj = _build_mlp(
            input_dim=self.target_window,
            hidden_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
            num_layers=self.head_mlp_layers,
            dropout=head_dropout,
        )
        self.feedback_encoder = _build_mlp(
            input_dim=self.target_window,
            hidden_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
            num_layers=self.head_mlp_layers,
            dropout=head_dropout,
        )
        self.feedback_to_context = nn.Linear(self.hidden_dim, nf)
        self.summary_to_controller = nn.Linear(self.target_window, len(self.categories))
        self.base_forecast_head = nn.Linear(nf, self.target_window)
        self.mix_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, z: Tensor, return_components: bool = False) -> Tensor:
        raise NotImplementedError


class HierarchicalAdaptiveHeadParallel(HierarchicalAdaptiveHead):
    """Provide the base interface for heads that schedule variables in parallel."""

    def __init__(
        self,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class HierarchicalAdaptiveHeadNeuralCDE(HierarchicalAdaptiveHeadParallel):
    """Hierarchical head that evolves controller hidden state via a Neural CDE."""

    def __init__(
        self,
        *args,
        cde_activation: str = "gelu",
        cde_min_dt: float = 1e-3,
        cde_max_dt: float = 1.0,
        controller_hidden_dim: Optional[int] = None,
        controller_layers: int = 2,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        controller_input_dim = len(self.categories) + 2 + len(self.categories)
        self.controller_input_cde = nn.Linear(controller_input_dim, self.hidden_dim)
        self.neural_cde_controller = NeuralCDEController(
            hidden_dim=self.hidden_dim,
            control_dim=self.hidden_dim,
            activation=cde_activation,
            controller_hidden_dim=controller_hidden_dim,
            num_layers=controller_layers,
        )
        self.cde_min_dt = float(cde_min_dt)
        self.cde_max_dt = float(cde_max_dt)

    def forward(self, z: torch.Tensor, return_components: bool = False) -> torch.Tensor:  # type: ignore[override]
        bsz, n_vars, _, _ = z.shape
        if n_vars != self.n_vars:
            raise ValueError(f"Expected {self.n_vars} variables, got {n_vars}.")

        flat = z.reshape(bsz, n_vars, -1)
        context_latent = self.context_norm(flat)
        context_latent = self.context_dropout(context_latent)
        state = torch.tanh(self.state_init(context_latent))
        state = self.state_norm(state)
        state = self.state_dropout(state)

        base_forecast = self.base_forecast_head(context_latent)
        controller_hidden = state.reshape(-1, self.hidden_dim)
        prev_control_signal = torch.zeros_like(controller_hidden)

        residuals = z.new_zeros((bsz, n_vars, self.target_window))
        cursor = torch.zeros((bsz, n_vars), dtype=torch.long, device=z.device)

        last_category = torch.zeros(
            (bsz * n_vars, len(self.categories)), device=z.device, dtype=z.dtype
        )
        last_length = torch.zeros((bsz * n_vars, 1), device=z.device, dtype=z.dtype)
        last_summary = torch.zeros(
            (bsz * n_vars, len(self.categories)), device=z.device, dtype=z.dtype
        )

        category_history: list[torch.Tensor] = []
        length_history: list[torch.Tensor] = []

        index_template = torch.arange(
            self.target_window, device=z.device, dtype=torch.long
        ).view(1, 1, -1)

        state_dtype = state.dtype

        for _ in range(self.max_iterations):
            remain = self.target_window - cursor
            active = remain > 0
            if not active.any():
                break

            flat_active = active.view(-1)
            remain_ratio = (
                remain.float().clamp(min=0.0, max=float(self.target_window))
                / self.target_window
            ).view(-1, 1).to(state_dtype)
            dt_ratio = last_length.to(state_dtype)

            controller_input = torch.cat(
                [remain_ratio, last_length, last_category, last_summary], dim=-1
            )
            controller_signal = torch.tanh(self.controller_input_cde(controller_input))
            delta_signal = controller_signal - prev_control_signal

            next_hidden = self.neural_cde_controller(
                controller_hidden,
                controller_signal,
                delta_signal,
                dt_ratio,
                self.cde_min_dt,
                self.cde_max_dt,
            )
            controller_hidden = torch.where(
                flat_active.unsqueeze(-1), next_hidden, controller_hidden
            )
            prev_control_signal = torch.where(
                flat_active.unsqueeze(-1), controller_signal, prev_control_signal
            )

            state = controller_hidden.view(bsz, n_vars, self.hidden_dim)

            logits = self.category_proj(state)
            if self.training:
                probs = F.gumbel_softmax(
                    logits, tau=self.temperature, hard=True, dim=-1
                )
            else:
                idx = logits.argmax(dim=-1)
                probs = F.one_hot(idx, len(self.categories)).float()
            probs = probs * active.unsqueeze(-1)
            category_history.append(probs.detach().cpu())

            length_candidates = []
            for idx, length_head in enumerate(self.length_heads):
                raw = torch.sigmoid(length_head(state)).squeeze(-1)
                min_len = self.min_lengths[idx]
                max_len = self.max_lengths[idx]
                length_val = min_len + (max_len - min_len) * raw
                length_candidates.append(length_val)
            length_candidates = torch.stack(length_candidates, dim=-1)

            lengths = (probs * length_candidates).sum(dim=-1)
            lengths = torch.where(active, lengths.clamp(min=1.0), torch.zeros_like(lengths))

            remain_clamped = torch.where(
                active, remain.float().clamp(min=1.0), torch.zeros_like(remain.float())
            ).to(lengths.dtype)
            lengths = torch.minimum(lengths, remain_clamped)

            lengths_int = lengths.round().clamp(min=0).long()
            length_history.append(lengths_int.detach().cpu())

            segments = torch.stack([head(state) for head in self.segment_heads], dim=2)
            segment_values = (probs.unsqueeze(-1) * segments).sum(dim=2)

            start = cursor.unsqueeze(-1)
            length_expanded = lengths_int.unsqueeze(-1)
            offsets = index_template - start
            within = (offsets >= 0) & (offsets < length_expanded)

            gather_idx = offsets.clamp(min=0).long().clamp(max=self.target_window - 1)
            gathered = torch.gather(segment_values, -1, gather_idx)
            updates = torch.where(within, gathered, torch.zeros_like(gathered))
            residuals = residuals + updates

            segment_mask = index_template < length_expanded
            segment_summary = torch.where(
                segment_mask, segment_values, torch.zeros_like(segment_values)
            )
            summary_signal = torch.tanh(self.summary_to_controller(segment_summary))

            cursor = cursor + lengths_int

            progress = (lengths_int > 0) & active
            if not progress.any():
                break

            summary_hidden = torch.tanh(self.summary_proj(segment_summary))
            feedback_hidden = self.feedback_encoder(
                segment_summary.reshape(-1, self.target_window)
            )
            feedback_hidden = feedback_hidden.view(bsz, n_vars, self.hidden_dim)
            context_update = self.feedback_to_context(feedback_hidden).view(
                bsz, n_vars, -1
            )
            context_latent = self.context_norm(context_latent + context_update)
            context_latent = self.context_dropout(context_latent)
            state = torch.tanh(self.state_init(context_latent))
            state = self.state_norm(state)
            state = self.state_dropout(state)
            base_hidden = state.reshape(-1, self.hidden_dim)
            combined_hidden = base_hidden + summary_hidden.reshape(-1, self.hidden_dim)
            combined_hidden = combined_hidden.to(controller_hidden.dtype)
            controller_hidden = torch.where(
                progress.view(-1, 1), combined_hidden, controller_hidden
            )

            prev_last_category = last_category
            updated_category = probs.reshape(-1, len(self.categories)).to(prev_last_category.dtype)
            last_category = torch.where(
                progress.view(-1, 1), updated_category, prev_last_category
            )

            prev_last_length = last_length
            updated_length = (lengths / self.target_window).view(-1, 1).to(prev_last_length.dtype)
            last_length = torch.where(
                progress.view(-1, 1), updated_length, prev_last_length
            )
            prev_last_summary = last_summary
            updated_summary = summary_signal.reshape(-1, len(self.categories)).to(prev_last_summary.dtype)
            last_summary = torch.where(
                progress.view(-1, 1), updated_summary, prev_last_summary
            )

        if category_history:
            self._last_category_history = torch.stack(category_history, dim=0)
            self._last_length_history = torch.stack(length_history, dim=0)
        else:
            self._last_category_history = None
            self._last_length_history = None

        mix = torch.sigmoid(self.mix_gate)
        forecast = base_forecast + mix * residuals

        self._last_base_forecast = base_forecast.detach().cpu()  # type: ignore[attr-defined]
        self._last_residual = residuals.detach().cpu()  # type: ignore[attr-defined]

        if return_components:
            return forecast, base_forecast, residuals

        return forecast


__all__ = ["HierarchicalAdaptiveHeadNeuralCDE"]
