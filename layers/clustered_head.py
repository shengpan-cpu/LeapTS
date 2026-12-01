from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .components import ClusteredNeuralCDEController
from .heads import HierarchicalAdaptiveHeadParallel


class ClusteredAdaptiveCDEHead(HierarchicalAdaptiveHeadParallel):
    """Schedule forecast segments with a CDE controller shared within each variable cluster."""

    def __init__(
        self,
        *args,
        num_clusters: int = 4,
        clustering_iters: int = 5,
        cde_activation: str = "gelu",
        cde_min_dt: float = 1e-3,
        cde_max_dt: float = 1.0,
        controller_hidden_dim: int | None = None,
        controller_layers: int = 2,
        length_tau: float = 0.5,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.num_clusters = max(1, int(num_clusters))
        self.clustering_iters = max(1, int(clustering_iters))
        self.length_tau = max(1e-3, float(length_tau))

        controller_input_dim = len(self.categories) + 2 + len(self.categories)
        self.controller_input_cde = nn.Linear(controller_input_dim, self.hidden_dim)
        self.neural_cde_controller = ClusteredNeuralCDEController(
            num_clusters=self.num_clusters,
            hidden_dim=self.hidden_dim,
            control_dim=self.hidden_dim,
            activation=cde_activation,
            controller_hidden_dim=controller_hidden_dim,
            num_layers=controller_layers,
        )
        self.cde_min_dt = float(cde_min_dt)
        self.cde_max_dt = float(cde_max_dt)
        self._fixed_cluster_assignments: torch.Tensor | None = None

    def set_fixed_cluster_assignments(self, assignments: torch.Tensor) -> None:
        if assignments.dim() != 1 or assignments.numel() != self.n_vars:
            raise ValueError(
                f"Expected cluster assignment tensor of shape ({self.n_vars},), "
                f"got {tuple(assignments.shape)}"
            )
        self._fixed_cluster_assignments = assignments.long()

    def has_fixed_clusters(self) -> bool:
        return self._fixed_cluster_assignments is not None

    def compute_initial_state(self, z: torch.Tensor) -> torch.Tensor:
        state, _ = self._encode_latent(z)
        return state

    def compute_cluster_assignments(self, features: torch.Tensor) -> torch.Tensor:
        return self._run_kmeans(features)

    def _encode_latent(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_vars, _, _ = z.shape
        flat = z.reshape(bsz, n_vars, -1)
        context_latent = self.context_norm(flat)
        context_latent = self.context_dropout(context_latent)
        state = torch.tanh(self.state_init(context_latent))
        state = self.state_norm(state)
        state = self.state_dropout(state)
        return state, context_latent

    def _cluster_variables(self, state: torch.Tensor) -> torch.Tensor:
        if self._fixed_cluster_assignments is None:
            raise RuntimeError(
                "Cluster assignments have not been initialized. "
                "Call set_fixed_cluster_assignments before using the clustered head."
            )
        return self._fixed_cluster_assignments.to(state.device)

    def _run_kmeans(self, features: torch.Tensor) -> torch.Tensor:
        if features.dim() == 2:
            features = features.unsqueeze(0)
        _, n_vars, hidden_dim = features.shape
        if n_vars != self.n_vars:
            raise ValueError(f"Expected {self.n_vars} variables, got {n_vars}.")
        var_features = features.detach().mean(dim=0)  # (n_vars, hidden_dim)
        if var_features.shape[0] == 0:
            raise ValueError("Cannot cluster empty feature tensor.")
        effective = var_features
        if var_features.shape[0] < self.num_clusters:
            repeats = (self.num_clusters + var_features.shape[0] - 1) // var_features.shape[0]
            effective = var_features.repeat(repeats, 1)
        idx = torch.linspace(0, effective.shape[0] - 1, steps=self.num_clusters, device=features.device)
        idx = idx.long()
        centroids = effective[idx].clone()
        assign = torch.zeros(n_vars, dtype=torch.long, device=features.device)
        for _ in range(self.clustering_iters):
            distances = torch.cdist(var_features, centroids, p=2)
            assign = distances.argmin(dim=-1)
            for cluster_id in range(self.num_clusters):
                mask = assign == cluster_id
                if mask.any():
                    centroids[cluster_id] = var_features[mask].mean(dim=0)
        return assign

    def forward(self, z: torch.Tensor, return_components: bool = False) -> torch.Tensor:  # type: ignore[override]
        bsz, n_vars, _, _ = z.shape
        if n_vars != self.n_vars:
            raise ValueError(f"Expected {self.n_vars} variables, got {n_vars}.")

        state, context_latent = self._encode_latent(z)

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

        cluster_assignments = self._cluster_variables(state)
        flat_clusters = cluster_assignments.unsqueeze(0).expand(bsz, -1).reshape(-1)

        category_history: list[torch.Tensor] = []
        length_history: list[torch.Tensor] = []

        index_template = torch.arange(
            self.target_window, device=z.device, dtype=torch.long
        ).view(1, 1, -1)
        index_template_f = index_template.to(state.dtype)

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
                flat_clusters,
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

            # Round the cursor advance and keep the continuous length for differentiable masks.
            lengths_int = lengths.round().clamp(min=0).long()
            length_history.append(lengths_int.detach().cpu())

            segments = torch.stack([head(state) for head in self.segment_heads], dim=2)
            segment_values = (probs.unsqueeze(-1) * segments).sum(dim=2)

            # Map full-horizon positions to segment offsets relative to the cursor.
            start = cursor.unsqueeze(-1)
            offsets = index_template - start
            offsets_f = offsets.to(lengths.dtype)

            tau = self.length_tau
            soft_end = torch.sigmoid((lengths.unsqueeze(-1) - offsets_f - 0.5) / tau)
            soft_within = soft_end * (offsets >= 0).to(soft_end.dtype)

            gather_idx = offsets.clamp(min=0).long().clamp(max=self.target_window - 1)
            gathered = torch.gather(segment_values, -1, gather_idx)
            updates = gathered * soft_within
            residuals = residuals + updates

            segment_mask = torch.sigmoid((lengths.unsqueeze(-1) - index_template_f - 0.5) / tau)
            segment_summary = segment_values * segment_mask
            summary_signal = torch.tanh(self.summary_to_controller(segment_summary))

            cursor = cursor + lengths_int

            progress = (lengths_int > 0) & active
            if not progress.any():
                break

            # Re-encode the updated context and inject the segment summary before the next CDE step.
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
            self._last_cluster_assignments = cluster_assignments.detach().cpu()
        else:
            self._last_category_history = None
            self._last_length_history = None
            self._last_cluster_assignments = None

        mix = torch.sigmoid(self.mix_gate)
        forecast = base_forecast + mix * residuals

        self._last_base_forecast = base_forecast.detach().cpu()  # type: ignore[attr-defined]
        self._last_residual = residuals.detach().cpu()  # type: ignore[attr-defined]

        if return_components:
            return forecast, base_forecast, residuals

        return forecast


__all__ = ["ClusteredAdaptiveCDEHead"]
