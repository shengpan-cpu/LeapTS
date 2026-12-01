from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from layers.clustered_head import ClusteredAdaptiveCDEHead
from layers.components import RevIN


class LeapTSModel(nn.Module):
    """Prepare look-back windows and forecast with the clustered scheduling head."""

    def __init__(
        self,
        n_vars: int,
        seq_len: int,
        pred_len: int,
        hidden_dim: int = 256,
        controller_hidden_dim: Optional[int] = None,
        controller_layers: int = 2,
        head_mlp_layers: int = 2,
        pos_encoding: bool = True,
        head_dropout: float = 0.1,
        temperature: float = 1.0,
        input_dropout: float = 0.0,
        time_feat_dim: Optional[int] = None,
        length_tau: float = 0.5,
        revin: bool = False,
        revin_affine: bool = True,
        revin_subtract_last: bool = False,
        cde_activation: str = "gelu",
        cde_min_dt: float = 1e-3,
        cde_max_dt: float = 1.0,
        num_clusters: int = 4,
        clustering_iters: int = 5,
    ) -> None:
        super().__init__()
        self.n_vars = int(n_vars)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.revin_enabled = bool(revin)
        self.use_pos_encoding = bool(pos_encoding)
        self.time_feat_dim = int(time_feat_dim) if time_feat_dim else 0

        if self.revin_enabled:
            self.revin_layer = RevIN(self.n_vars, affine=revin_affine, subtract_last=revin_subtract_last)
        else:
            self.revin_layer = None

        self.input_dropout = nn.Dropout(input_dropout)
        if self.time_feat_dim > 0:
            self.time_feat_proj = nn.Linear(self.time_feat_dim, self.n_vars)
        else:
            self.time_feat_proj = None
        if self.use_pos_encoding:
            self.pos_encoding = nn.Parameter(torch.zeros(self.seq_len, self.n_vars))
            nn.init.trunc_normal_(self.pos_encoding, std=0.02)
        else:
            self.register_parameter("pos_encoding", None)

        self.head = ClusteredAdaptiveCDEHead(
            n_vars=self.n_vars,
            nf=self.seq_len,
            target_window=self.pred_len,
            context_window=self.seq_len,
            hidden_dim=hidden_dim,
            controller_hidden_dim=controller_hidden_dim,
            controller_layers=controller_layers,
            head_mlp_layers=head_mlp_layers,
            temperature=temperature,
            head_dropout=head_dropout,
            cde_activation=cde_activation,
            cde_min_dt=cde_min_dt,
            cde_max_dt=cde_max_dt,
            num_clusters=num_clusters,
            clustering_iters=clustering_iters,
            length_tau=length_tau,
        )

    def _prepare_head_input(
        self, context: torch.Tensor, time_feats: torch.Tensor | None
    ) -> torch.Tensor:
        if self.revin_layer is not None:
            context = self.revin_layer(context, "norm")

        if self.use_pos_encoding and self.pos_encoding is not None:
            context = context + self.pos_encoding
        if time_feats is not None:
            if self.time_feat_proj is None:
                raise ValueError("time_feats provided but time_feat_dim was not configured.")
            if time_feats.dim() != 3:
                raise ValueError(f"Expected 3D time feature tensor, got shape {tuple(time_feats.shape)}")
            if time_feats.shape[1] != self.seq_len:
                raise ValueError(
                    f"Expected time feature shape (*, {self.seq_len}, {self.time_feat_dim}), "
                    f"got {tuple(time_feats.shape)}"
                )
            if time_feats.shape[2] != self.time_feat_dim:
                raise ValueError(
                    f"Expected time feature dim {self.time_feat_dim}, got {time_feats.shape[2]}"
                )
            time_emb = self.time_feat_proj(time_feats.to(dtype=context.dtype, device=context.device))
            context = context + time_emb

        context = self.input_dropout(context)
        # The head takes one look-back vector per variable in [batch, variable, 1, time] order.
        features = context.permute(0, 2, 1)
        embedded = features.unsqueeze(-2)
        return embedded

    def forward(
        self,
        context: torch.Tensor,
        time_feats: torch.Tensor | None = None,
        return_components: bool = False,
    ):
        if context.dim() != 3:
            raise ValueError(f"Expected 3D tensor, got shape {tuple(context.shape)}")
        if context.shape[1] != self.seq_len or context.shape[2] != self.n_vars:
            raise ValueError(
                f"Expected shape (*, {self.seq_len}, {self.n_vars}), got {tuple(context.shape[1:])}"
            )

        embedded = self._prepare_head_input(context, time_feats)

        output = self.head(embedded, return_components=return_components)

        if return_components:
            forecast, base_forecast, residuals = output
            if self.revin_layer is not None:
                forecast = forecast.permute(0, 2, 1)
                base_forecast = base_forecast.permute(0, 2, 1)
                residuals = residuals.permute(0, 2, 1)
                forecast = self.revin_layer(forecast, "denorm")
                base_forecast = self.revin_layer(base_forecast, "denorm")
                residuals = self.revin_layer(residuals, "denorm")
                forecast = forecast.permute(0, 2, 1)
                base_forecast = base_forecast.permute(0, 2, 1)
                residuals = residuals.permute(0, 2, 1)
            return forecast, base_forecast, residuals
        else:
            if self.revin_layer is not None:
                output = output.permute(0, 2, 1)
                output = self.revin_layer(output, "denorm")
                output = output.permute(0, 2, 1)
            return output


__all__ = ["LeapTSModel"]
