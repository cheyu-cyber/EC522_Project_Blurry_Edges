import math
from typing import cast

import torch
import torch.nn as nn


class GraphBlock(nn.Module):
    """Graph neural network block with message passing and feed-forward refinement."""

    def __init__(self, d_model, dim_feedforward, dropout=0.1, layer_norm_eps=1e-5, bias=True):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.activation = nn.GELU()

        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward, bias=bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model, bias=bias),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)

    def forward(self, x, norm_adj):
        # Graph message passing step (symmetric normalisation)
        aggregated = torch.einsum('ij,bjd->bid', norm_adj, x)
        aggregated = self.dropout(self.activation(self.proj(aggregated)))
        x = self.norm1(x + aggregated)

        # Feed-forward refinement
        feedforward = self.ff(x)
        x = self.norm2(x + feedforward)
        return x


class GlobalStageGNN(nn.Module):
    """
    GNN-based global stage with the same interface as the Transformer variant.
    Operates on patch features arranged on a regular grid and performs
    message passing between neighbouring patches to estimate global parameters.
    """

    def __init__(
        self,
        max_len=64,
        stride=2,
        in_parameter_size=38,
        out_parameter_size=12,
        d_model=128,
        nhead=8,  # Unused but kept for interface compatibility.
        num_encoder_layers=8,
        dim_feedforward=256,
        layer_norm_eps=1e-5,
        batch_first=True,
        bias=True,
        device=None,
    ):
        super().__init__()
        if not batch_first:
            raise ValueError('batch_first must remain True to keep I/O identical to the original implementation.')

        self.grid_size = max_len
        self.max_nodes = max_len * max_len
        self.stride = stride
        self.d_model = d_model
        self.in_src_projection = nn.Linear(in_parameter_size, d_model)
        self.node_pos_embedding = nn.Parameter(torch.zeros(self.max_nodes, d_model))
        nn.init.trunc_normal_(self.node_pos_embedding, std=0.02)

        self.blocks = nn.ModuleList(
            [
                GraphBlock(
                    d_model=d_model,
                    dim_feedforward=dim_feedforward,
                    dropout=0.1,
                    layer_norm_eps=layer_norm_eps,
                    bias=bias,
                )
                for _ in range(num_encoder_layers)
            ]
        )
        self.generator = nn.Linear(d_model, out_parameter_size, bias=bias)

        adjacency = self._build_grid_adjacency()
        self.register_buffer('_base_adjacency', adjacency)
        self._cached_norm_adj = {}

    def _build_grid_adjacency(self):
        adjacency = torch.zeros((self.max_nodes, self.max_nodes))
        grid = self.grid_size
        # 4-neighbour grid connectivity on a flattened grid_size x grid_size lattice
        for row in range(grid):
            for col in range(grid):
                idx = row * grid + col
                neighbours = [
                    (row - 1, col),
                    (row + 1, col),
                    (row, col - 1),
                    (row, col + 1),
                ]
                for n_row, n_col in neighbours:
                    if 0 <= n_row < grid and 0 <= n_col < grid:
                        n_idx = n_row * grid + n_col
                        adjacency[idx, n_idx] = 1.0
        return adjacency

    def _normalised_adjacency(self, seq_len, device):
        cached = self._cached_norm_adj.get(seq_len)
        if cached is not None and cached.device == device:
            return cached

        base_adj = cast(torch.Tensor, self._base_adjacency)
        adj = base_adj[:seq_len, :seq_len]
        eye = torch.eye(seq_len, device=adj.device)
        adj = (adj + eye).to(device)
        degrees = adj.sum(dim=-1)
        inv_sqrt = torch.pow(degrees.clamp(min=1e-6), -0.5)
        norm_adj = inv_sqrt.unsqueeze(1) * adj * inv_sqrt.unsqueeze(0)
        self._cached_norm_adj[seq_len] = norm_adj
        return norm_adj

    def forward(self, src):
        if src.dim() != 3:
            raise ValueError('src must have shape (batch, seq_len, in_parameter_size)')
        seq_len = src.size(1)
        if seq_len > self.max_nodes:
            raise ValueError(f'seq_len={seq_len} exceeds configured max nodes={self.max_nodes}')

        src_emb = self.in_src_projection(src)
        pos = self.node_pos_embedding[:seq_len].unsqueeze(0)
        src_emb = src_emb + pos

        norm_adj = self._normalised_adjacency(seq_len, src.device)
        x = src_emb
        for block in self.blocks:
            x = block(x, norm_adj)

        outs = self.generator(x)
        return outs
