# -*- coding: utf-8 -*-
"""A tiny, trainable edge scorer for structured (PCSF-in-the-loop) training.

This repo's default "graph score" is rule-based and deterministic.
To train with a structured loss that depends on *subgraph selection*, we need
an edge scorer that outputs a differentiable score for each candidate triple.

The design here is intentionally lightweight:
- Feature vector comes directly from the current retrieval pipeline
  (score_graph, seed weight, edge weight, relation type, etc.).
- A small MLP outputs a logit; we convert it to a positive prize using softplus.

You can replace this model with a text encoder / GNN later; the structured loss
and PCSF selection code can stay unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


REL2IDX = {
    "ASSOC": 0,
    "CO_OCCUR": 1,
    "TOOL_SIM": 2,
    "FEAT_SIM": 3,
}


def triple_to_features(t: Dict) -> List[float]:
    """Convert a triple dict to a fixed-length numeric feature vector."""
    rel = str(t.get("rel", ""))
    onehot = [0.0, 0.0, 0.0, 0.0]
    if rel in REL2IDX:
        onehot[REL2IDX[rel]] = 1.0

    # basic numeric fields (already produced by graph_spread_and_rank)
    score_graph = float(t.get("score_graph", 0.0))
    seed_w = float(t.get("seed_w", 0.0))
    edge_w = float(t.get("edge_w", 0.0))
    base_tool_sc = float(t.get("base_tool_sc", 0.0))

    # log1p to reduce scale sensitivity
    score_graph = float(torch.log1p(torch.tensor(max(0.0, score_graph))).item())
    seed_w = float(torch.log1p(torch.tensor(max(0.0, seed_w))).item())
    edge_w = float(torch.log1p(torch.tensor(max(0.0, edge_w))).item())
    base_tool_sc = float(torch.log1p(torch.tensor(max(0.0, base_tool_sc))).item())

    return [score_graph, seed_w, edge_w, base_tool_sc] + onehot


class EdgeScorer(nn.Module):
    """A small MLP edge scorer."""

    def __init__(self, in_dim: int = 8, hid: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid, hid),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits (not prizes). Shape: [N,1]."""
        return self.net(x)

    @staticmethod
    def logits_to_prize(logits: torch.Tensor) -> torch.Tensor:
        """Convert logits to non-negative prizes."""
        return F.softplus(logits.squeeze(-1))
