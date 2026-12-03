"""Symmetric molecular graph matching with directed message passing."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch_geometric.utils import to_dense_batch

from .chemistry import ATOM_FEATURE_DIM, BOND_FEATURE_DIM


class DirectedMessagePassingEncoder(nn.Module):
    def __init__(self, atom_dim=ATOM_FEATURE_DIM, bond_dim=BOND_FEATURE_DIM,
                 hidden_dim=128, depth=3, dropout=0.10):
        super().__init__()
        if depth < 1:
            raise ValueError("D-MPNN depth must be at least 1")
        self.hidden_dim, self.depth = int(hidden_dim), int(depth)
        self.edge_input = nn.Linear(atom_dim + bond_dim, hidden_dim)
        self.edge_update = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.atom_output = nn.Linear(atom_dim + hidden_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, graph):
        x, edge_index, edge_attr = graph.x, graph.edge_index, graph.edge_attr
        source, destination = edge_index
        if edge_index.size(1):
            initial = self.activation(self.edge_input(torch.cat([x[source], edge_attr], dim=-1)))
            message = initial
            for _ in range(self.depth - 1):
                incoming = message.new_zeros((x.size(0), self.hidden_dim))
                incoming.index_add_(0, destination, message)
                excluding_reverse = incoming[source] - message[graph.rev_edge_index]
                message = self.layer_norm(self.dropout(
                    self.activation(initial + self.edge_update(excluding_reverse))))
            atom_messages = message.new_zeros((x.size(0), self.hidden_dim))
            atom_messages.index_add_(0, destination, message)
        else:
            atom_messages = x.new_zeros((x.size(0), self.hidden_dim))
        hidden = self.activation(self.atom_output(torch.cat([x, atom_messages], dim=-1)))
        return self.layer_norm(self.dropout(hidden)), graph.batch


def _masked_mean(values, mask):
    weights = mask.unsqueeze(-1).to(values.dtype)
    return (values * weights).sum(1) / weights.sum(1).clamp_min(1.0)


class GraphMatchDMPNN(nn.Module):
    def __init__(self, hidden_dim=128, depth=3, dropout=0.10,
                 head_hidden_dim=128, residual_attention=True):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.residual_attention = bool(residual_attention)
        self.encoder = DirectedMessagePassingEncoder(hidden_dim=hidden_dim, depth=depth, dropout=dropout)
        self.attention_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        if residual_attention:
            nn.init.zeros_(self.attention_projection.weight)
        self.local_match = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.LayerNorm(hidden_dim))
        second = max(32, head_hidden_dim // 2)
        self.head = nn.Sequential(nn.Linear(hidden_dim * 6, head_hidden_dim), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(head_hidden_dim, second),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(second, 1))

    def _compare(self, atom_a, mask_a, atom_b, mask_b, details=False):
        projected_a, projected_b = self.attention_projection(atom_a), self.attention_projection(atom_b)
        if self.residual_attention:
            projected_a, projected_b = atom_a + projected_a, atom_b + projected_b
        scores = torch.matmul(projected_a, projected_b.transpose(1, 2)) / math.sqrt(self.hidden_dim)
        valid = mask_a.unsqueeze(2) & mask_b.unsqueeze(1)
        minimum = torch.finfo(scores.dtype).min
        attention_ab = torch.softmax(scores.masked_fill(~mask_b.unsqueeze(1), minimum), -1) * valid.to(scores.dtype)
        attention_ba = torch.softmax(scores.transpose(1, 2).masked_fill(~mask_a.unsqueeze(1), minimum), -1) * valid.transpose(1, 2).to(scores.dtype)
        context_a = torch.matmul(attention_ab, atom_b)
        context_b = torch.matmul(attention_ba, atom_a)
        match_a = self.local_match(torch.cat([atom_a, context_a, abs(atom_a-context_a), atom_a*context_a], -1))
        match_b = self.local_match(torch.cat([atom_b, context_b, abs(atom_b-context_b), atom_b*context_b], -1))
        global_a, global_b = _masked_mean(atom_a, mask_a), _masked_mean(atom_b, mask_b)
        matched_a, matched_b = _masked_mean(match_a, mask_a), _masked_mean(match_b, mask_b)
        representation = torch.cat([global_a+global_b, abs(global_a-global_b), global_a*global_b,
                                    matched_a+matched_b, abs(matched_a-matched_b), matched_a*matched_b], -1)
        return representation, ({"attention_ab": attention_ab, "attention_ba": attention_ba,
                                 "alignment_scores": scores} if details else None)

    def forward(self, graph_a, graph_b, return_attention=False):
        node_a, batch_a = self.encoder(graph_a)
        node_b, batch_b = self.encoder(graph_b)
        dense_a, mask_a = to_dense_batch(node_a, batch_a)
        dense_b, mask_b = to_dense_batch(node_b, batch_b)
        representation, details = self._compare(dense_a, mask_a, dense_b, mask_b, return_attention)
        logits = self.head(representation).squeeze(-1)
        if not return_attention:
            return logits
        return logits, {**details, "mask_a": mask_a, "mask_b": mask_b}

