"""Historical BSI fingerprint-sum baseline."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class HistoricalBSI(nn.Module):
    """MLP over ``Morgan(A) + Morgan(B)`` with the historical layer shape."""

    def __init__(
        self,
        fingerprint_bits: int = 1024,
        hidden_layers: Sequence[int] = (512, 256, 128, 64),
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        input_dim = int(fingerprint_bits)
        for hidden_dim in hidden_layers:
            layers.extend(
                [
                    nn.Linear(input_dim, int(hidden_dim)),
                    nn.ReLU(),
                    nn.Dropout(float(dropout)),
                ]
            )
            input_dim = int(hidden_dim)
        layers.append(nn.Linear(input_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, pair_fingerprint_sum: torch.Tensor) -> torch.Tensor:
        return self.network(pair_fingerprint_sum).squeeze(-1)
