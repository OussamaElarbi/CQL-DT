"""
Factored Q-network for CQL (Spec S7 Part 2; T1).

An MLP state_size -> hidden_sizes (ReLU) -> number_of_drugs x
number_of_levels, giving one output row of number_of_levels values per
drug: [batch, 8, 4]. The behaviour policy is a kNN estimate
(behaviour_policy.py, S7a), not a network.
"""

from __future__ import annotations

import torch
from torch import nn


def _multilayer_perceptron(state_size: int, hidden_sizes: list[int], output_size: int) -> nn.Sequential:
    """Linear -> ReLU for each hidden size, then a final Linear to output_size."""
    layers: list[nn.Module] = []
    input_size = state_size
    for hidden_size in hidden_sizes:
        layers += [nn.Linear(input_size, hidden_size), nn.ReLU()]
        input_size = hidden_size
    layers.append(nn.Linear(input_size, output_size))
    return nn.Sequential(*layers)


class FactoredQNetwork(nn.Module):
    """
    Factored Q-network (T1): one Q-head per drug; the value of a full
    decision is the sum of the 8 head values (Tang et al. 2022).

    forward(state) returns q_values [batch, number_of_drugs, number_of_levels]:
    q_values[n, drug, level] is the head value of giving that level of that
    drug. Q(s, a) = sum over drugs of q_values[n, drug, a_drug].
    """

    def __init__(self, state_size: int, hidden_sizes: list[int], number_of_drugs: int, number_of_levels: int):
        super().__init__()
        self.number_of_drugs = number_of_drugs
        self.number_of_levels = number_of_levels
        self.body = _multilayer_perceptron(state_size, hidden_sizes, number_of_drugs * number_of_levels)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.body(state).view(-1, self.number_of_drugs, self.number_of_levels)

