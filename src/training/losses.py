"""
Training reward, TD target, TD loss and CQL penalty for factored CQL (Spec S7 Part 3; T2, T3, T5).

Shapes: B = batch size, 8 drugs, 4 levels. q_values are [B, 8, 4] per-drug
head values; Q(s, a) is the sum over drugs of the head value at the
doctor's level.

Total loss = td_loss + cql_alpha * cql_penalty_per_drug(...).sum().
sample_weights are 1 except in link variant S2 (link_loss_weight); done
flags are `done` except in variant S3 (done_cut_at_link). The target is
computed under torch.no_grad() from the target network (trainer).
"""

from __future__ import annotations

import torch


def training_reward(tier1, tier2_main, tier1_weight: float, tier1_scale: float):
    """T2: r = tier1_weight * tier1 / tier1_scale + (1 - tier1_weight) * tier2_main."""
    return tier1_weight * tier1 / tier1_scale + (1.0 - tier1_weight) * tier2_main


def q_of_doctor_action(q_values: torch.Tensor, doctor_levels: torch.Tensor) -> torch.Tensor:
    """q_values [B, 8, 4], doctor_levels [B, 8] int -> per-drug q of the doctor's level [B, 8]."""
    return q_values.gather(2, doctor_levels.long().unsqueeze(2)).squeeze(2)


def td_target(reward: torch.Tensor, next_q_values_target: torch.Tensor, done_flags: torch.Tensor,
              discount: float) -> torch.Tensor:
    """T3: y = r + discount * (1 - done) * sum over drugs of max over levels. No gradient."""
    best_next_value = next_q_values_target.max(dim=2).values.sum(dim=1)
    return reward + discount * (1.0 - done_flags) * best_next_value


def td_loss(q_doctor_per_drug: torch.Tensor, target_values: torch.Tensor,
            sample_weights: torch.Tensor) -> torch.Tensor:
    """Squared TD error of the full decision Q(s, a) = sum of the per-drug values; weighted mean."""
    q_full_decision = q_doctor_per_drug.sum(dim=1)
    squared_errors = (q_full_decision - target_values) ** 2
    return (sample_weights * squared_errors).sum() / sample_weights.sum()


def cql_penalty_per_drug(q_values: torch.Tensor, q_doctor_per_drug: torch.Tensor) -> torch.Tensor:
    """T5: for each drug, mean over the batch of logsumexp over levels minus the doctor's level -> [8]."""
    return (torch.logsumexp(q_values, dim=2) - q_doctor_per_drug).mean(dim=0)
