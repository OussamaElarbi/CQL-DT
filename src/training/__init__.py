"""
Factored CQL training and validation (Spec S7, revised by S7a).

Modules: networks (T1), losses (T2, T3, T5), sampler (T6, S7a),
behaviour_policy (V4, kNN since S7a), evaluation (V1-V9, Ionides
truncation since S7a), run_logging (Part 8), trainer (Part 7), run_plan
(Part 9). Decisions: claude/s7_training_evaluation_decisions.md.
"""

from src.training.run_logging import load_train_config, rebuild_runs_index

__all__ = ["load_train_config", "rebuild_runs_index"]
