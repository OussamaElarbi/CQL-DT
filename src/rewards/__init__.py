"""Reward module (Spec S5): Tier-1 guideline rules and Tier-2 readmission, built from the Phase 3 cohort."""

from src.rewards.build import build_rewards, check_rewards, summarise_rewards

__all__ = ["build_rewards", "check_rewards", "summarise_rewards"]
