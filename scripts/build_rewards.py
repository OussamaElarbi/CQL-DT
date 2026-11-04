"""
Reward entry point: builds the Tier-1 and Tier-2 rewards from the Phase 3
cohort and writes <output_dir>/rewards.csv and <output_dir>/rewards_summary.md.

Config is loaded from configs/reward.yaml (and its preprocess_config).
Run after scripts/preprocess.py with: python -m scripts.build_rewards
"""

from pathlib import Path

import pandas as pd
import yaml

from src.rewards import build_rewards, check_rewards, summarise_rewards

SPLITS = ["train", "val", "test"]


if __name__ == "__main__":
    with open("configs/reward.yaml") as f:
        reward_cfg = yaml.safe_load(f)
    with open(reward_cfg['preprocess_config']) as f:
        preprocess_cfg = yaml.safe_load(f)

    # keep_default_na=False so "None" (lab not measured) stays a string, as in the EDA
    cohort = pd.read_csv(reward_cfg['input_path'], keep_default_na=False, na_values=[''],
                         low_memory=False)

    rewards = build_rewards(cohort, reward_cfg, preprocess_cfg)
    check_rewards(rewards, cohort, reward_cfg)

    processed_dir = Path(preprocess_cfg['processed_dir'])
    split_ids = {name: set(pd.read_csv(processed_dir / name / f"{name}_patients.csv")['patient_nbr'])
                 for name in SPLITS}
    summary = summarise_rewards(rewards, cohort, split_ids)

    out_dir = Path(reward_cfg['output_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    rewards.to_csv(out_dir / "rewards.csv", index=False)
    (out_dir / "rewards_summary.md").write_text(summary)
    print(summary)
    print(f"Rewards saved to {out_dir / 'rewards.csv'} ({len(rewards)} rows)")
