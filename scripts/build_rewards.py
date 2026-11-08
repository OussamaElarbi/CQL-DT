"""
Reward entry point: builds the Tier-1 and Tier-2 rewards from the Phase 3
cohort and writes <output_dir>/rewards.csv and <output_dir>/rewards_summary.md.

Config is loaded from configs/reward.yaml (and its preprocess_config).
Run after scripts/preprocess.py with:

    python -m scripts.build_rewards                                   # main (YAML settings)
    python -m scripts.build_rewards --compliance-reward true \\
        --out-dir data/processed/rewards_option1                      # Option 1 (D26)

--compliance-reward overrides tier1.compliance_reward and --out-dir
overrides output_dir; both default to the YAML values.
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.rewards import build_rewards, check_rewards, summarise_rewards

SPLITS = ["train", "val", "test"]


def _bool(text: str) -> bool:
    """'true' / 'false' (any case) -> bool."""
    if text.lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError(f"expected true or false, got {text!r}")
    return text.lower() == "true"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Tier-1 and Tier-2 reward table.")
    parser.add_argument("--compliance-reward", type=_bool, default=None, metavar="{true,false}",
                        help="override tier1.compliance_reward (D26)")
    parser.add_argument("--out-dir", type=Path, default=None, metavar="PATH",
                        help="override output_dir")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open("configs/reward.yaml") as f:
        reward_cfg = yaml.safe_load(f)
    with open(reward_cfg['preprocess_config']) as f:
        preprocess_cfg = yaml.safe_load(f)
    if args.compliance_reward is not None:
        reward_cfg['tier1']['compliance_reward'] = args.compliance_reward
    if args.out_dir is not None:
        reward_cfg['output_dir'] = str(args.out_dir)

    t1 = reward_cfg['tier1']
    print(f"Settings: compliance_reward={t1['compliance_reward']} | weighting={t1['weighting']} | "
          f"a1c_high={reward_cfg['labs']['a1c_high']} | output_dir={reward_cfg['output_dir']}")

    # keep_default_na=False so "None" (lab not measured) stays a string, as in the EDA
    cohort = pd.read_csv(reward_cfg['input_path'], keep_default_na=False, na_values=[''],
                         low_memory=False)

    rewards = build_rewards(cohort, reward_cfg, preprocess_cfg)
    check_rewards(rewards, cohort, reward_cfg, preprocess_cfg)

    processed_dir = Path(preprocess_cfg['processed_dir'])
    split_ids = {name: set(pd.read_csv(processed_dir / name / f"{name}_patients.csv")['patient_nbr'])
                 for name in SPLITS}
    summary = summarise_rewards(rewards, cohort, split_ids, reward_cfg, preprocess_cfg)

    out_dir = Path(reward_cfg['output_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    rewards.to_csv(out_dir / "rewards.csv", index=False)
    (out_dir / "rewards_summary.md").write_text(summary)
    print(summary)
    print(f"Rewards saved to {out_dir / 'rewards.csv'} ({len(rewards)} rows)")
