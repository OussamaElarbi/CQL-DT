"""
Transition entry point (Spec S6 v2): builds and checks the offline
transition dataset of every configured split, then writes
<output_dir>/<split>.npz and <output_dir>/transitions_meta.json.

Config is loaded from configs/transitions.yaml (and its preprocess_config).
Reads the Option 2 reward build only (D35). Run after scripts/build_rewards.py
with:

    python -m scripts.build_transitions
"""

import json
from pathlib import Path

import numpy as np

from src.transitions import (
    build_transitions,
    check_transitions,
    load_config,
    load_rewards,
    load_split,
    save_meta,
    save_transitions,
    split_summary,
)

if __name__ == "__main__":
    cfg = load_config("configs/transitions.yaml")
    feature_cols = json.loads(Path(cfg['feature_columns']).read_text())
    rewards, rewards_meta = load_rewards(cfg)

    t1 = rewards_meta['tier1']
    print(f"Rewards ({cfg['rewards_dir']}, built {rewards_meta['created_utc']}): "
          f"compliance_reward={t1['compliance_reward']} | scoring={t1['scoring']} | "
          f"enabled={','.join(t1['enabled'])} | older_adult={','.join(rewards_meta['ages']['older_adult'])} | "
          f"a1c_high={','.join(rewards_meta['labs']['a1c_high'])} | "
          f"tier2 variants={','.join(rewards_meta['tier2']['variants'])}")

    # build and check every split before writing anything
    datasets = {}
    for split in cfg['splits']:
        df = load_split(split, rewards, cfg)
        data = build_transitions(df, feature_cols, cfg)
        check_transitions(data, df, cfg)
        datasets[split] = data
        print(f"{split}: checks 1-11 passed")

    summaries = {}
    for split, data in datasets.items():
        save_transitions(data, split, cfg)
        summaries[split] = split_summary(data)
    meta_path = save_meta(summaries, feature_cols, rewards_meta, cfg)

    print(f"\n{'split':<6}{'N':>8}{'patients':>10}{'terminal':>10}{'bootstr.':>10}"
          f"{'link_next':>11}{'tier1_fires':>18}{'mean tier1':>12}{'mean tier2_main':>17}")
    for split, s in summaries.items():
        fires = f"{s['tier1_fires']:,} ({s['tier1_fires'] / s['n']:.1%})"
        tier2 = float(datasets[split]['tier2_main'].astype(np.float64).mean())
        print(f"{split:<6}{s['n']:>8,}{s['patients']:>10,}{s['terminal']:>10,}{s['bootstrapped']:>10,}"
              f"{s['link_flag_next']:>11,}{fires:>18}{s['tier1_mean']:>12.4f}{tier2:>17.4f}")

    shapes = {k: datasets[cfg['splits'][0]][k].shape[1] for k in ("state", "action", "tier1_per_rule")}
    print(f"\nwidths: state {shapes['state']}, action {shapes['action']}, tier1_per_rule {shapes['tier1_per_rule']}")
    print(f"Transitions saved to {cfg['output_dir']}/{{{','.join(cfg['splits'])}}}.npz, meta to {meta_path}")
