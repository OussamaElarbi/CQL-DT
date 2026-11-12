"""
Transition entry point (Spec S6 v2): builds and checks the offline
transition dataset of every configured split, then writes
<output_dir>/<split>.npz and <output_dir>/transitions_meta.json.

Config is loaded from configs/transitions.yaml (and its preprocess_config).
Paths resolve from the project root (D39). Reads the Option 2 reward build
only (D35). Run after scripts/build_rewards.py with:

    python -m scripts.build_transitions
"""

import json

import numpy as np

from src.transitions import (
    build_transitions,
    check_transitions,
    load_config,
    load_rewards,
    load_split,
    project_path,
    save_meta,
    save_transitions,
    split_summary,
)

if __name__ == "__main__":
    cfg = load_config("configs/transitions.yaml")
    feature_cols = json.loads(project_path(cfg['feature_columns']).read_text())
    rewards, rewards_meta = load_rewards(cfg)

    tier1_settings = rewards_meta['tier1']
    print(f"Rewards ({cfg['rewards_dir']}, built {rewards_meta['created_utc']}): "
          f"compliance_reward={tier1_settings['compliance_reward']} | scoring={tier1_settings['scoring']} | "
          f"enabled={','.join(tier1_settings['enabled'])} | "
          f"older_adult={','.join(rewards_meta['ages']['older_adult'])} | "
          f"a1c_high={','.join(rewards_meta['labs']['a1c_high'])} | "
          f"tier2 variants={','.join(rewards_meta['tier2']['variants'])} | "
          f"tier2 scale={rewards_meta['tier2'].get('scale')}")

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
          f"{'next_link_unreliable':>22}{'tier1_fires':>18}{'mean tier1':>12}{'mean tier2_main':>17}")
    for split, summary in summaries.items():
        fires_text = f"{summary['tier1_fires']:,} ({summary['tier1_fires'] / summary['n']:.1%})"
        tier2_main_mean = float(datasets[split]['tier2_main'].astype(np.float64).mean())
        print(f"{split:<6}{summary['n']:>8,}{summary['patients']:>10,}{summary['terminal']:>10,}"
              f"{summary['bootstrapped']:>10,}{summary['next_link_unreliable']:>22,}{fires_text:>18}"
              f"{summary['tier1_mean']:>12.4f}{tier2_main_mean:>17.4f}")

    first_split = datasets[cfg['splits'][0]]
    array_widths = {key: first_split[key].shape[1] for key in ("state", "action", "tier1_per_rule")}
    print(f"\nwidths: state {array_widths['state']}, action {array_widths['action']}, "
          f"tier1_per_rule {array_widths['tier1_per_rule']}")
    print(f"Transitions saved to {cfg['output_dir']}/{{{','.join(cfg['splits'])}}}.npz, meta to {meta_path}")
