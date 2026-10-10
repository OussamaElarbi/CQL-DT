# Train diagnostics — 2026-10-10, seed 42

| ID | Question | Key result | Rule | Suggested decision |
|----|----------|------------|------|--------------------|
| D1 | Flat vs factored | n_distinct=248 (of 1024), K95=36, K99=103 | K99 ≤ ~200 → flat | Flat joint action (Eqs. 3.20–3.23 as written) |
| D1 | Support profile | n≥5: 117 / 99.3%, n≥10: 83 / 98.5%, n≥20: 58 / 97.5%, n≥50: 38 / 95.4% (actions / coverage) | descriptive | Support filtering is handled by the behavioural-deviation constraint (Eq. 3.47–3.48), not a count threshold |
| D2 | Sub-action dependence | max V = 0.097 (action_metformin × action_sulfonylureas) | descriptive | Co-prescription association only; does not test outcome additivity, so it does not decide flat vs factored |
| D3 | Action imbalance | change share (Down+Up): metformin 1.5%, insulin 28.1%, repaglinide 0.2%, sulfonylureas 3.2%, thiazolidinediones 0.6% | flag < 1% | Flag: action_repaglinide, action_thiazolidinediones |
| D4 | Stratify split | patients with any <30 train/val/test: 39.5%/40.7%/41.4% (train vs val z=-1.05, p=0.295, train vs test z=-1.69, p=0.092); encounter <30 share 19.8%/19.9%/19.6% (Δ 0.36 pp, descriptive) | patient-level two-proportion z-test: any p < 0.05 → stratify | No stratification; keep stratify: false |
| D5 | Sparse one-hot | all_zero: []; rare: ['diag_1__Unknown', 'prev_action_repaglinide__Down', 'prev_action_repaglinide__Up', 'prev_action_thiazolidinediones__Down'] | remove / review | Review (merge or document): diag_1__Unknown, prev_action_repaglinide__Down, prev_action_repaglinide__Up, prev_action_thiazolidinediones__Down |
| D6 | Horizon & buffer | sliding window (Eq. 3.37, H=3) = 25,102; unique Σ(T_i − 1) = 20,351 (thesis: 30,263) | sliding window matches Table 3.16? | Mismatch (-5,161): update Table 3.16 or the transition definition |

The suggested decision is filled in mechanically from the rule. Confirm it; nothing is applied to the data, the config or the pipeline.
