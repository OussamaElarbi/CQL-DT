# Train diagnostics — 2026-10-26, seed 42

| ID | Question | Key result | Rule | Suggested decision |
|----|----------|------------|------|--------------------|
| D1 | Flat vs factored | n_distinct=244 (of 1024), K95=37, K99=104 | K99 ≤ ~200 → flat | Flat joint action (Eqs. 3.20–3.23 as written) |
| D1 | Support profile | n≥5: 114 / 99.2%, n≥10: 77 / 98.3%, n≥20: 59 / 97.5%, n≥50: 39 / 95.5% (actions / coverage) | descriptive | Support filtering is handled by the behavioural-deviation constraint (Eq. 3.47–3.48), not a count threshold |
| D2 | Sub-action dependence | max V = 0.091 (action_metformin × action_sulfonylureas) | descriptive | Co-prescription association only; does not test outcome additivity, so it does not decide flat vs factored |
| D3 | Action imbalance | change share (Down+Up): metformin 1.5%, insulin 26.7%, repaglinide 0.2%, sulfonylureas 3.4%, thiazolidinediones 0.5% | flag < 1% | Flag: action_repaglinide, action_thiazolidinediones |
| D4 | Stratify split | patients with any <30 train/val/test: 39.4%/40.4%/39.0% (train vs val z=-0.88, p=0.380, train vs test z=0.28, p=0.777); encounter <30 share 19.3%/20.0%/19.4% (Δ 0.74 pp, descriptive) | patient-level two-proportion z-test: any p < 0.05 → stratify | No stratification; keep stratify: false |
| D5 | Sparse one-hot | all_zero: []; rare: ['prev_action_repaglinide__Down', 'diag_1__Unknown', 'prev_action_repaglinide__Up'] | remove / review | Review (merge or document): prev_action_repaglinide__Down, diag_1__Unknown, prev_action_repaglinide__Up |
| D6 | Horizon & buffer | sliding window (Eq. 3.37, H=3) = 22,367; unique Σ(T_i − 1) = 18,241 (thesis: 30,263) | sliding window matches Table 3.16? | Mismatch (-7,896): update Table 3.16 or the transition definition |
| D7 | Binary state flags | prevalence train/val/test: all_flags 1.03%/1.17%/1.11%; missing_data_flag 4.08%/4.10%/4.29%; regimen_change_flag 15.02%/15.46%/14.62% | descriptive | Flag prevalence per split, reported only |
| D8 | Aux columns | change {'No': 14566, 'Ch': 13966}; Σ is_first_visit = 10,291 (patients 10,291); aux in state: none | aux columns present, not in state | Check passed: yes |

The suggested decision is filled in mechanically from the rule. Confirm it; nothing is applied to the data, the config or the pipeline.
