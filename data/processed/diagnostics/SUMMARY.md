# Train diagnostics — 2026-10-28, seed 42

| ID | Question | Key result | Rule | Suggested decision |
|----|----------|------------|------|--------------------|
| D1 | Flat vs factored | n_distinct=553 (of 65536), K95=89, K99=294 | K99 ≤ ~200 → flat | Factored Q (one 4-way head per sub-action) |
| D1 | Support profile | n≥5: 193 / 98.0%, n≥10: 118 / 96.3%, n≥20: 87 / 94.9%, n≥50: 56 / 91.6% (actions / coverage) | descriptive | Support filtering is handled by the behavioural-deviation constraint (Eq. 3.47–3.48), not a count threshold |
| D2 | Sub-action dependence | max V = 0.081 (action_metformin × action_glyburide) | descriptive | Co-prescription association only; does not test outcome additivity, so it does not decide flat vs factored |
| D3 | Action imbalance | change share (Down+Up): metformin 1.4%, insulin 26.8%, repaglinide 0.2%, glimepiride 0.5%, glyburide 1.3%, glipizide 1.4%, rosiglitazone 0.2%, pioglitazone 0.3% | flag < 1% | Flag: action_repaglinide, action_glimepiride, action_rosiglitazone, action_pioglitazone |
| D4 | Stratify split | patients with any <30 train/val/test: 39.7%/39.3%/38.2% (train vs val z=0.38, p=0.707, train vs test z=1.27, p=0.205); encounter <30 share 19.4%/19.4%/19.1% (Δ 0.35 pp, descriptive) | patient-level two-proportion z-test: any p < 0.05 → stratify | No stratification; keep stratify: false |
| D5 | Sparse one-hot | all_zero: []; rare: ['prev_action_repaglinide__Down', 'diag_1__Unknown', 'prev_action_rosiglitazone__Down', 'prev_action_pioglitazone__Down', 'prev_action_repaglinide__Up', 'prev_action_rosiglitazone__Up', 'prev_action_glimepiride__Down'] | remove / review | Review (merge or document): prev_action_repaglinide__Down, diag_1__Unknown, prev_action_rosiglitazone__Down, prev_action_pioglitazone__Down, prev_action_repaglinide__Up, prev_action_rosiglitazone__Up, prev_action_glimepiride__Down |
| D6 | Horizon & buffer | sliding window (Eq. 3.37, H=3) = 22,464; unique Σ(T_i − 1) = 18,316 (thesis: 30,263) | sliding window matches Table 3.16? | Mismatch (-7,799): update Table 3.16 or the transition definition |
| D7 | Binary state flags | prevalence train/val/test: all_flags 1.07%/0.93%/0.97%; missing_data_flag 4.03%/4.24%/3.84%; regimen_change_flag 15.01%/14.85%/15.17% | descriptive | Flag prevalence per split, reported only |
| D8 | Aux columns | change {'No': 14528, 'Ch': 14138}; Σ is_first_visit = 10,350 (patients 10,350); aux in state: none | aux columns present, not in state | Check passed: yes |

The suggested decision is filled in mechanically from the rule. Confirm it; nothing is applied to the data, the config or the pipeline.
