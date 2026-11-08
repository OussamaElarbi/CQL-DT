# Train diagnostics — 2026-11-08, seed 42

| ID | Question | Key result | Rule | Suggested decision |
|----|----------|------------|------|--------------------|
| D1 | Flat vs factored | n_distinct=555 (of 65536), K95=90, K99=290 | K99 ≤ ~200 → flat | Factored Q (one 4-way head per sub-action) |
| D1 | Support profile | n≥5: 186 / 98.0%, n≥10: 130 / 96.7%, n≥20: 89 / 95.0%, n≥50: 58 / 91.7% (actions / coverage) | descriptive | Support filtering is handled by the behavioural-deviation constraint (Eq. 3.47–3.48), not a count threshold |
| D2 | Sub-action dependence | max V = 0.075 (action_metformin × action_glyburide) | descriptive | Co-prescription association only; does not test outcome additivity, so it does not decide flat vs factored |
| D3 | Action imbalance | change share (Down+Up): metformin 1.5%, insulin 26.3%, repaglinide 0.2%, glimepiride 0.6%, glyburide 1.3%, glipizide 1.4%, rosiglitazone 0.2%, pioglitazone 0.3% | flag < 1% | Flag: action_repaglinide, action_glimepiride, action_rosiglitazone, action_pioglitazone |
| D4 | Stratify split | patients with any <30 train/val/test: 39.6%/40.6%/39.1% (train vs val z=-0.90, p=0.371, train vs test z=0.46, p=0.642); encounter <30 share 19.6%/19.8%/19.3% (Δ 0.50 pp, descriptive) | patient-level two-proportion z-test: any p < 0.05 → stratify | No stratification; keep stratify: false |
| D5 | Sparse one-hot | all_zero: []; rare: ['prev_action_repaglinide__Down', 'prev_action_rosiglitazone__Down', 'diag_1__Unknown', 'prev_action_pioglitazone__Down', 'prev_action_repaglinide__Up', 'prev_action_rosiglitazone__Up', 'prev_action_glimepiride__Down'] | remove / review | Review (merge or document): prev_action_repaglinide__Down, prev_action_rosiglitazone__Down, diag_1__Unknown, prev_action_pioglitazone__Down, prev_action_repaglinide__Up, prev_action_rosiglitazone__Up, prev_action_glimepiride__Down |
| D6 | Horizon & buffer | sliding window (Eq. 3.37, H=3) = 22,723; unique Σ(T_i − 1) = 18,629 (thesis: 30,263) | sliding window matches Table 3.16? | Mismatch (-7,540): update Table 3.16 or the transition definition |
| D7 | Binary state flags | prevalence train/val/test: all_flags 0.00%/0.00%/0.00%; missing_data_flag 5.04%/4.62%/5.10%; regimen_change_flag 13.92%/13.70%/13.40% | descriptive | Flag prevalence per split, reported only |
| D8 | Aux columns | change {'No': 14960, 'Ch': 14305}; Σ is_first_visit = 10,636 (patients 10,636); aux in state: none | aux columns present, not in state | Check passed: yes |
| R1 | How often does Tier-1 fire? | any rule ≠ 0: 7,483 (25.6% of 29,265); penalty 5,194, reward 2,928, both 639 | descriptive | Report in Chapter 3; supports L13 |
| R2 | Where could rules act? | any rule eligible 22,005 (75.2%), fired 7,483 (< 0: 5,194, > 0: 2,928); linked 13,080 (44.7%) | descriptive | "Fence vs signpost" figure |
| R3 | Which labs drive R07/R17? | A1C/glucose/either measured 14.3%/5.6%/19.8%; R07: A1C only 2,904, glucose only 786, both agree 26, CONFLICT 10; R17: A1C only 1,254, glucose only 817, both agree 5, CONFLICT 10; any drug given with a lab: 20.9% | descriptive | Report as a limitation (L08) |
| R4 | Do actions carry outcome signal? | no Up/Down 69.8%; V insulin 0.027 (max per drug), any change 0.024, joint regimen 0.064 vs floor 0.055 (excess 0.032); insulin Up vs other: RD +0.64 pp [-0.75, 2.02], RR 1.03 [0.96, 1.11]; any change vs none: RD +1.30 pp [0.30, 2.30], RR 1.07 [1.02, 1.12]; adjusted ΔAUC -0.0004, ΔR² +0.0012 | V < 0.1 (Cohen 1988, pre-2019) → "negligible association" | Negligible association: supports the non-inferiority framing |

The suggested decision is filled in mechanically from the rule. Confirm it; nothing is applied to the data, the config or the pipeline.
