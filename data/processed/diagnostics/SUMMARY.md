# Train diagnostics — 2026-10-09, seed 42

| ID | Question | Key result | Rule | Suggested decision |
|----|----------|------------|------|--------------------|
| D1 | Flat vs factored | n_distinct=248 (of 1024), K95=36, K99=103 | K99 ≤ ~200 → flat | Flat joint action (Eqs. 3.20–3.23 as written) |
| D1 | Mask threshold n | coverage_ge_n: 5→0.993, 10→0.985, 20→0.975, 50→0.954 | min n with ≥0.98 | n = 5 |
| D2 | Sub-action dependence | max V = 0.097 (action_metformin × action_sulfonylureas); 0/10 pairs with V ≥ 0.1 | any V ≥ 0.1 → dependent | No pair dependent → additive factored Q is not contradicted |
| D3 | Action imbalance | change share (Down+Up): metformin 1.5%, insulin 28.1%, repaglinide 0.2%, sulfonylureas 3.2%, thiazolidinediones 0.6% | flag < 1% | Flag: action_repaglinide, action_thiazolidinediones |
| D4 | Stratify split | <30 share train/val/test: 19.8%/19.9%/19.6% (encounters), 39.5%/40.7%/41.4% (patients with any <30) | Δ < 1 pp (both levels) → no | Consider stratifying (Δ enc 0.36 pp, Δ patient 1.84 pp) |
| D5 | Sparse one-hot | all_zero: []; rare: ['admission_type_id__Other', 'admission_source_id__Other', 'diag_1__Unknown', 'prev_action_repaglinide__Down', 'prev_action_repaglinide__Up', 'prev_action_thiazolidinediones__Down'] | remove / review | Review (merge or document): admission_type_id__Other, admission_source_id__Other, diag_1__Unknown, prev_action_repaglinide__Down, prev_action_repaglinide__Up, prev_action_thiazolidinediones__Down |
| D6 | Horizon & buffer | n_transitions = 15,600 provisional (H_i - 1 per patient) (thesis: 30,263; uncapped Σ(T_i − 1) = 20,351) | match? | Mismatch (-14,663): update Table 3.16 or the transition definition |

The suggested decision is filled in mechanically from the rule. Confirm it; nothing is applied to the data, the config or the pipeline.
