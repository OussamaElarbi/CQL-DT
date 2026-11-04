# Reward summary (Spec S5)

Cohort: 41828 visits; splits from <processed_dir>/<split>/<split>_patients.csv.

|  | cohort | train | val | test |
|---|---|---|---|---|
| visits | 41828 | 29265 | 6293 | 6270 |
| patients | 15194 | 10636 | 2279 | 2279 |

## Tier-1 rules

`<rule> != 0` = visits with a non-zero rule total; `<rule>__<drug> = ±1` = drug-visits with that score. `drugs fire, total 0` = visits where two drugs of the rule score -1 and +1.

| rule | cohort | train | val | test |
|---|---|---|---|---|
| R07 != 0 | 797 | 532 | 142 | 123 |
| R07__insulin = +1 | 797 | 532 | 142 | 123 |
| R11 != 0 | 91 | 67 | 12 | 12 |
| R11__metformin = -1 | 91 | 67 | 12 | 12 |
| R12 != 0 | 912 | 609 | 146 | 157 |
| R12__rosiglitazone = -1 | 396 | 265 | 63 | 68 |
| R12__pioglitazone = -1 | 518 | 345 | 83 | 90 |
| R13 != 0 | 1284 | 904 | 207 | 173 |
| R13 < 0 | 1107 | 778 | 178 | 151 |
| R13 > 0 | 177 | 126 | 29 | 22 |
| R13__metformin = -1 | 1107 | 778 | 178 | 151 |
| R13__metformin = +1 | 177 | 126 | 29 | 22 |
| R14 != 0 | 1225 | 847 | 186 | 192 |
| R14 < 0 | 1064 | 739 | 157 | 168 |
| R14 > 0 | 161 | 108 | 29 | 24 |
| R14: drugs fire, total 0 | 14 | 11 | 1 | 2 |
| R14__rosiglitazone = -1 | 522 | 354 | 85 | 83 |
| R14__rosiglitazone = +1 | 89 | 57 | 18 | 14 |
| R14__pioglitazone = -1 | 560 | 400 | 73 | 87 |
| R14__pioglitazone = +1 | 86 | 62 | 12 | 12 |
| R15p != 0 | 40 | 26 | 7 | 7 |
| R15p__rosiglitazone = -1 | 17 | 8 | 4 | 5 |
| R15p__pioglitazone = -1 | 23 | 18 | 3 | 2 |
| R17 != 0 | 254 | 182 | 43 | 29 |
| R17__insulin = -1 | 221 | 157 | 39 | 25 |
| R17__glimepiride = -1 | 7 | 6 | 0 | 1 |
| R17__glyburide = -1 | 11 | 9 | 1 | 1 |
| R17__glipizide = -1 | 16 | 13 | 3 | 0 |
| R17__repaglinide = -1 | 2 | 0 | 0 | 2 |
| any rule != 0 | 4049 | 2794 | 651 | 604 |
| any rule != 0 (% of visits) | 9.7% | 9.5% | 10.3% | 9.6% |

## Tier-1 total (`tier1`)

| tier1 | cohort | train | val | test |
|---|---|---|---|---|
| -4 | 2 | 2 | 0 | 0 |
| -3 | 41 | 28 | 7 | 6 |
| -2 | 288 | 186 | 53 | 49 |
| -1 | 2636 | 1850 | 398 | 388 |
| 0 | 37892 | 26552 | 5657 | 5683 |
| 1 | 938 | 624 | 174 | 140 |
| 2 | 30 | 22 | 4 | 4 |
| 3 | 1 | 1 | 0 | 0 |

## Tier-2 (scaled by max |value|)

|  | cohort | train | val | test |
|---|---|---|---|---|
| tier2_main = -0.5 | 23262 | 16250 | 3505 | 3507 |
| tier2_main = 0.5 | 10385 | 7284 | 1545 | 1556 |
| tier2_main = -1 | 8181 | 5731 | 1243 | 1207 |
| tier2_run2 = -0.5 | 23262 | 16250 | 3505 | 3507 |
| tier2_run2 = 1 | 10385 | 7284 | 1545 | 1556 |
| tier2_run2 = -1 | 8181 | 5731 | 1243 | 1207 |
| tier2_run3 = 0 | 23262 | 16250 | 3505 | 3507 |
| tier2_run3 = 0.5 | 10385 | 7284 | 1545 | 1556 |
| tier2_run3 = -1 | 8181 | 5731 | 1243 | 1207 |
