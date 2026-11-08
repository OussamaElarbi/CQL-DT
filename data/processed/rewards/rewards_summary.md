# Reward summary (Spec S5, rules S5c, scoring S5c-A)

**Settings:** `compliance_reward: false` (Option 2, penalty-only) · `scoring: per_rule` (each rule −1, 0 or +1 per visit, shared among its drugs) · `a1c_high: ['>7', '>8']` · `ages.older_adult: [60-70) … [90-100)` (R17 scope, D38) · enabled: R07, R11, R12, R13, R14, R15, R17

Cohort: 41828 visits; splits from <processed_dir>/<split>/<split>_patients.csv.

|  | cohort | train | val | test |
|---|---|---|---|---|
| visits | 41828 | 29265 | 6293 | 6270 |
| patients | 15194 | 10636 | 2279 | 2279 |

## Tier-1 rule analysis

Eligible = `tier1.rule_state_conditions`. `> 0 / < 0 / = 0` count eligible visits by the sign of the rule total. `Σ|rule|` is the number of visits with a non-zero rule total (each counts 1); `share of Σ|tier1|` divides it by the sum of `Σ|rule|` over all rules, so the shares add to 100% (rules can cancel on a visit, so that sum can exceed Σ|tier1|). Per drug: visits with `<rule>__<drug>` > 0 and < 0 (a rule total is shared among the drugs that caused it, D28).

### cohort

| rule | eligible | % of visits | > 0 | < 0 | = 0 | % positive of non-zero | Σ|rule| | share of Σ|tier1| | per drug (+ / − visits) |
|---|---|---|---|---|---|---|---|---|---|
| R07 | 5,290 | 12.6% | 3,606 | 1,684 | 0 | 68.2% | 5,290.0 | 39.6% | insulin +3,606 / −1,684 |
| R11 | 11,505 | 27.5% | 0 | 1,880 | 9,625 | 0.0% | 1,880.0 | 14.1% | metformin +0 / −1,880 |
| R12 | 15,194 | 36.3% | 0 | 2,327 | 12,867 | 0.0% | 2,327.0 | 17.4% | rosiglitazone +0 / −1,138; pioglitazone +0 / −1,200 |
| R13 | 9,129 | 21.8% | 0 | 1,138 | 7,991 | 0.0% | 1,138.0 | 8.5% | metformin +0 / −1,138 |
| R14 | 9,129 | 21.8% | 0 | 1,091 | 8,038 | 0.0% | 1,091.0 | 8.2% | rosiglitazone +0 / −527; pioglitazone +0 / −569 |
| R15 | 5,761 | 13.8% | 766 | 660 | 4,335 | 53.7% | 1,426.0 | 10.7% | insulin +766 / −660 |
| R17 | 2,078 | 5.0% | 0 | 215 | 1,863 | 0.0% | 215.0 | 1.6% | insulin +0 / −184; glimepiride +0 / −5; glyburide +0 / −11; glipizide +0 / −15; repaglinide +0 / −1 |

### train

| rule | eligible | % of visits | > 0 | < 0 | = 0 | % positive of non-zero | Σ|rule| | share of Σ|tier1| | per drug (+ / − visits) |
|---|---|---|---|---|---|---|---|---|---|
| R07 | 3,716 | 12.7% | 2,512 | 1,204 | 0 | 67.6% | 3,716.0 | 39.4% | insulin +2,512 / −1,204 |
| R11 | 8,123 | 27.8% | 0 | 1,360 | 6,763 | 0.0% | 1,360.0 | 14.4% | metformin +0 / −1,360 |
| R12 | 10,636 | 36.3% | 0 | 1,648 | 8,988 | 0.0% | 1,648.0 | 17.5% | rosiglitazone +0 / −796; pioglitazone +0 / −861 |
| R13 | 6,379 | 21.8% | 0 | 797 | 5,582 | 0.0% | 797.0 | 8.5% | metformin +0 / −797 |
| R14 | 6,379 | 21.8% | 0 | 758 | 5,621 | 0.0% | 758.0 | 8.0% | rosiglitazone +0 / −356; pioglitazone +0 / −407 |
| R15 | 4,028 | 13.8% | 538 | 452 | 3,038 | 54.3% | 990.0 | 10.5% | insulin +538 / −452 |
| R17 | 1,485 | 5.1% | 0 | 155 | 1,330 | 0.0% | 155.0 | 1.6% | insulin +0 / −132; glimepiride +0 / −4; glyburide +0 / −9; glipizide +0 / −11; repaglinide +0 / −0 |

### val

| rule | eligible | % of visits | > 0 | < 0 | = 0 | % positive of non-zero | Σ|rule| | share of Σ|tier1| | per drug (+ / − visits) |
|---|---|---|---|---|---|---|---|---|---|
| R07 | 780 | 12.4% | 549 | 231 | 0 | 70.4% | 780.0 | 40.0% | insulin +549 / −231 |
| R11 | 1,718 | 27.3% | 0 | 251 | 1,467 | 0.0% | 251.0 | 12.9% | metformin +0 / −251 |
| R12 | 2,279 | 36.2% | 0 | 343 | 1,936 | 0.0% | 343.0 | 17.6% | rosiglitazone +0 / −174; pioglitazone +0 / −171 |
| R13 | 1,431 | 22.7% | 0 | 181 | 1,250 | 0.0% | 181.0 | 9.3% | metformin +0 / −181 |
| R14 | 1,431 | 22.7% | 0 | 161 | 1,270 | 0.0% | 161.0 | 8.3% | rosiglitazone +0 / −87; pioglitazone +0 / −74 |
| R15 | 851 | 13.5% | 101 | 99 | 651 | 50.5% | 200.0 | 10.3% | insulin +101 / −99 |
| R17 | 315 | 5.0% | 0 | 35 | 280 | 0.0% | 35.0 | 1.8% | insulin +0 / −30; glimepiride +0 / −0; glyburide +0 / −2; glipizide +0 / −3; repaglinide +0 / −0 |

### test

| rule | eligible | % of visits | > 0 | < 0 | = 0 | % positive of non-zero | Σ|rule| | share of Σ|tier1| | per drug (+ / − visits) |
|---|---|---|---|---|---|---|---|---|---|
| R07 | 794 | 12.7% | 545 | 249 | 0 | 68.6% | 794.0 | 39.9% | insulin +545 / −249 |
| R11 | 1,664 | 26.5% | 0 | 269 | 1,395 | 0.0% | 269.0 | 13.5% | metformin +0 / −269 |
| R12 | 2,279 | 36.3% | 0 | 336 | 1,943 | 0.0% | 336.0 | 16.9% | rosiglitazone +0 / −168; pioglitazone +0 / −168 |
| R13 | 1,319 | 21.0% | 0 | 160 | 1,159 | 0.0% | 160.0 | 8.0% | metformin +0 / −160 |
| R14 | 1,319 | 21.0% | 0 | 172 | 1,147 | 0.0% | 172.0 | 8.6% | rosiglitazone +0 / −84; pioglitazone +0 / −88 |
| R15 | 882 | 14.1% | 127 | 109 | 646 | 53.8% | 236.0 | 11.8% | insulin +127 / −109 |
| R17 | 278 | 4.4% | 0 | 25 | 253 | 0.0% | 25.0 | 1.3% | insulin +0 / −22; glimepiride +0 / −1; glyburide +0 / −0; glipizide +0 / −1; repaglinide +0 / −1 |

## Lab source of HIGH (R07) and CONTROLLED (R17)

`A1C only`: the A1C sets the state and glucose does not (unmeasured, or not in the matching set). `glucose only`: the reverse. `both agree`: both labs set it. `CONFLICT` (D25): A1C and glucose disagree, so R07 and R17 score 0. R17 rows count visits aged ≥ 60 only (D38), so the R07 and R17 CONFLICT rows differ.

| rule: lab source | cohort | train | val | test | cohort: > 0 | cohort: < 0 |
|---|---|---|---|---|---|---|
| R07: A1C only | 4088 | 2904 | 582 | 602 | 2803 | 1285 |
| R07: glucose only | 1163 | 786 | 190 | 187 | 795 | 368 |
| R07: both agree | 39 | 26 | 8 | 5 | 8 | 31 |
| R07: CONFLICT | 16 | 10 | 3 | 3 | 0 | 0 |
| R17: A1C only | 1145 | 812 | 164 | 169 | 0 | 150 |
| R17: glucose only | 928 | 669 | 150 | 109 | 0 | 65 |
| R17: both agree | 5 | 4 | 1 | 0 | 0 | 0 |
| R17: CONFLICT | 11 | 7 | 2 | 2 | 0 | 0 |

## R07 × R15 insulin overlap (D31, cohort)

Visits on HIGH and TZD_GIVEN, where both rules can score insulin. R07, R15 and net are the (constant) scores per insulin action.

| insulin | visits | both ≠ 0 | R07 | R15 | net |
|---|---|---|---|---|---|
| Up | 150 | 150 | +1 | -1 | +0 |
| Down | 168 | 168 | +1 | +1 | +2 |
| Steady | 235 | 0 | +1 | +0 | +1 |
| No | 293 | 0 | -1 | +0 | -1 |
| all | 846 | 318 |  |  |  |

## Tier-1 total (`tier1`)

| tier1 | cohort | train | val | test |
|---|---|---|---|---|
| > 0 | 3368 | 2350 | 514 | 504 |
| < 0 | 6531 | 4636 | 951 | 944 |
| = 0 | 31929 | 22279 | 4828 | 4822 |
| non-zero | 23.7% | 23.9% | 23.3% | 23.1% |
| mean | -0.111 | -0.114 | -0.103 | -0.103 |
| min | -5 | -5 | -5 | -4 |
| max | 2 | 2 | 2 | 2 |

tier1 is integer-valued; value counts below.

| tier1 value | cohort | train | val | test |
|---|---|---|---|---|
| -5 | 6 | 5 | 1 | 0 |
| -4 | 34 | 22 | 5 | 7 |
| -3 | 162 | 118 | 20 | 24 |
| -2 | 1078 | 758 | 166 | 154 |
| -1 | 5251 | 3733 | 759 | 759 |
| 0 | 31929 | 22279 | 4828 | 4822 |
| 1 | 3300 | 2308 | 503 | 489 |
| 2 | 68 | 42 | 11 | 15 |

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
