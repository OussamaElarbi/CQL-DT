# Reward summary (Spec S5, rules S5c)

**Settings:** `compliance_reward: false` (Option 2, penalty-only) · `weighting: per_rule` (w: R07 1, R11 1, R12 0.5, R13 1, R14 0.5, R15 1, R17 0.2) · `a1c_high: ['>7', '>8']` · enabled: R07, R11, R12, R13, R14, R15, R17

Cohort: 41828 visits; splits from <processed_dir>/<split>/<split>_patients.csv.

|  | cohort | train | val | test |
|---|---|---|---|---|
| visits | 41828 | 29265 | 6293 | 6270 |
| patients | 15194 | 10636 | 2279 | 2279 |

## Tier-1 rule analysis

Eligible = `tier1.rule_state_conditions`. `> 0 / < 0 / = 0` count eligible visits by the sign of the rule total. `Σ|rule|` sums the absolute (weighted) rule totals; `share of Σ|tier1|` divides it by the sum of `Σ|rule|` over all rules, so the shares add to 100% (rules can cancel on a visit, so that sum can exceed Σ|tier1|). Per drug: visits with `<rule>__<drug>` > 0 and < 0.

### cohort

| rule | eligible | % of visits | > 0 | < 0 | = 0 | % positive of non-zero | Σ|rule| | share of Σ|tier1| | per drug (+w / −w visits) |
|---|---|---|---|---|---|---|---|---|---|
| R07 | 5,290 | 12.6% | 3,606 | 1,684 | 0 | 68.2% | 5,290.0 | 45.9% | insulin +3,606 / −1,684 |
| R11 | 11,505 | 27.5% | 0 | 1,880 | 9,625 | 0.0% | 1,880.0 | 16.3% | metformin +0 / −1,880 |
| R12 | 15,194 | 36.3% | 0 | 2,327 | 12,867 | 0.0% | 1,169.0 | 10.1% | rosiglitazone +0 / −1,138; pioglitazone +0 / −1,200 |
| R13 | 9,129 | 21.8% | 0 | 1,138 | 7,991 | 0.0% | 1,138.0 | 9.9% | metformin +0 / −1,138 |
| R14 | 9,129 | 21.8% | 0 | 1,091 | 8,038 | 0.0% | 548.0 | 4.8% | rosiglitazone +0 / −527; pioglitazone +0 / −569 |
| R15 | 5,761 | 13.8% | 766 | 660 | 4,335 | 53.7% | 1,426.0 | 12.4% | insulin +766 / −660 |
| R17 | 2,952 | 7.1% | 0 | 338 | 2,614 | 0.0% | 68.2 | 0.6% | insulin +0 / −293; glimepiride +0 / −7; glyburide +0 / −19; glipizide +0 / −20; repaglinide +0 / −2 |

### train

| rule | eligible | % of visits | > 0 | < 0 | = 0 | % positive of non-zero | Σ|rule| | share of Σ|tier1| | per drug (+w / −w visits) |
|---|---|---|---|---|---|---|---|---|---|
| R07 | 3,716 | 12.7% | 2,512 | 1,204 | 0 | 67.6% | 3,716.0 | 45.8% | insulin +2,512 / −1,204 |
| R11 | 8,123 | 27.8% | 0 | 1,360 | 6,763 | 0.0% | 1,360.0 | 16.7% | metformin +0 / −1,360 |
| R12 | 10,636 | 36.3% | 0 | 1,648 | 8,988 | 0.0% | 828.5 | 10.2% | rosiglitazone +0 / −796; pioglitazone +0 / −861 |
| R13 | 6,379 | 21.8% | 0 | 797 | 5,582 | 0.0% | 797.0 | 9.8% | metformin +0 / −797 |
| R14 | 6,379 | 21.8% | 0 | 758 | 5,621 | 0.0% | 381.5 | 4.7% | rosiglitazone +0 / −356; pioglitazone +0 / −407 |
| R15 | 4,028 | 13.8% | 538 | 452 | 3,038 | 54.3% | 990.0 | 12.2% | insulin +538 / −452 |
| R17 | 2,076 | 7.1% | 0 | 243 | 1,833 | 0.0% | 49.2 | 0.6% | insulin +0 / −209; glimepiride +0 / −6; glyburide +0 / −15; glipizide +0 / −16; repaglinide +0 / −0 |

### val

| rule | eligible | % of visits | > 0 | < 0 | = 0 | % positive of non-zero | Σ|rule| | share of Σ|tier1| | per drug (+w / −w visits) |
|---|---|---|---|---|---|---|---|---|---|
| R07 | 780 | 12.4% | 549 | 231 | 0 | 70.4% | 780.0 | 46.5% | insulin +549 / −231 |
| R11 | 1,718 | 27.3% | 0 | 251 | 1,467 | 0.0% | 251.0 | 15.0% | metformin +0 / −251 |
| R12 | 2,279 | 36.2% | 0 | 343 | 1,936 | 0.0% | 172.5 | 10.3% | rosiglitazone +0 / −174; pioglitazone +0 / −171 |
| R13 | 1,431 | 22.7% | 0 | 181 | 1,250 | 0.0% | 181.0 | 10.8% | metformin +0 / −181 |
| R14 | 1,431 | 22.7% | 0 | 161 | 1,270 | 0.0% | 80.5 | 4.8% | rosiglitazone +0 / −87; pioglitazone +0 / −74 |
| R15 | 851 | 13.5% | 101 | 99 | 651 | 50.5% | 200.0 | 11.9% | insulin +101 / −99 |
| R17 | 456 | 7.2% | 0 | 55 | 401 | 0.0% | 11.0 | 0.7% | insulin +0 / −49; glimepiride +0 / −0; glyburide +0 / −3; glipizide +0 / −3; repaglinide +0 / −0 |

### test

| rule | eligible | % of visits | > 0 | < 0 | = 0 | % positive of non-zero | Σ|rule| | share of Σ|tier1| | per drug (+w / −w visits) |
|---|---|---|---|---|---|---|---|---|---|
| R07 | 794 | 12.7% | 545 | 249 | 0 | 68.6% | 794.0 | 46.1% | insulin +545 / −249 |
| R11 | 1,664 | 26.5% | 0 | 269 | 1,395 | 0.0% | 269.0 | 15.6% | metformin +0 / −269 |
| R12 | 2,279 | 36.3% | 0 | 336 | 1,943 | 0.0% | 168.0 | 9.8% | rosiglitazone +0 / −168; pioglitazone +0 / −168 |
| R13 | 1,319 | 21.0% | 0 | 160 | 1,159 | 0.0% | 160.0 | 9.3% | metformin +0 / −160 |
| R14 | 1,319 | 21.0% | 0 | 172 | 1,147 | 0.0% | 86.0 | 5.0% | rosiglitazone +0 / −84; pioglitazone +0 / −88 |
| R15 | 882 | 14.1% | 127 | 109 | 646 | 53.8% | 236.0 | 13.7% | insulin +127 / −109 |
| R17 | 420 | 6.7% | 0 | 40 | 380 | 0.0% | 8.0 | 0.5% | insulin +0 / −35; glimepiride +0 / −1; glyburide +0 / −1; glipizide +0 / −1; repaglinide +0 / −2 |

## Lab source of HIGH (R07) and CONTROLLED (R17)

`A1C only`: the A1C sets the state and glucose does not (unmeasured, or not in the matching set). `glucose only`: the reverse. `both agree`: both labs set it. `CONFLICT` (D25): A1C and glucose disagree, so R07 and R17 score 0; the same visits are listed under both rules.

| rule: lab source | cohort | train | val | test | cohort: > 0 | cohort: < 0 |
|---|---|---|---|---|---|---|
| R07: A1C only | 4088 | 2904 | 582 | 602 | 2803 | 1285 |
| R07: glucose only | 1163 | 786 | 190 | 187 | 795 | 368 |
| R07: both agree | 39 | 26 | 8 | 5 | 8 | 31 |
| R07: CONFLICT | 16 | 10 | 3 | 3 | 0 | 0 |
| R17: A1C only | 1794 | 1254 | 272 | 268 | 0 | 254 |
| R17: glucose only | 1150 | 817 | 183 | 150 | 0 | 84 |
| R17: both agree | 8 | 5 | 1 | 2 | 0 | 0 |
| R17: CONFLICT | 16 | 10 | 3 | 3 | 0 | 0 |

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
| > 0 | 3705 | 2585 | 559 | 561 |
| < 0 | 6571 | 4673 | 955 | 943 |
| = 0 | 31552 | 22007 | 4779 | 4766 |
| non-zero | 24.6% | 24.8% | 24.1% | 24.0% |
| mean | -0.066 | -0.069 | -0.060 | -0.060 |
| min | -4 | -4 | -4 | -3.5 |
| max | 2 | 2 | 2 | 2 |

| tier1 value | cohort | train | val | test |
|---|---|---|---|---|
| -4 | 6 | 5 | 1 | 0 |
| -3.5 | 5 | 1 | 1 | 3 |
| -3 | 42 | 30 | 7 | 5 |
| -2.7 | 2 | 2 | 0 | 0 |
| -2.5 | 53 | 43 | 5 | 5 |
| -2.2 | 6 | 4 | 1 | 1 |
| -2 | 452 | 312 | 71 | 69 |
| -1.7 | 15 | 9 | 4 | 2 |
| -1.5 | 426 | 302 | 61 | 63 |
| -1.4 | 1 | 1 | 0 | 0 |
| -1.2 | 33 | 23 | 6 | 4 |
| -1 | 3620 | 2594 | 503 | 523 |
| -0.5 | 1630 | 1144 | 251 | 235 |
| -0.4 | 2 | 2 | 0 | 0 |
| -0.2 | 278 | 201 | 44 | 33 |
| 0 | 31552 | 22007 | 4779 | 4766 |
| 0.3 | 1 | 1 | 0 | 0 |
| 0.5 | 327 | 226 | 45 | 56 |
| 1 | 3238 | 2260 | 494 | 484 |
| 1.5 | 71 | 56 | 9 | 6 |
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
