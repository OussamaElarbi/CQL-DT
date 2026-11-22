"""
Run lists for experiments E1-E6 and the selection of the best setting per discount (Spec S7 Part 9, revised by
S7c, S7d and S7e; T10, T11, V10).

Run-list columns: run_name, experiment, cql_alpha, tier1_weight, discount,
seed, sampler, link_variant, tier2_variant. run_name =
{experiment}_g{discount}_a{cql_alpha}_l{tier1_weight}_{sampler}_{link_variant}_s{seed},
numbers written with the shortest form ('%g': 0.0 -> 0, 0.99 -> 0.99, 1.0 -> 1).
When tier2_variant is not 'main', _t2{tier2_variant} is inserted before
the seed (..._main_t2run2_s5); a 'main' run keeps the name it had
before S7d. A run list without the tier2_variant column means 'main'.

| Experiment | Built from | Settings | Seeds | Runs |
|---|---|---|---|---|
| E1 tuning | grids | every alpha (8) x lambda (3) x gamma (4), rule_firing_half, main | tuning (0-4) | 480 |
| E2 final | selected_settings.csv | chosen (alpha, lambda) per gamma | final (5-9) | 20 |
| E3 no sampler | selected | chosen per gamma, uniform | final | 20 |
| E4 links | selected | chosen per gamma, link variants S2 and S3 | final | 40 |
| E5 H2 | selected | chosen alpha per gamma, tier1_weight = 0 | final | 20 |
| E6 Tier-2 scoring | selected | chosen per gamma, trained on tier2_training_variants | final | 40 |

E1 lists the seeds outermost (all settings with seed 0 first), so a part
of it always has the same number of seeds per setting. E2-E6 read the MAIN
selection (selected_settings.csv); a discount with no chosen setting is
left out (missing_discounts).

Selection (S7e, R-D1 to R-D10; S7e-A), over the usable E1 runs of each setting
(gamma, alpha, lambda) (status completed):

- Setting table: mean and sample SD (n - 1) over seeds of the run scores
  (PHWIS, plain WIS, ESS, group ESS (reported only, S7e-A), TCVR,
  agreement). eligible = at least
  selection.minimum_usable_seeds usable seeds and mean TCVR <= the
  doctors' val TCVR. No confidence intervals (R-D3).
- Pareto frontier per gamma among the eligible settings: no other eligible
  setting has mean PHWIS >= and mean ESS >= it with one strictly greater
  (Sun & Tang 2025).
- Frontier phase (selection.ess_cutoff null): the table, the frontier and
  frontier_report.md; nothing is chosen.
- Selection phase (ess_cutoff set): main rule, per gamma the eligible
  setting with mean ESS >= cutoff and the highest mean PHWIS
  (selected_settings.csv, used for E2-E6); Rule B, per gamma the eligible
  setting with mean PHWIS above a bar and the highest mean ESS, against
  two bars (S7e-A): the doctors' observed mean return and the PHWIS of
  the doctors' softened policy (reported only); the cutoff sweep over frontier settings (Tang et al.
  2022, App. D.3); the outcome-only choice (S7d, reported only).
- Budget check (S7f Part 6, report only): per usable E1 run, whether its
  best main-epsilon PHWIS is among the last
  training.budget_check_last_evaluations evaluations, and whether the mean
  PHWIS of the last evaluation.last_evaluations_for_score evaluations
  (21-30 at 150,000 steps) is above that of the same number before
  (11-20). No threshold is applied.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from src.training.run_logging import (
    DEFAULT_TIER2_VARIANT,
    FINAL_STATUSES,
    RUN_SETTING_COLUMNS,
    epsilon_key,
    with_tier2_variant,
)
from src.transitions import project_path

EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6")
TUNING_EXPERIMENTS = ("E1",)                         # built from the grids, tuning seeds; the selection ranks it
LINK_VARIANTS_OF_E4 = ("S2", "S3")
SETTING_COLUMNS = ["discount", "cql_alpha", "tier1_weight"]
USABLE_STATUSES = ("completed",)
PHASES = ("frontier", "select")


# ---------------------------------------------------------------- run lists

def format_number(value: float) -> str:
    return f"{float(value):g}"


def make_run_name(experiment: str, discount: float, cql_alpha: float, tier1_weight: float, sampler: str,
                  link_variant: str, seed: int, tier2_variant: str = DEFAULT_TIER2_VARIANT) -> str:
    """The run name; _t2{tier2_variant} comes before the seed only when the variant is not 'main'."""
    tier2_part = "" if tier2_variant == DEFAULT_TIER2_VARIANT else f"_t2{tier2_variant}"
    return (f"{experiment}_g{format_number(discount)}_a{format_number(cql_alpha)}_l{format_number(tier1_weight)}"
            f"_{sampler}_{link_variant}{tier2_part}_s{int(seed)}")


def _run_row(experiment, discount, cql_alpha, tier1_weight, seed, sampler="rule_firing_half",
             link_variant="main", tier2_variant=DEFAULT_TIER2_VARIANT) -> dict:
    return {"run_name": make_run_name(experiment, discount, cql_alpha, tier1_weight, sampler, link_variant, seed,
                                      tier2_variant),
            "experiment": experiment, "cql_alpha": float(cql_alpha), "tier1_weight": float(tier1_weight),
            "discount": float(discount), "seed": int(seed), "sampler": sampler, "link_variant": link_variant,
            "tier2_variant": tier2_variant}


def selection_directory(config: dict) -> Path:
    return project_path(config['runs_dir']) / "selection"


def selected_settings_path(config: dict) -> Path:
    """The main selection (R-D7): the one E2-E6 are built from."""
    return selection_directory(config) / "selected_settings.csv"


def outcome_only_settings_path(config: dict) -> Path:
    """The outcome-only selection (S7d Part 4.3): reported only."""
    return selection_directory(config) / "selected_settings_outcome_only.csv"


def run_list_path(experiment: str, config: dict) -> Path:
    return project_path(config['runs_dir']) / "run_lists" / f"{experiment}.csv"


def read_selected_settings(config: dict, experiment: str = "E2-E6") -> pd.DataFrame:
    """selected_settings.csv (the main selection); raises FileNotFoundError if it is not written yet."""
    path = selected_settings_path(config)
    if not path.exists():
        raise FileNotFoundError(f"{experiment} needs {path}: set selection.ess_cutoff in configs/train.yaml and run "
                                "python -m scripts.select_settings --phase select first.")
    return pd.read_csv(path)


def missing_discounts(selected: pd.DataFrame, config: dict) -> list[float]:
    """The discounts of grids.discount with no chosen setting in selected (E2-E6 leave them out)."""
    chosen = {float(discount) for discount in selected['discount']}
    return [float(discount) for discount in config['grids']['discount'] if float(discount) not in chosen]


def make_run_list(experiment: str, config: dict, selected: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    The run list of one experiment (table in the module docstring).

    selected is the main selection, selected_settings.csv (read from
    runs/selection/ if None); E2-E6 raise FileNotFoundError without it. A
    discount with no chosen setting has no runs in E2-E6.
    """
    grids = config['grids']
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {experiment!r}: expected one of {EXPERIMENTS}.")
    if experiment in TUNING_EXPERIMENTS:
        rows = [_run_row(experiment, discount, cql_alpha, tier1_weight, seed)
                for seed, discount, cql_alpha, tier1_weight in itertools.product(
                    grids['tuning_seeds'], grids['discount'], grids['cql_alpha'], grids['tier1_weight'])]
        return pd.DataFrame(rows, columns=RUN_SETTING_COLUMNS)

    if selected is None:
        selected = read_selected_settings(config, experiment)
    if selected.empty:
        raise ValueError(f"{experiment}: selected_settings.csv chooses no setting for any discount.")
    chosen_settings = list(selected.sort_values('discount').itertuples(index=False))
    seeds = grids['final_seeds']
    rows = []
    if experiment in ("E2", "E3"):
        sampler = "rule_firing_half" if experiment == "E2" else "uniform"
        for setting, seed in itertools.product(chosen_settings, seeds):
            rows.append(_run_row(experiment, setting.discount, setting.cql_alpha, setting.tier1_weight, seed,
                                 sampler=sampler))
    elif experiment == "E4":
        for setting, link_variant, seed in itertools.product(chosen_settings, LINK_VARIANTS_OF_E4, seeds):
            rows.append(_run_row("E4", setting.discount, setting.cql_alpha, setting.tier1_weight, seed,
                                 link_variant=link_variant))
    elif experiment == "E5":
        for setting, seed in itertools.product(chosen_settings, seeds):
            rows.append(_run_row("E5", setting.discount, setting.cql_alpha, 0.0, seed))
    elif experiment == "E6":
        for setting, tier2_variant, seed in itertools.product(chosen_settings, grids['tier2_training_variants'],
                                                              seeds):
            rows.append(_run_row("E6", setting.discount, setting.cql_alpha, setting.tier1_weight, seed,
                                 tier2_variant=tier2_variant))
    return pd.DataFrame(rows, columns=RUN_SETTING_COLUMNS)


def read_run_list(path: str | Path) -> list[dict]:
    """The rows of a run-list CSV; a list written before S7d (no tier2_variant column) gets 'main'."""
    return with_tier2_variant(pd.read_csv(project_path(path))).to_dict(orient="records")


# ---------------------------------------------------------------- mean and SD over seeds (R-D1, R-D2)

def mean_and_sd(values) -> tuple[float, float]:
    """
    Mean and sample SD (divide by n - 1) of the values (Nambiar et al. 2023, Table 4; Tang & Wiens 2021,
    section 5.1.1). NaN mean with no values; NaN SD with fewer than 2.
    """
    values = np.asarray(values, dtype=np.float64)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    return float(values.mean()), (float(values.std(ddof=1)) if len(values) > 1 else float("nan"))


# ---------------------------------------------------------------- setting table and frontier (R-D7, R-D12)

def minimum_usable_seeds(config: dict) -> int:
    return int(config['selection']['minimum_usable_seeds'])


def tuning_runs(index: pd.DataFrame) -> pd.DataFrame:
    """The runs the selection ranks: E1, rule_firing_half sampler, main links, main Tier-2."""
    index = with_tier2_variant(index)
    return index[(index['experiment'].isin(TUNING_EXPERIMENTS)) & (index['sampler'] == "rule_firing_half")
                 & (index['link_variant'] == "main") & (index['tier2_variant'] == DEFAULT_TIER2_VARIANT)]


def score_columns(epsilon: float | None, config: dict) -> dict:
    """runs_index columns of the run scores at epsilon (None = the main epsilon): phwis, wis, ess, group_ess."""
    if epsilon is None or float(epsilon) == float(config['evaluation']['main_epsilon']):
        return {"phwis": "score_main_phwis", "wis": "score_main_wis", "ess": "score_main_ess",
                "group_ess": "score_main_group_ess_total"}
    key = epsilon_key(epsilon)
    return {"phwis": f"score_phwis_{key}", "wis": f"score_wis_{key}", "ess": f"score_ess_{key}",
            "group_ess": f"score_group_ess_total_{key}"}


def pareto_frontier(phwis, ess) -> np.ndarray:
    """
    Boolean mask of the points on the Pareto frontier (Sun & Tang 2025: "the set of candidate policies for
    which no other policy simultaneously achieves both higher WIS and higher ESS"): a point is off the frontier
    when another has PHWIS >= and ESS >= it with at least one strictly greater. NaN points are never on it.
    """
    phwis, ess = np.asarray(phwis, dtype=np.float64), np.asarray(ess, dtype=np.float64)
    valid = ~(np.isnan(phwis) | np.isnan(ess))
    on_frontier = valid.copy()
    for position in np.flatnonzero(valid):
        at_least = valid & (phwis >= phwis[position]) & (ess >= ess[position])
        strictly = (phwis > phwis[position]) | (ess > ess[position])
        if (at_least & strictly).any():
            on_frontier[position] = False
    return on_frontier


def setting_table(index: pd.DataFrame, doctors_tcvr: float, config: dict, epsilon: float | None = None) -> pd.DataFrame:
    """
    One row per E1 setting (Part 6.1): seeds_used, non_finite_seeds, seeds_unfinished, mean_ / sd_ of PHWIS,
    plain WIS, ESS, group ESS (S7e-A, used by no rule) (at epsilon; None = main) and TCVR,
    mean_agreement_all_drugs, eligible, on_frontier, non_finite_runs, usable_runs.

    Usable runs: status completed; runs stopped by the NaN guard
    (stopped_non_finite) and unfinished seeds are counted, not used. eligible = seeds_used >=
    selection.minimum_usable_seeds and mean_tcvr <= doctors_tcvr.
    on_frontier: Pareto frontier of (mean_phwis, mean_ess) among the
    eligible settings of the same discount.
    """
    columns = score_columns(epsilon, config)
    minimum_seeds = minimum_usable_seeds(config)
    rows = []
    for setting, runs in tuning_runs(index).groupby(SETTING_COLUMNS, sort=True):
        usable = runs[runs['status'].isin(USABLE_STATUSES)]
        row = {**dict(zip(SETTING_COLUMNS, setting)), "seeds_used": int(len(usable)),
               "non_finite_seeds": int((runs['status'] == "stopped_non_finite").sum()),
               "seeds_unfinished": int((~runs['status'].isin(FINAL_STATUSES)).sum())}
        for name, column in (("phwis", columns['phwis']), ("wis", columns['wis']), ("ess", columns['ess']),
                             ("group_ess", columns['group_ess']), ("tcvr", "score_tcvr_all_visits"),
                             ("agreement_all_drugs", "score_agreement_all_drugs")):
            values = usable[column] if column in usable else []
            row[f"mean_{name}"], row[f"sd_{name}"] = mean_and_sd(values)
        row['eligible'] = bool(row['seeds_used'] >= minimum_seeds and row['mean_tcvr'] <= doctors_tcvr)
        row['non_finite_runs'] = ";".join(runs.loc[runs['status'] == "stopped_non_finite", 'run_name'])
        row['usable_runs'] = ";".join(usable['run_name'])
        rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table['on_frontier'] = False
    for _, settings in table[table['eligible']].groupby('discount'):
        mask = pareto_frontier(settings['mean_phwis'], settings['mean_ess'])
        table.loc[settings.index[mask], 'on_frontier'] = True
    return table


# ---------------------------------------------------------------- the rules (R-D7, R-D9, R-D10)

def _highest_per_discount(candidates: pd.DataFrame, column: str) -> pd.DataFrame:
    candidates = candidates[candidates[column].notna()]
    if candidates.empty:
        return candidates.copy()
    best_rows = candidates.loc[candidates.groupby('discount')[column].idxmax()]
    return best_rows.sort_values('discount').reset_index(drop=True)


def choose_main(table: pd.DataFrame, ess_cutoff: float) -> pd.DataFrame:
    """Main rule (R-D7): per discount, the highest mean PHWIS among eligible settings with mean ESS >= ess_cutoff."""
    return _highest_per_discount(table[table['eligible'] & (table['mean_ess'] >= float(ess_cutoff))], 'mean_phwis')


def choose_rule_b(table: pd.DataFrame, bar: float) -> pd.DataFrame:
    """Rule B (R-D10, reported only): per discount, the highest mean ESS among eligible settings with mean PHWIS
    above the bar (rule_b_bars)."""
    return _highest_per_discount(table[table['eligible'] & (table['mean_phwis'] > bar)], 'mean_ess')


def rule_b_bars(reference_values: dict, epsilon: float) -> dict:
    """The two bars of Rule B (S7e-A, A2): 'observed' = doctors' mean return; 'softened' = PHWIS of the
    doctors' softened policy at epsilon (same estimator as the agent, Nambiar et al. 2023)."""
    return {"observed": reference_values['mean_patient_return'],
            "softened": reference_values['doctors_softened'][epsilon_key(epsilon)]['phwis']}


def choose_outcome_only(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Outcome-only choice (S7d, reported only): per discount, the highest mean PHWIS among settings with at least
    minimum_usable_seeds usable seeds; no TCVR and no ESS condition."""
    return _highest_per_discount(table[table['seeds_used'] >= minimum_usable_seeds(config)], 'mean_phwis')


def settings_with_too_few_seeds(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    """The settings with fewer than minimum_usable_seeds usable seeds (never eligible)."""
    return (table[table['seeds_used'] < minimum_usable_seeds(config)].sort_values(SETTING_COLUMNS)
            .reset_index(drop=True))


def sweep_cutoffs(largest_ess: float, step: float) -> list[float]:
    """0, step, 2 step, ... up to largest_ess (inclusive)."""
    if np.isnan(largest_ess) or largest_ess < 0:
        return []
    return [float(step * position) for position in range(int(np.floor(largest_ess / step + 1e-9)) + 1)]


SWEEP_COLUMNS = ["discount", "ess_cutoff", "cql_alpha", "tier1_weight", "mean_phwis", "sd_phwis", "mean_ess",
                 "sd_ess", "mean_group_ess", "sd_group_ess", "mean_tcvr", "sd_tcvr"]


def cutoff_sweep(table: pd.DataFrame, step: float) -> pd.DataFrame:
    """
    The cutoff sweep (R-D9; Tang et al. 2022, App. D.3: "we sweep this threshold and compare the resultant
    selected policies ... (only using candidate models that lie on the validation Pareto frontier)").

    Per discount, cutoffs 0, step, ... up to the largest mean ESS of its
    eligible settings; per cutoff, the highest mean PHWIS among its
    frontier settings with mean ESS >= cutoff. One row per discount and
    cutoff.
    """
    rows = []
    for discount, settings in table.groupby('discount', sort=True):
        eligible = settings[settings['eligible']]
        frontier = eligible[eligible['on_frontier']]
        largest = float(eligible['mean_ess'].max()) if len(eligible) else float("nan")
        for cutoff in sweep_cutoffs(largest, step):
            candidates = frontier[frontier['mean_ess'] >= cutoff]
            row = {"discount": discount, "ess_cutoff": cutoff}
            if len(candidates):
                best = candidates.loc[candidates['mean_phwis'].idxmax()]
                row.update({column: best[column] for column in SWEEP_COLUMNS[2:]})
            rows.append(row)
    return pd.DataFrame(rows, columns=SWEEP_COLUMNS)


# ---------------------------------------------------------------- the two phases (Part 6.3)

def runs_not_finished(index: pd.DataFrame, config: dict) -> dict:
    """
    The E1 runs that cannot be used yet: 'expected' (runs in the E1 run list), 'missing' (no row in the index)
    and 'unfinished' (a row whose status is not final).
    """
    expected_names = list(make_run_list("E1", config)['run_name'])
    statuses = dict(zip(index['run_name'], index['status'])) if len(index) else {}
    return {"expected": len(expected_names),
            "missing": [name for name in expected_names if name not in statuses],
            "unfinished": [name for name in expected_names
                           if name in statuses and statuses[name] not in FINAL_STATUSES]}


# ---------------------------------------------------------------- budget check (S7f Part 6, report only)

def read_validation_logs(run_names, config: dict) -> dict[str, pd.DataFrame]:
    """{run_name: validation_metrics.csv} of the runs that have one."""
    logs = {}
    for run_name in run_names:
        path = project_path(config['runs_dir']) / run_name / "validation_metrics.csv"
        if path.exists() and path.stat().st_size > 0:
            logs[run_name] = pd.read_csv(path)
    return logs


def budget_check_table(index: pd.DataFrame, config: dict,
                       validation_logs: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """
    One row per usable E1 run (S7f Part 6) from its validation_metrics.csv (main-epsilon PHWIS).

    Columns: run_name, discount, cql_alpha, evaluations, best_evaluation
    (1-based position of the first highest PHWIS), best_in_last (best
    among the last training.budget_check_last_evaluations evaluations),
    mean_earlier and mean_later (mean PHWIS of evaluations n - 2w + 1 to
    n - w and n - w + 1 to n, w = evaluation.last_evaluations_for_score,
    n = evaluations: 11-20 and 21-30 at 30 evaluations), difference
    (later - earlier) and improving (difference > 0). validation_logs
    defaults to the run folders (read_validation_logs); a run with no log
    is left out.
    """
    columns = ["run_name", "discount", "cql_alpha", "evaluations", "best_evaluation", "best_in_last",
               "mean_earlier", "mean_later", "difference", "improving"]
    usable = tuning_runs(index) if len(index) else index
    usable = usable[usable['status'].isin(USABLE_STATUSES)] if len(usable) else usable
    if usable.empty:
        return pd.DataFrame(columns=columns)
    if validation_logs is None:
        validation_logs = read_validation_logs(usable['run_name'], config)
    phwis_column = f"phwis_{epsilon_key(config['evaluation']['main_epsilon'])}"
    last_count = int(config['training']['budget_check_last_evaluations'])
    window = int(config['evaluation']['last_evaluations_for_score'])
    rows = []
    for _, run in usable.iterrows():
        log = validation_logs.get(run['run_name'])
        if log is None or log.empty or phwis_column not in log:
            continue
        phwis = log.sort_values('step')[phwis_column].to_numpy(dtype=np.float64)
        evaluations = len(phwis)
        best_evaluation = int(np.nanargmax(phwis)) + 1 if np.isfinite(phwis).any() else None
        if evaluations >= 2 * window:
            mean_earlier = float(np.nanmean(phwis[-2 * window:-window]))
            mean_later = float(np.nanmean(phwis[-window:]))
        else:
            mean_earlier = mean_later = float("nan")
        difference = mean_later - mean_earlier
        rows.append({"run_name": run['run_name'], "discount": float(run['discount']),
                     "cql_alpha": float(run['cql_alpha']), "evaluations": evaluations,
                     "best_evaluation": best_evaluation,
                     "best_in_last": bool(best_evaluation is not None
                                          and best_evaluation > evaluations - last_count),
                     "mean_earlier": mean_earlier, "mean_later": mean_later, "difference": difference,
                     "improving": bool(difference > 0)})
    return pd.DataFrame(rows, columns=columns)


def _count_text(count: int, total: int) -> str:
    return f"{count} of {total} ({100 * count / total:.1f}%)" if total else "0 of 0"


def budget_check_lines(check: pd.DataFrame, config: dict) -> list[str]:
    """The frontier-report section 'Training length' (S7f Part 6): counts only, no threshold."""
    training = config['training']
    last_count = int(training['budget_check_last_evaluations'])
    window = int(config['evaluation']['last_evaluations_for_score'])
    evaluations = training['total_steps'] // training['evaluate_every_steps']
    earlier = f"{evaluations - 2 * window + 1}–{evaluations - window}"
    later = f"{evaluations - window + 1}–{evaluations}"
    lines = [f"## Training length ({training['total_steps']:,} steps)", "",
             f"From each usable run's validation_metrics.csv (main-ε PHWIS, {evaluations} evaluations). "
             f"'Best in last {last_count}': the run's best evaluation is among its last {last_count}. "
             f"'Improving': mean PHWIS over evaluations {later} is higher than over {earlier}; the median "
             f"difference ({later} minus {earlier}) is over all usable runs of the row.", ""]
    if check.empty:
        return lines + ["No usable run with a validation log.", ""]
    total = len(check)
    lines += [f"- Best in the last {last_count} evaluations: {_count_text(int(check['best_in_last'].sum()), total)}.",
              f"- Improving: {_count_text(int(check['improving'].sum()), total)}; median difference "
              f"{check['difference'].median():+.4f}.", "",
              f"| γ | α | usable runs | best in last {last_count} | improving | median difference |",
              "|---|---|---|---|---|---|"]
    for (discount, cql_alpha), runs in check.groupby(['discount', 'cql_alpha'], sort=True):
        median = runs['difference'].median()
        lines.append(f"| {format_number(discount)} | {format_number(cql_alpha)} | {len(runs)} | "
                     f"{_count_text(int(runs['best_in_last'].sum()), len(runs))} | "
                     f"{_count_text(int(runs['improving'].sum()), len(runs))} | "
                     f"{'–' if pd.isna(median) else f'{median:+.4f}'} |")
    lines += ["", "If many runs are still improving, every run can continue from its "
              f"{training['total_steps']:,}-step latest.pt to a longer budget; the decision is the student's.", ""]
    return lines


def frontier_phase(index: pd.DataFrame, reference_values: dict, config: dict) -> dict:
    """
    The frontier phase: 'table' (main epsilon), 'epsilon_tables' ({epsilon key: table} for every epsilon of the
    grid), 'outcome_only', 'too_few_seeds', 'runs_not_finished' and 'budget_check' (budget_check_table).
    Nothing is chosen.
    """
    doctors_tcvr = reference_values['tcvr_all_visits']
    table = setting_table(index, doctors_tcvr, config)
    return {"table": table,
            "epsilon_tables": {epsilon_key(epsilon): setting_table(index, doctors_tcvr, config, epsilon)
                               for epsilon in config['evaluation']['epsilon_grid']},
            "outcome_only": choose_outcome_only(table, config) if len(table) else table,
            "too_few_seeds": settings_with_too_few_seeds(table, config) if len(table) else table,
            "runs_not_finished": runs_not_finished(index, config),
            "budget_check": budget_check_table(index, config),
            "ess_cutoff": None}


def select_settings(index: pd.DataFrame, reference_values: dict, config: dict, ess_cutoff: float) -> dict:
    """
    The selection phase: frontier_phase plus 'ess_cutoff', 'selected' (main rule, used for E2-E6), 'rule_b_bars'
    and 'rule_b' ({'observed': choice, 'softened': choice}, S7e-A), 'sweep' (cutoff_sweep) and
    'epsilon_selected' ({epsilon key: main rule at that epsilon, same cutoff}).
    """
    result = frontier_phase(index, reference_values, config)
    table = result['table']
    bars = rule_b_bars(reference_values, config['evaluation']['main_epsilon'])
    result.update({
        "ess_cutoff": float(ess_cutoff),
        "selected": choose_main(table, ess_cutoff),
        "rule_b_bars": bars,
        "rule_b": {name: choose_rule_b(table, bar) for name, bar in bars.items()},
        "sweep": cutoff_sweep(table, config['selection']['ess_cutoff_sweep_step']),
        "epsilon_selected": {key: choose_main(epsilon_table, ess_cutoff)
                             for key, epsilon_table in result['epsilon_tables'].items()},
    })
    return result


def write_phase_outputs(phase: str, index: pd.DataFrame, reference_values: dict, config: dict) -> dict:
    """
    Run one phase and write its files to runs/selection/ (figures are drawn by scripts/plot_frontier.py).

    frontier: setting_table.csv, frontier_report.md. select: the same plus
    selected_settings.csv, selected_settings_outcome_only.csv,
    rule_b_settings.csv, cutoff_sweep.csv and selection_report.md.

    Raises
    ------
    ValueError
        select with selection.ess_cutoff null, or with E1 runs missing or
        unfinished; an unknown phase.
    """
    if phase not in PHASES:
        raise ValueError(f"Unknown phase {phase!r}: expected one of {PHASES}.")
    ess_cutoff = config['selection']['ess_cutoff']
    if phase == "select":
        if ess_cutoff is None:
            raise ValueError("selection.ess_cutoff is null in configs/train.yaml: read "
                             "runs/selection/frontier_report.md, set the cutoff, then run --phase select.")
        not_finished = runs_not_finished(index, config)
        if not_finished['missing'] or not_finished['unfinished']:
            raise ValueError(f"E1 is not finished: {len(not_finished['missing'])} of {not_finished['expected']} "
                             f"runs missing, {len(not_finished['unfinished'])} unfinished.")
    discounts = [float(discount) for discount in config['grids']['discount']]
    output_dir = selection_directory(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    if phase == "frontier":
        result = frontier_phase(index, reference_values, config)
    else:
        result = select_settings(index, reference_values, config, ess_cutoff)
    result['table'].to_csv(output_dir / "setting_table.csv", index=False)
    (output_dir / "frontier_report.md").write_text(frontier_report(result, reference_values, config, discounts))
    if phase == "select":
        result['selected'].to_csv(selected_settings_path(config), index=False)
        result['outcome_only'].to_csv(outcome_only_settings_path(config), index=False)
        rule_b_table(result).to_csv(output_dir / "rule_b_settings.csv", index=False)
        result['sweep'].to_csv(output_dir / "cutoff_sweep.csv", index=False)
        (output_dir / "selection_report.md").write_text(selection_report(result, reference_values, config,
                                                                         discounts))
    return result


def rule_b_table(result: dict) -> pd.DataFrame:
    """rule_b_settings.csv: both Rule B choices, with the columns bar (observed / softened) and bar_value first."""
    frames = [choice.assign(bar=name, bar_value=result['rule_b_bars'][name])
              for name, choice in result['rule_b'].items()]
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    leading = ["bar", "bar_value"]
    return table[leading + [column for column in table.columns if column not in leading]] if len(table) \
        else pd.DataFrame(columns=leading)


# ---------------------------------------------------------------- reports

def _setting_label(row) -> str:
    return f"α {format_number(row['cql_alpha'])}, λ₁ {format_number(row['tier1_weight'])}"


def _is_missing(value) -> bool:
    return value is None or (isinstance(value, (float, np.floating)) and np.isnan(value))


def _format(value, digits=4) -> str:
    return "–" if _is_missing(value) else f"{value:.{digits}f}"


def mean_sd_text(mean, sd, digits=4) -> str:
    """'mean ± SD'; '–' for a missing mean, 'mean ± –' for a missing SD (one usable seed)."""
    return "–" if _is_missing(mean) else f"{mean:.{digits}f} ± {_format(sd, digits)}"


def _row_text(row, name: str, digits: int) -> str:
    return mean_sd_text(row[f"mean_{name}"], row[f"sd_{name}"], digits)


def formula_lines(config: dict) -> list[str]:
    """The formulas of the report header, each with its source."""
    evaluation, selection = config['evaluation'], config['selection']
    return [
        "### Formulas and sources", "",
        f"- **Run score**: the mean of a run's last {evaluation['last_evaluations_for_score']} validation "
        "evaluations (Hong et al. 2023b).",
        f"- **PHWIS** at ε = {evaluation['main_epsilon']:g} per drug: V = Σ_l W_l · Σ_(i: T_i = l) w_i G_i / "
        "Σ_(i: T_i = l) w_i, W_l = share of patients with exactly l visits (Doroudi et al. 2018); weights "
        "truncated at the Ionides cap (Ionides 2008).",
        "- **ESS** = (Σ w)² / Σ w² over all val patients (Elvira et al. 2022, as used by Sun & Tang 2025).",
        "- **Group ESS** (reported only) = Σ_l (Σ_(i: T_i = l) w_i)² / Σ_(i: T_i = l) w_i², the sum of the "
        "stay-length groups' ESS (author's judgement). Every non-empty group adds at least 1, so it is never below "
        "the number of groups; the cutoff uses the plain ESS (Sun & Tang 2025).",
        "- **Mean ± SD** over the usable seeds: mean = (1/n) Σ x_i; SD = √(Σ (x_i − mean)² / (n − 1)) "
        "(Nambiar et al. 2023, Table 4: \"The means and standard deviations of the results across 3 seeds are "
        "reported\"; Tang & Wiens 2021, §5.1.1; n − 1: author's judgement). SD with one seed: –.",
        f"- **Eligible**: at least {selection['minimum_usable_seeds']} usable seeds (completed or stopped "
        "without improvement) and mean TCVR ≤ the doctors' val TCVR.",
        "- **Pareto frontier** (per γ, eligible settings): \"the set of candidate policies for which no other "
        "policy simultaneously achieves both higher WIS and higher ESS\" (Sun & Tang 2025).",
        "- **Main rule**: per γ, the highest mean PHWIS among eligible settings with mean ESS ≥ the cutoff "
        "(Tang et al. 2022: \"the final policies were selected by maximizing validation WIS with ESS of ≥200\"; "
        "Sun & Tang 2025: \"chose the policy that achieved the highest WIS and has an ESS ≥ the cutoff\"). "
        "The cutoff is chosen by hand after the frontier plots (Sun & Tang 2025: \"the choice of the ESS "
        "cutoffs in our model selection stage was manually determined\").",
        "- **Rule B** (reported only): per γ, the highest mean ESS among eligible settings with mean PHWIS above "
        "a bar (author's judgement), against two bars: observed = the doctors' mean return; softened = the PHWIS "
        "of the doctors' softened policy at the same ε (like-for-like with the agent, Nambiar et al. 2023).",
        f"- **Cutoff sweep**: cutoffs 0, {selection['ess_cutoff_sweep_step']:g}, … up to the largest mean ESS of "
        "the eligible settings of that γ, frontier settings only (Tang et al. 2022, App. D.3).",
        "- **Doctors' softened policy**: the doctors' recorded levels evaluated with the same softened estimator: "
        "per drug ρ = (1 − ε) / π_β(doctor's level) + ε (Nambiar et al. 2023, §5.3: \"To ensure a fair comparison "
        "between the SoC and the RL agents, we applied softening to the SoC policy and calculated WIS "
        "estimates.\"). A reference and the softened bar of Rule B, never a selection condition.",
        ""]


def reference_lines(reference_values: dict, config: dict) -> list[str]:
    """The doctors' line (mean return, TCVR) and the doctors' softened policy line (PHWIS, plain ESS and group ESS
    at the main epsilon)."""
    main_key = epsilon_key(config['evaluation']['main_epsilon'])
    lines = [f"- **Doctors** (val): mean return {reference_values['mean_patient_return']:.4f}, "
             f"TCVR {reference_values['tcvr_all_visits']:.2f}% of visits."]
    softened = reference_values.get('doctors_softened', {}).get(main_key)
    if softened:
        lines.append(f"- **Doctors' softened policy** (ε = {config['evaluation']['main_epsilon']:g}): PHWIS "
                     f"{softened['phwis']:.4f}, plain ESS {softened['ess']:.1f} "
                     f"(Σw = {softened['sum_weights']:.4g}, Σw² = {softened['sum_squared_weights']:.4g}), "
                     f"group ESS {softened['group_ess_total']:.1f}.")
    return lines + [""]


def _not_finished_lines(result: dict) -> list[str]:
    not_finished = result['runs_not_finished']
    missing, unfinished = len(not_finished['missing']), len(not_finished['unfinished'])
    if not (missing or unfinished):
        return []
    return [f"**E1 is not complete: {missing} of {not_finished['expected']} runs are missing and {unfinished} "
            "are unfinished. They are not used.**", ""]


def setting_table_lines(table: pd.DataFrame, discount: float) -> list[str]:
    """The setting table of one discount, sorted by mean PHWIS."""
    lines = ["| α | λ₁ | PHWIS | plain WIS | ESS | group ESS | TCVR % | seeds used | stopped (non-finite) | eligible | "
             "on frontier |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = table[table['discount'] == discount].sort_values('mean_phwis', ascending=False, na_position="last")
    for _, row in rows.iterrows():
        lines.append(f"| {format_number(row['cql_alpha'])} | {format_number(row['tier1_weight'])} | "
                     f"{_row_text(row, 'phwis', 4)} | {_row_text(row, 'wis', 4)} | {_row_text(row, 'ess', 1)} | "
                     f"{_row_text(row, 'group_ess', 1)} | {_row_text(row, 'tcvr', 2)} | {row['seeds_used']} | "
                     f"{row['non_finite_seeds']} | "
                     f"{'yes' if row['eligible'] else 'no'} | {'yes' if row['on_frontier'] else 'no'} |")
    return lines + [""]


def frontier_lines(table: pd.DataFrame, discount: float) -> list[str]:
    """The frontier settings of one discount, sorted by mean ESS."""
    frontier = table[(table['discount'] == discount) & table['on_frontier']].sort_values('mean_ess')
    if frontier.empty:
        return ["No eligible setting: no frontier for this γ.", ""]
    lines = ["Pareto frontier, from low to high ESS:", "",
             "| α | λ₁ | ESS | group ESS | PHWIS | TCVR % |", "|---|---|---|---|---|---|"]
    lines += [f"| {format_number(row['cql_alpha'])} | {format_number(row['tier1_weight'])} | "
              f"{_row_text(row, 'ess', 1)} | {_row_text(row, 'group_ess', 1)} | {_row_text(row, 'phwis', 4)} | "
              f"{_row_text(row, 'tcvr', 2)} |"
              for _, row in frontier.iterrows()]
    return lines + [""]


def frontier_report(result: dict, reference_values: dict, config: dict, discounts: list[float]) -> str:
    """frontier_report.md: per discount, the setting table and its Pareto frontier; nothing is chosen."""
    main_epsilon = config['evaluation']['main_epsilon']
    lines = [f"# E1 frontier report (Spec S7e, ε = {main_epsilon:g})", ""]
    lines += _not_finished_lines(result)
    lines += reference_lines(reference_values, config) + formula_lines(config)
    table = result['table']
    for discount in discounts:
        lines += [f"## γ = {format_number(discount)}", ""]
        lines += setting_table_lines(table, discount) + frontier_lines(table, discount)
    if 'budget_check' in result:
        lines += budget_check_lines(result['budget_check'], config)
    lines += ["## Next step", "",
              "Figures: runs/selection/plots/frontier_settings_eps*.png (one point per setting), "
              "frontier_all_evaluations_eps*.png (every validation evaluation).", ""]
    if result.get('ess_cutoff') is None:
        lines.append("Set selection.ess_cutoff in configs/train.yaml after reading this report and the plots, "
                     "then start the script again.")
    else:
        lines.append(f"selection.ess_cutoff = {result['ess_cutoff']:g}: see selection_report.md.")
    return "\n".join(lines) + "\n"


def _choice_text(chosen: pd.DataFrame, discount: float) -> str:
    choice = chosen[chosen['discount'] == discount] if len(chosen) else chosen
    if choice.empty:
        return "none"
    row = choice.iloc[0]
    return (f"{_setting_label(row)}: PHWIS {_row_text(row, 'phwis', 4)}, ESS {_row_text(row, 'ess', 1)}, "
            f"group ESS {_row_text(row, 'group_ess', 1)}, TCVR {_row_text(row, 'tcvr', 2)}%")


def sweep_lines(sweep: pd.DataFrame, discount: float) -> list[str]:
    rows = sweep[sweep['discount'] == discount]
    if rows.empty:
        return ["No eligible setting: no sweep for this γ.", ""]
    lines = ["Cutoff sweep (frontier settings only):", "",
             "| ESS cutoff | chosen | PHWIS | ESS | group ESS | TCVR % |", "|---|---|---|---|---|---|"]
    for _, row in rows.iterrows():
        if _is_missing(row['mean_phwis']):
            lines.append(f"| {row['ess_cutoff']:g} | none | – | – | – | – |")
        else:
            lines.append(f"| {row['ess_cutoff']:g} | {_setting_label(row)} | {_row_text(row, 'phwis', 4)} | "
                         f"{_row_text(row, 'ess', 1)} | {_row_text(row, 'group_ess', 1)} | "
                         f"{_row_text(row, 'tcvr', 2)} |")
    return lines + [""]


def comparison_lines(result: dict, discounts: list[float], config: dict) -> list[str]:
    """Main rule vs the outcome-only choice (S7d Part 4.4), as mean ± SD."""
    selected, outcome_only = result['selected'], result['outcome_only']
    lines = ["## Main rule vs outcome-only choice", "",
             f"Outcome-only: the highest mean PHWIS among all settings with at least "
             f"{minimum_usable_seeds(config)} usable seeds, no TCVR and no ESS condition. Differences are "
             "outcome-only minus main.", "",
             "| γ | Main rule | Outcome-only | PHWIS difference | TCVR difference (points) |",
             "|---|---|---|---|---|"]
    for discount in discounts:
        main_choice = selected[selected['discount'] == discount] if len(selected) else selected
        outcome_choice = outcome_only[outcome_only['discount'] == discount] if len(outcome_only) else outcome_only
        if main_choice.empty or outcome_choice.empty:
            phwis_difference = tcvr_difference = "–"
        else:
            main_row, outcome_row = main_choice.iloc[0], outcome_choice.iloc[0]
            phwis_difference = f"{outcome_row['mean_phwis'] - main_row['mean_phwis']:+.4f}"
            tcvr_difference = f"{outcome_row['mean_tcvr'] - main_row['mean_tcvr']:+.2f}"
        lines.append(f"| {format_number(discount)} | {_choice_text(selected, discount)} | "
                     f"{_choice_text(outcome_only, discount)} | {phwis_difference} | {tcvr_difference} |")
    lines += ["", "The outcome-only column shows what lifting the safety and ESS conditions would buy; it is not "
              "used for E2–E6.", ""]
    too_few = result['too_few_seeds']
    if too_few.empty:
        lines.append(f"Every setting has at least {minimum_usable_seeds(config)} usable seeds.")
    else:
        lines += [f"Settings with fewer than {minimum_usable_seeds(config)} usable seeds (never eligible):", ""]
        lines += [f"- γ {format_number(row['discount'])}, {_setting_label(row)}: {row['seeds_used']} usable, "
                  f"{row['non_finite_seeds']} stopped (non-finite), {row['seeds_unfinished']} unfinished"
                  for _, row in too_few.iterrows()]
    return lines + [""]


def alpha_effect_table(table: pd.DataFrame, discount: float) -> pd.DataFrame:
    """
    One row per alpha at this discount: the lambda_1 with the highest mean PHWIS, its mean and SD of PHWIS,
    TCVR and all-drug agreement and seeds used, and the seeds stopped (non-finite) over every lambda_1 of that
    alpha.
    """
    rows = []
    for cql_alpha, settings in table[table['discount'] == discount].groupby('cql_alpha', sort=True):
        scored = settings[settings['mean_phwis'].notna()]
        best = scored.loc[scored['mean_phwis'].idxmax()] if len(scored) else None
        row = {"cql_alpha": cql_alpha, "tier1_weight": None if best is None else best['tier1_weight']}
        for name in ("phwis", "tcvr", "agreement_all_drugs"):
            for statistic in ("mean", "sd"):
                row[f"{statistic}_{name}"] = None if best is None else best[f"{statistic}_{name}"]
        row.update({"seeds_used": 0 if best is None else int(best['seeds_used']),
                    "non_finite_seeds": int(settings['non_finite_seeds'].sum()),
                    "seeds_total": int((settings['seeds_used'] + settings['non_finite_seeds']
                                        + settings['seeds_unfinished']).sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def alpha_effect_lines(table: pd.DataFrame, discounts: list[float]) -> list[str]:
    """The section 'Effect of α': one small table per discount (S7d Part 4.4), as mean ± SD."""
    lines = ["## Effect of α", "",
             "Per γ and α: the λ₁ with the highest mean PHWIS for that α, and its PHWIS, TCVR, all-8-drug agreement "
             "with the doctors (mean ± SD) and usable seeds. Seeds stopped (non-finite) are counted over every λ₁ of "
             "that α.", ""]
    for discount in discounts:
        lines += [f"### γ = {format_number(discount)}", "",
                  "| α | best λ₁ | PHWIS | TCVR % | all-8 agreement % | seeds used (best λ₁) | "
                  "stopped (non-finite) seeds (all λ₁) |",
                  "|---|---|---|---|---|---|---|"]
        for _, row in alpha_effect_table(table, discount).iterrows():
            best_weight = "–" if _is_missing(row['tier1_weight']) else format_number(row['tier1_weight'])
            lines.append(f"| {format_number(row['cql_alpha'])} | {best_weight} | {_row_text(row, 'phwis', 4)} | "
                         f"{_row_text(row, 'tcvr', 2)} | {_row_text(row, 'agreement_all_drugs', 2)} | "
                         f"{int(row['seeds_used'])} | {int(row['non_finite_seeds'])} of {int(row['seeds_total'])} |")
        lines.append("")
    return lines


def selection_report(result: dict, reference_values: dict, config: dict, discounts: list[float]) -> str:
    """selection_report.md (Part 6.4): per discount the main choice, Rule B (two bars), the setting table and the cutoff
    sweep; then the outcome-only comparison, the effect of alpha, the epsilon sensitivity and the runs stopped by
    the NaN guard."""
    table, selected = result['table'], result['selected']
    main_epsilon = config['evaluation']['main_epsilon']
    lines = [f"# E1 selection report (Spec S7e, ε = {main_epsilon:g}, ESS cutoff {result['ess_cutoff']:g})", ""]
    lines += _not_finished_lines(result)
    lines += reference_lines(reference_values, config) + formula_lines(config)
    for discount in discounts:
        lines += [f"## γ = {format_number(discount)}", ""]
        main_text = _choice_text(selected, discount)
        lines.append(f"**Chosen (main rule, ESS ≥ {result['ess_cutoff']:g}): {main_text}**" if main_text != "none"
                     else f"**No eligible setting with mean ESS ≥ {result['ess_cutoff']:g}: none is chosen.**")
        lines.append("")
        for name in ("observed", "softened"):
            lines.append(f"Rule B, {name} bar ({result['rule_b_bars'][name]:.4f}), reported only: "
                         f"{_choice_text(result['rule_b'][name], discount)}  ")
        lines.append("")
        lines += setting_table_lines(table, discount) + sweep_lines(result['sweep'], discount)
    lines += comparison_lines(result, discounts, config)
    lines += alpha_effect_lines(table, discounts)
    lines += ["## ε sensitivity", "",
              f"The main rule with the same ESS cutoff ({result['ess_cutoff']:g}) and the PHWIS and ESS at each ε "
              "(TCVR does not depend on ε). The ESS grows with ε, so the cutoff is strictest at small ε. "
              "⚠ marks a γ where the choice differs from the main ε.", "",
              "| ε | " + " | ".join(f"γ = {format_number(discount)}" for discount in discounts) + " |",
              "|---|" + "---|" * len(discounts)]
    for key, chosen_at_epsilon in result['epsilon_selected'].items():
        cells = []
        for discount in discounts:
            main_choice = selected[selected['discount'] == discount] if len(selected) else selected
            choice = (chosen_at_epsilon[chosen_at_epsilon['discount'] == discount] if len(chosen_at_epsilon)
                      else chosen_at_epsilon)
            label = "none" if choice.empty else _setting_label(choice.iloc[0])
            main_label = "none" if main_choice.empty else _setting_label(main_choice.iloc[0])
            cells.append(label if label == main_label else f"⚠ {label}")
        lines.append(f"| {key.removeprefix('eps')} | " + " | ".join(cells) + " |")

    all_non_finite = [name for names in table['non_finite_runs'] for name in names.split(";") if name]
    lines += ["", "## Runs stopped by the NaN guard", ""]
    lines += [f"- {name}" for name in all_non_finite] or ["None."]
    return "\n".join(lines) + "\n"
