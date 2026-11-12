"""
Run lists for experiments E1-E5 and the selection of the best setting per discount (Spec S7 Part 9; T10, T11, V10).

Run-list columns: run_name, experiment, cql_alpha, tier1_weight, discount,
seed, sampler, link_variant. run_name =
{experiment}_g{discount}_a{cql_alpha}_l{tier1_weight}_{sampler}_{link_variant}_s{seed},
numbers written with the shortest form ('%g': 0.0 -> 0, 0.99 -> 0.99, 1.0 -> 1).

| Experiment | Built from | Settings | Seeds |
|---|---|---|---|
| E1 tuning | grids | every alpha x lambda x gamma, rule_firing_half, main | tuning |
| E2 final | selected_settings.csv | chosen (alpha, lambda) per gamma | final |
| E3 no sampler | selected | chosen per gamma, uniform | final |
| E4 links | selected | chosen setting of the best gamma, S2 and S3 | final |
| E5 H2 | selected | chosen alpha per gamma, tier1_weight = 0 | final |

E1 lists the seeds outermost (all settings with seed 0 first), so a part
of E1 always has the same number of seeds per setting.

Selection (V10, revised by S7c): per setting (alpha, lambda, gamma), the
IQM over seeds of score_main_phwis with a seed bootstrap 95% CI (T11),
and the IQM of TCVR, plain WIS and the 2- and 3-visit group ESS. A setting
is eligible if IQM TCVR <= the doctors' val TCVR; there is no ESS
condition. Per gamma, the eligible setting with the highest IQM PHWIS is
chosen, or none. For the chosen settings, a patient bootstrap 95% CI (V9)
resamples the val patients and recomputes PHWIS from the saved patient log
weights of the 5 tuning seeds.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from src.training.evaluation import patient_bootstrap_indices, per_horizon_wis_of_rows, percentile_interval
from src.training.run_logging import RUN_SETTING_COLUMNS, epsilon_key, read_patient_log_weights, run_directory
from src.transitions import project_path

EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5")
SETTING_COLUMNS = ["discount", "cql_alpha", "tier1_weight"]
USABLE_STATUSES = ("completed", "stopped_no_improvement")


# ---------------------------------------------------------------- run lists

def format_number(value: float) -> str:
    return f"{float(value):g}"


def make_run_name(experiment: str, discount: float, cql_alpha: float, tier1_weight: float, sampler: str,
                  link_variant: str, seed: int) -> str:
    return (f"{experiment}_g{format_number(discount)}_a{format_number(cql_alpha)}_l{format_number(tier1_weight)}"
            f"_{sampler}_{link_variant}_s{int(seed)}")


def _run_row(experiment, discount, cql_alpha, tier1_weight, seed, sampler="rule_firing_half",
             link_variant="main") -> dict:
    return {"run_name": make_run_name(experiment, discount, cql_alpha, tier1_weight, sampler, link_variant, seed),
            "experiment": experiment, "cql_alpha": float(cql_alpha), "tier1_weight": float(tier1_weight),
            "discount": float(discount), "seed": int(seed), "sampler": sampler, "link_variant": link_variant}


def selected_settings_path(config: dict) -> Path:
    return project_path(config['runs_dir']) / "selection" / "selected_settings.csv"


def run_list_path(experiment: str, config: dict) -> Path:
    return project_path(config['runs_dir']) / "run_lists" / f"{experiment}.csv"


def make_run_list(experiment: str, config: dict, selected: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    The run list of one experiment (table in the module docstring).

    selected is selected_settings.csv (read from runs/selection/ if None);
    E2-E5 raise FileNotFoundError without it.
    """
    grids = config['grids']
    if experiment == "E1":
        rows = [_run_row("E1", discount, cql_alpha, tier1_weight, seed)
                for seed, discount, cql_alpha, tier1_weight in itertools.product(
                    grids['tuning_seeds'], grids['discount'], grids['cql_alpha'], grids['tier1_weight'])]
        return pd.DataFrame(rows, columns=RUN_SETTING_COLUMNS)
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {experiment!r}: expected one of {EXPERIMENTS}.")

    if selected is None:
        path = selected_settings_path(config)
        if not path.exists():
            raise FileNotFoundError(f"{experiment} needs {path}: run python -m scripts.select_settings "
                                    "--experiment E1 first.")
        selected = pd.read_csv(path)
    if selected.empty:
        raise ValueError(f"{experiment}: selected_settings.csv chooses no setting for any discount.")
    seeds = grids['final_seeds']
    rows = []
    if experiment in ("E2", "E3"):
        sampler = "rule_firing_half" if experiment == "E2" else "uniform"
        for setting, seed in itertools.product(selected.itertuples(index=False), seeds):
            rows.append(_run_row(experiment, setting.discount, setting.cql_alpha, setting.tier1_weight, seed,
                                 sampler=sampler))
    elif experiment == "E4":
        best = selected.loc[selected['iqm_main_wis'].idxmax()]
        for link_variant, seed in itertools.product(("S2", "S3"), seeds):
            rows.append(_run_row("E4", best['discount'], best['cql_alpha'], best['tier1_weight'], seed,
                                 link_variant=link_variant))
    elif experiment == "E5":
        for setting, seed in itertools.product(selected.itertuples(index=False), seeds):
            rows.append(_run_row("E5", setting.discount, setting.cql_alpha, 0.0, seed))
    return pd.DataFrame(rows, columns=RUN_SETTING_COLUMNS)


def read_run_list(path: str | Path) -> list[dict]:
    return pd.read_csv(project_path(path)).to_dict(orient="records")


# ---------------------------------------------------------------- IQM and bootstrap (T11)

def interquartile_mean(values, trim_share: float = 0.25) -> float:
    """
    Mean after dropping floor(trim_share * n) values from each end of the sorted values.

    With 5 seeds, 1 each side: the mean of the middle 3. NaN if any value is NaN or there are none.
    """
    values = np.sort(np.asarray(values, dtype=np.float64))
    if len(values) == 0 or np.isnan(values).any():
        return float("nan")
    cut = int(np.floor(trim_share * len(values)))
    return float(values[cut:len(values) - cut].mean())


def bootstrap_interval(values, resamples: int, seed: int, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of the IQM: resample the values with replacement `resamples` times."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0 or np.isnan(values).any():
        return float("nan"), float("nan")
    generator = np.random.default_rng(seed)
    resampled = values[generator.integers(0, len(values), size=(resamples, len(values)))]
    iqms = np.array([interquartile_mean(row) for row in resampled])
    tail = (1.0 - level) / 2 * 100
    return float(np.percentile(iqms, tail)), float(np.percentile(iqms, 100 - tail))


# ---------------------------------------------------------------- selection (V10)

def setting_table(index: pd.DataFrame, doctors_tcvr: float, config: dict, phwis_column: str = "score_main_phwis",
                  wis_column: str = "score_main_wis") -> pd.DataFrame:
    """
    One row per E1 setting: IQM PHWIS [seed CI], IQM plain WIS, IQM TCVR, IQM group ESS (2 and 3 visits),
    eligibility (IQM TCVR <= doctors_tcvr), seed counts.

    Uses the E1 runs (rule_firing_half, main) whose status is completed or
    stopped_no_improvement; diverged and unfinished seeds are counted, not
    used.
    """
    evaluation = config['evaluation']
    e1_runs = index[(index['experiment'] == "E1") & (index['sampler'] == "rule_firing_half")
                    & (index['link_variant'] == "main")]
    rows = []
    for setting, runs in e1_runs.groupby(SETTING_COLUMNS, sort=True):
        usable = runs[runs['status'].isin(USABLE_STATUSES)]
        ci_seeds_low, ci_seeds_high = bootstrap_interval(usable[phwis_column], evaluation['seed_bootstrap_resamples'],
                                                         evaluation['seed_bootstrap_seed'])
        iqm_tcvr = interquartile_mean(usable['score_tcvr_all_visits'])
        rows.append({
            **dict(zip(SETTING_COLUMNS, setting)),
            "iqm_main_phwis": interquartile_mean(usable[phwis_column]),
            "ci_seeds_low": ci_seeds_low, "ci_seeds_high": ci_seeds_high,
            "iqm_main_wis": interquartile_mean(usable[wis_column]),
            "iqm_tcvr_all_visits": iqm_tcvr,
            "iqm_group_ess_2_visits": interquartile_mean(usable['score_group_ess_2_visits']),
            "iqm_group_ess_3_visits": interquartile_mean(usable['score_group_ess_3_visits']),
            "eligible": bool(iqm_tcvr <= doctors_tcvr),
            "seeds_used": int(len(usable)),
            "seeds_diverged": int((runs['status'] == "diverged").sum()),
            "seeds_unfinished": int((~runs['status'].isin(USABLE_STATUSES + ("diverged",))).sum()),
            "diverged_runs": ";".join(runs.loc[runs['status'] == "diverged", 'run_name']),
            "usable_runs": ";".join(usable['run_name']),
        })
    return pd.DataFrame(rows)


def choose_per_discount(table: pd.DataFrame) -> pd.DataFrame:
    """The eligible setting with the highest IQM PHWIS for each discount (a discount with none is left out)."""
    eligible = table[table['eligible'] & table['iqm_main_phwis'].notna()]
    if eligible.empty:
        return eligible.copy()
    best_rows = eligible.loc[eligible.groupby('discount')['iqm_main_phwis'].idxmax()]
    return best_rows.sort_values('discount').reset_index(drop=True)


def select_settings(index: pd.DataFrame, doctors_tcvr: float, config: dict) -> dict:
    """
    The selection of Part 9.3 (S7c Part 4.1).

    Returns
    -------
    dict
        'table' (every setting, main epsilon), 'selected' (chosen per
        discount), 'epsilon_tables' ({epsilon key: (table, chosen)} for
        every epsilon of the grid, ranked by PHWIS at that epsilon).
    """
    table = setting_table(index, doctors_tcvr, config)
    epsilon_tables = {}
    for epsilon in config['evaluation']['epsilon_grid']:
        key = epsilon_key(epsilon)
        epsilon_table = setting_table(index, doctors_tcvr, config, f"score_phwis_{key}", f"score_wis_{key}")
        epsilon_tables[key] = (epsilon_table, choose_per_discount(epsilon_table))
    return {"table": table, "selected": choose_per_discount(table), "epsilon_tables": epsilon_tables}


# ---------------------------------------------------------------- patient bootstrap (V9, S7c Part 4.2)

def patient_bootstrap_phwis(log_weights_per_seed: list[np.ndarray], returns: np.ndarray, stay_lengths: np.ndarray,
                            resamples: np.ndarray) -> np.ndarray:
    """
    The IQM over seeds of the last-N mean PHWIS, recomputed on every patient resample: [resamples].

    log_weights_per_seed: one [N evaluations, P] array per seed (the last N
    evaluations' main-epsilon truncated log weights). resamples: [R, P]
    patient indices (the same resampled patients for every seed and
    evaluation). A length absent from a resample simply has no group.
    """
    iqms = np.empty(len(resamples))
    for resample_number, patients in enumerate(resamples):
        resampled_returns, resampled_lengths = returns[patients], stay_lengths[patients]
        seed_means = [per_horizon_wis_of_rows(log_weights[:, patients], resampled_returns, resampled_lengths).mean()
                      for log_weights in log_weights_per_seed]
        iqms[resample_number] = interquartile_mean(seed_means)
    return iqms


def patient_bootstrap_interval(run_names: list[str], returns: np.ndarray, stay_lengths: np.ndarray,
                               config: dict) -> dict:
    """
    Patient bootstrap 95% CI of a chosen setting's IQM PHWIS from its seeds' saved log weights.

    Returns ci_patients_low, ci_patients_high, the point estimate on the
    full val set (iqm over seeds of the last-N mean) and the seeds used.
    """
    evaluation = config['evaluation']
    last_n = evaluation['last_evaluations_for_score']
    log_weights_per_seed = []
    for run_name in run_names:
        _, log_weights = read_patient_log_weights(run_directory(run_name, config))
        log_weights_per_seed.append(log_weights[-last_n:])
    resamples = patient_bootstrap_indices(len(returns), evaluation['patient_bootstrap_resamples'],
                                          evaluation['patient_bootstrap_seed'])
    iqms = patient_bootstrap_phwis(log_weights_per_seed, returns, stay_lengths, resamples)
    low, high = percentile_interval(iqms)
    full_sample = patient_bootstrap_phwis(log_weights_per_seed, returns, stay_lengths,
                                          np.arange(len(returns))[None, :])
    return {"ci_patients_low": low, "ci_patients_high": high, "point_estimate": float(full_sample[0]),
            "seeds_used": len(run_names)}


def add_patient_bootstrap(selected: pd.DataFrame, returns: np.ndarray, stay_lengths: np.ndarray,
                          config: dict) -> pd.DataFrame:
    """selected with ci_patients_low / ci_patients_high columns, one patient bootstrap per chosen setting."""
    selected = selected.copy()
    lows, highs = [], []
    for _, row in selected.iterrows():
        run_names = [name for name in str(row['usable_runs']).split(";") if name]
        interval = patient_bootstrap_interval(run_names, returns, stay_lengths, config)
        lows.append(interval['ci_patients_low'])
        highs.append(interval['ci_patients_high'])
    selected['ci_patients_low'], selected['ci_patients_high'] = lows, highs
    return selected


# ---------------------------------------------------------------- report

def _setting_label(row) -> str:
    return f"alpha {format_number(row['cql_alpha'])}, lambda {format_number(row['tier1_weight'])}"


def _format(value, digits=4) -> str:
    return "—" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def selection_report(selection: dict, reference_values: dict, config: dict, discounts: list[float]) -> str:
    """selection_report.md: the full table per discount, the patient CIs of the chosen settings, the epsilon
    sensitivity and the diverged runs."""
    evaluation = config['evaluation']
    doctors_tcvr = reference_values['tcvr_all_visits']
    doctors_ci = reference_values.get('doctors_patient_bootstrap_ci')
    table, selected = selection['table'], selection['selected']
    has_patient_ci = 'ci_patients_low' in selected.columns
    lines = ["# E1 selection report (Spec S7 Part 9.3, revised by S7c)", "",
             f"Score: IQM over seeds of the mean main-epsilon (ε = {evaluation['main_epsilon']:g}) per-horizon WIS "
             f"(PHWIS, Doroudi et al. 2018) over the last {evaluation['last_evaluations_for_score']} evaluations; "
             f"seed bootstrap 95% CI ({evaluation['seed_bootstrap_resamples']} resamples, "
             f"seed {evaluation['seed_bootstrap_seed']}).",
             f"Eligible: IQM TCVR ≤ doctors' val TCVR ({doctors_tcvr:.2f}%). No ESS condition.",
             f"Doctors' mean return {reference_values['mean_patient_return']:.4f}"
             + (f", patient bootstrap 95% CI [{doctors_ci['low']:.4f}, {doctors_ci['high']:.4f}]." if doctors_ci
                else "."), ""]
    for discount in discounts:
        lines.append(f"## γ = {format_number(discount)}")
        lines.append("")
        chosen = selected[selected['discount'] == discount]
        if chosen.empty:
            lines.append("**No eligible setting: none is chosen for this γ.**")
        else:
            row = chosen.iloc[0]
            lines.append(f"**Chosen: {_setting_label(row)}** (IQM PHWIS {_format(row['iqm_main_phwis'])}, "
                         f"seed CI [{_format(row['ci_seeds_low'])}, {_format(row['ci_seeds_high'])}]"
                         + (f", patient CI [{_format(row['ci_patients_low'])}, {_format(row['ci_patients_high'])}]"
                            if has_patient_ci else "")
                         + (f"; doctors' patient CI [{doctors_ci['low']:.4f}, {doctors_ci['high']:.4f}]"
                            if doctors_ci else "") + ").")
        lines += ["", "| α | λ | IQM PHWIS [seed 95% CI] | IQM TCVR % | IQM plain WIS | IQM group ESS 2 visits | "
                  "IQM group ESS 3 visits | eligible | seeds used | diverged seeds |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        rows = table[table['discount'] == discount].sort_values('iqm_main_phwis', ascending=False,
                                                                na_position="last")
        for _, row in rows.iterrows():
            diverged = f"{row['seeds_diverged']} ({row['diverged_runs']})" if row['seeds_diverged'] else "0"
            lines.append(f"| {format_number(row['cql_alpha'])} | {format_number(row['tier1_weight'])} | "
                         f"{_format(row['iqm_main_phwis'])} [{_format(row['ci_seeds_low'])}, "
                         f"{_format(row['ci_seeds_high'])}] | {_format(row['iqm_tcvr_all_visits'], 2)} | "
                         f"{_format(row['iqm_main_wis'])} | {_format(row['iqm_group_ess_2_visits'], 1)} | "
                         f"{_format(row['iqm_group_ess_3_visits'], 1)} | {'yes' if row['eligible'] else 'no'} | "
                         f"{row['seeds_used']} | {diverged} |")
        lines.append("")

    lines += ["The two confidence intervals answer different questions: the seed CI shows how much the result "
              "depends on the training seed; the patient CI shows how much it depends on which val patients we "
              "happen to have.", ""]
    lines += ["## ε sensitivity", "",
              "The same ranking with each ε of the grid (PHWIS at that ε; TCVR does not depend on ε). "
              "⚠ marks a γ where the chosen setting differs from the main ε.", "",
              "| ε | " + " | ".join(f"γ = {format_number(discount)}" for discount in discounts) + " |",
              "|---|" + "---|" * len(discounts)]
    for key, (_, chosen_at_epsilon) in selection['epsilon_tables'].items():
        cells = []
        for discount in discounts:
            main_choice = selected[selected['discount'] == discount]
            choice = chosen_at_epsilon[chosen_at_epsilon['discount'] == discount]
            label = "none" if choice.empty else _setting_label(choice.iloc[0])
            main_label = "none" if main_choice.empty else _setting_label(main_choice.iloc[0])
            cells.append(label if label == main_label else f"⚠ {label}")
        lines.append(f"| {key.removeprefix('eps')} | " + " | ".join(cells) + " |")

    all_diverged = [name for names in table['diverged_runs'] for name in names.split(";") if name]
    lines += ["", "## Diverged runs", ""]
    lines += [f"- {name}" for name in all_diverged] or ["None."]
    unfinished = int(table['seeds_unfinished'].sum())
    if unfinished:
        lines += ["", f"**{unfinished} E1 runs are not finished; they are not used.**"]
    return "\n".join(lines) + "\n"
