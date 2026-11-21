"""
ESS-PHWIS frontier figures of the E1 tuning runs (Spec S7e Part 7), saved to runs/selection/plots/:

1. frontier_settings_eps0.0131.png: one panel per discount; one dot per
   eligible setting at (mean ESS, mean PHWIS) with SD error bars both ways,
   the Pareto frontier as a step line, the doctors' mean return (dashed)
   and the doctors' softened policy (star). After the selection
   phase: the chosen setting circled and ESS below the cutoff shaded.
   Tang et al. (2022), Fig. 7; Sun & Tang (2025), Fig. 2.
2. frontier_all_evaluations_eps0.0131.png: every validation evaluation of
   every E1 run (PHWIS, ESS of that evaluation) and the frontier of those
   points; evaluations with TCVR above the doctors' are drawn in grey.
3. frontier_settings_eps<e>.png for every other epsilon (sensitivity).
4. cutoff_sweep.png (selection phase): per discount, the chosen setting's
   mean PHWIS (+- SD) against the ESS cutoff.

    python -m scripts.plot_frontier          # redraw from runs/ with selection.ess_cutoff of train.yaml
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.training import load_train_config, rebuild_runs_index  # noqa: E402
from src.training.evaluation import read_reference_values  # noqa: E402
from src.training.run_logging import epsilon_key, run_directory  # noqa: E402
from src.training.run_plan import (  # noqa: E402
    format_number,
    frontier_phase,
    pareto_frontier,
    select_settings,
    selection_directory,
    tuning_runs,
)

SETTING_COLOUR = "#2a78d6"            # categorical slot 1 (blue)
DOCTORS_SOFTENED_COLOUR = "#eb6834"          # categorical slot 2 (orange); star marker as secondary encoding
FRONTIER_COLOUR = "#30302e"
MUTED_COLOUR = "#9a9a94"


def _panel_grid(discounts: list[float]):
    figure, axes = plt.subplots(2, 2, figsize=(13, 10), squeeze=False)
    return figure, dict(zip(discounts, axes.flat))


def _frontier_steps(phwis: np.ndarray, ess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The frontier points sorted by ESS (PHWIS falls as ESS rises). Drawn with where="pre" (S7e-A), so the line at
    x is the best PHWIS among points with ESS >= x: the cutoff rule."""
    mask = pareto_frontier(phwis, ess)
    order = np.argsort(ess[mask])
    return ess[mask][order], phwis[mask][order]


def _reference_marks(axis, reference_values: dict, epsilon: float) -> None:
    axis.axhline(reference_values['mean_patient_return'], color=MUTED_COLOUR, linestyle="--", linewidth=1.2,
                 label=f"doctors' mean return ({reference_values['mean_patient_return']:.4f})")
    softened = reference_values.get('doctors_softened', {}).get(epsilon_key(epsilon))
    if softened:
        axis.scatter([softened['ess']], [softened['phwis']], marker="*", s=220, color=DOCTORS_SOFTENED_COLOUR,
                     edgecolor="white", linewidth=0.8, zorder=5,
                     label=f"doctors' softened policy (PHWIS {softened['phwis']:.4f}, ESS {softened['ess']:.1f}, "
                           f"group ESS {softened['group_ess_total']:.1f})")


def plot_settings_frontier(table: pd.DataFrame, reference_values: dict, epsilon: float, discounts: list[float],
                           path, chosen: pd.DataFrame | None = None, ess_cutoff: float | None = None) -> None:
    """Figure 1 (and 3): one point per eligible setting, frontier, doctors' line, the doctors' softened policy
    (star), choice and cutoff."""
    figure, panels = _panel_grid(discounts)
    for discount, axis in panels.items():
        settings = table[(table['discount'] == discount) & table['eligible']]
        axis.errorbar(settings['mean_ess'], settings['mean_phwis'], xerr=settings['sd_ess'].fillna(0),
                      yerr=settings['sd_phwis'].fillna(0), fmt="o", markersize=6, color=SETTING_COLOUR,
                      ecolor=SETTING_COLOUR, elinewidth=0.8, alpha=0.85,
                      label="eligible setting (mean ± SD over seeds)")
        if len(settings):
            frontier_ess, frontier_phwis = _frontier_steps(settings['mean_phwis'].to_numpy(),
                                                           settings['mean_ess'].to_numpy())
            axis.step(frontier_ess, frontier_phwis, where="pre", color=FRONTIER_COLOUR, linewidth=2,
                      label="Pareto frontier")
            for _, row in settings[settings['on_frontier']].iterrows():
                axis.annotate(f"α{format_number(row['cql_alpha'])} λ{format_number(row['tier1_weight'])}",
                              (row['mean_ess'], row['mean_phwis']), textcoords="offset points", xytext=(5, 5),
                              fontsize=7, color=FRONTIER_COLOUR)
        _reference_marks(axis, reference_values, epsilon)
        if ess_cutoff is not None:
            axis.axvspan(0, ess_cutoff, color=MUTED_COLOUR, alpha=0.15,
                         label=f"mean ESS < cutoff ({ess_cutoff:g})")
        if chosen is not None and len(chosen):
            choice = chosen[chosen['discount'] == discount]
            if len(choice):
                axis.scatter(choice['mean_ess'], choice['mean_phwis'], s=260, facecolor="none",
                             edgecolor=FRONTIER_COLOUR, linewidth=2, zorder=6, label="chosen (main rule)")
        axis.set(title=f"γ = {format_number(discount)}, ε = {epsilon:g} per drug",
                 xlabel="mean ESS (val patients)", ylabel="mean PHWIS (readmission return per patient)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, loc="best")
    figure.suptitle(f"E1 settings: ESS-PHWIS frontier at ε = {epsilon:g} (eligible: ≥ minimum usable seeds and "
                    "mean TCVR ≤ doctors')")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def load_e1_evaluations(index: pd.DataFrame, config: dict, epsilon: float) -> pd.DataFrame:
    """Every validation evaluation of every E1 run: discount, run_name, step, phwis, ess, tcvr_all_visits."""
    key = epsilon_key(epsilon)
    frames = []
    for run in tuning_runs(index).itertuples(index=False):
        path = run_directory(run.run_name, config) / "validation_metrics.csv"
        if not path.exists() or path.stat().st_size == 0:
            continue
        log = pd.read_csv(path, usecols=["step", f"phwis_{key}", f"ess_{key}", "tcvr_all_visits"])
        frames.append(pd.DataFrame({"discount": float(run.discount), "run_name": run.run_name, "step": log['step'],
                                    "phwis": log[f"phwis_{key}"], "ess": log[f"ess_{key}"],
                                    "tcvr_all_visits": log['tcvr_all_visits']}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["discount", "run_name", "step", "phwis", "ess", "tcvr_all_visits"])


def plot_all_evaluations(evaluations: pd.DataFrame, reference_values: dict, epsilon: float,
                         discounts: list[float], path) -> None:
    """Figure 2: one faint dot per validation evaluation of every E1 run, and the frontier of those points."""
    doctors_tcvr = reference_values['tcvr_all_visits']
    figure, panels = _panel_grid(discounts)
    for discount, axis in panels.items():
        points = evaluations[evaluations['discount'] == discount].dropna(subset=["phwis", "ess"])
        safe = points['tcvr_all_visits'] <= doctors_tcvr
        axis.scatter(points.loc[~safe, 'ess'], points.loc[~safe, 'phwis'], s=6, color=MUTED_COLOUR, alpha=0.35,
                     label="evaluation, TCVR > doctors'")
        axis.scatter(points.loc[safe, 'ess'], points.loc[safe, 'phwis'], s=6, color=SETTING_COLOUR, alpha=0.35,
                     label="evaluation, TCVR ≤ doctors'")
        if len(points):
            frontier_ess, frontier_phwis = _frontier_steps(points['phwis'].to_numpy(), points['ess'].to_numpy())
            axis.step(frontier_ess, frontier_phwis, where="pre", color=FRONTIER_COLOUR, linewidth=2,
                      label="frontier of all evaluations")
        _reference_marks(axis, reference_values, epsilon)
        axis.set(title=f"γ = {format_number(discount)}, ε = {epsilon:g} per drug ({len(points)} evaluations)",
                 xlabel="ESS (val patients)", ylabel="PHWIS (readmission return per patient)")
        axis.grid(alpha=0.25)
        legend = axis.legend(fontsize=7, loc="best")
        for handle in legend.legend_handles[:2]:          # the two faint dot series: readable legend markers
            handle.set_sizes([30])
            handle.set_alpha(0.8)
    figure.suptitle(f"Every validation evaluation of every E1 run at ε = {epsilon:g}")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_cutoff_sweep(sweep: pd.DataFrame, reference_values: dict, discounts: list[float], path,
                      ess_cutoff: float | None = None) -> None:
    """Figure 4: per discount, the chosen frontier setting's mean PHWIS (+- SD) against the ESS cutoff."""
    figure, panels = _panel_grid(discounts)
    for discount, axis in panels.items():
        rows = sweep[(sweep['discount'] == discount) & sweep['mean_phwis'].notna()]
        axis.errorbar(rows['ess_cutoff'], rows['mean_phwis'], yerr=rows['sd_phwis'].fillna(0), fmt="o-",
                      markersize=6, linewidth=2, color=SETTING_COLOUR, elinewidth=0.8,
                      label="chosen setting (mean ± SD PHWIS)")
        axis.axhline(reference_values['mean_patient_return'], color=MUTED_COLOUR, linestyle="--", linewidth=1.2,
                     label="doctors' mean return")
        if ess_cutoff is not None:
            axis.axvline(ess_cutoff, color=FRONTIER_COLOUR, linestyle=":", linewidth=1.2,
                         label=f"main cutoff ({ess_cutoff:g})")
        axis.set(title=f"γ = {format_number(discount)}", xlabel="ESS cutoff (val patients)",
                 ylabel="mean PHWIS of the chosen setting")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, loc="best")
    figure.suptitle("Cutoff sweep over the Pareto frontier (Tang et al. 2022, App. D.3)")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def make_frontier_plots(result: dict, index: pd.DataFrame, reference_values: dict, config: dict) -> list:
    """Every figure of Part 7 from a frontier_phase or select_settings result; returns the written paths."""
    plots_dir = selection_directory(config) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    discounts = [float(discount) for discount in config['grids']['discount']]
    main_epsilon = float(config['evaluation']['main_epsilon'])
    ess_cutoff = result.get('ess_cutoff')
    written = []
    for epsilon in config['evaluation']['epsilon_grid']:
        key = epsilon_key(epsilon)
        is_main = float(epsilon) == main_epsilon
        chosen = result.get('selected') if is_main else result.get('epsilon_selected', {}).get(key)
        path = plots_dir / f"frontier_settings_{key}.png"
        plot_settings_frontier(result['table'] if is_main else result['epsilon_tables'][key], reference_values,
                               epsilon, discounts, path, chosen, ess_cutoff)
        written.append(path)
    path = plots_dir / f"frontier_all_evaluations_{epsilon_key(main_epsilon)}.png"
    plot_all_evaluations(load_e1_evaluations(index, config, main_epsilon), reference_values, main_epsilon,
                         discounts, path)
    written.append(path)
    if 'sweep' in result:
        path = plots_dir / "cutoff_sweep.png"
        plot_cutoff_sweep(result['sweep'], reference_values, discounts, path, ess_cutoff)
        written.append(path)
    return written


if __name__ == "__main__":
    config = load_train_config()
    index = rebuild_runs_index(config['runs_dir'])
    if index.empty:
        raise SystemExit("No run_summary.json found under runs/: nothing to plot.")
    reference_values = read_reference_values(config)
    ess_cutoff = config['selection']['ess_cutoff']
    result = (frontier_phase(index, reference_values, config) if ess_cutoff is None
              else select_settings(index, reference_values, config, ess_cutoff))
    for written_path in make_frontier_plots(result, index, reference_values, config):
        print(f"Written {written_path}")
