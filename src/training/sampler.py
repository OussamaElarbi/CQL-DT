"""
Batch samplers for training (Spec S7a Part 4; T6 revised).

Both samplers draw rows without replacement: every pool keeps a shuffled
order of its rows and a position, a batch takes the next rows of each
pool, and a pool that runs out is reshuffled and continues. No row appears
twice in one batch, and every row of a pool is used exactly once per pass
through that pool.

- StratifiedRuleFiringSampler ('rule_firing_half'): 9 strata = admission
  type {Emergency, Elective, Unknown} x readmission label {not readmitted,
  > 30 days, < 30 days}, each split into a rule-firing and an other pool
  (18 pools). Each stratum gets its natural share of the batch, split
  rule_firing_share / (1 - rule_firing_share) between its two pools.
- UniformSampler ('uniform', ablation E3): one pool of all rows.

get_state / set_state expose the generator state and every pool's order
and position, so a checkpoint restores the sequence exactly.
"""

from __future__ import annotations

import numpy as np

from src.training.run_logging import transitions_meta

READMISSION_LABEL_NAMES = {"NO": "not readmitted", ">30": "readmitted > 30 days", "<30": "readmitted < 30 days"}


# ---------------------------------------------------------------- one pool

class _Pool:
    """Rows drawn in a shuffled order, without replacement, reshuffled when the pass ends."""

    def __init__(self, name: str, rows: np.ndarray, slots: int, generator: np.random.Generator):
        self.name = name
        self.rows = np.asarray(rows, dtype=np.int64)
        self.slots = int(slots)
        if self.slots > len(self.rows):
            raise ValueError(f"Pool {name!r} has {len(self.rows)} rows but {self.slots} slots per batch: "
                             "a batch cannot avoid repeats.")
        self.generator = generator
        self.order = self.generator.permutation(self.rows) if len(self.rows) else self.rows.copy()
        self.position = 0

    def draw(self) -> np.ndarray:
        """The next `slots` rows of the pass; at the end of a pass the pool is reshuffled and continues."""
        if self.slots == 0:
            return np.zeros(0, dtype=np.int64)
        remaining = len(self.order) - self.position
        if remaining >= self.slots:
            drawn = self.order[self.position:self.position + self.slots]
            self.position += self.slots
            return drawn.copy()
        taken_in_this_batch = self.order[self.position:].copy()
        still_needed = self.slots - len(taken_in_this_batch)
        self.order = self._reshuffle_keeping_taken_rows_behind(taken_in_this_batch, still_needed)
        self.position = still_needed
        return np.concatenate([taken_in_this_batch, self.order[:still_needed]])

    def _reshuffle_keeping_taken_rows_behind(self, taken_rows: np.ndarray, draw_end: int) -> np.ndarray:
        """A new permutation whose first draw_end rows contain none of taken_rows (moved behind the draw)."""
        new_order = self.generator.permutation(self.rows)
        is_taken = np.isin(new_order, taken_rows)
        taken_in_head = np.flatnonzero(is_taken[:draw_end])
        if len(taken_in_head):
            free_in_tail = draw_end + np.flatnonzero(~is_taken[draw_end:])[:len(taken_in_head)]
            new_order[taken_in_head], new_order[free_in_tail] = (new_order[free_in_tail].copy(),
                                                                new_order[taken_in_head].copy())
        return new_order

    def get_state(self) -> dict:
        return {"order": self.order.copy(), "position": self.position}

    def set_state(self, state: dict) -> None:
        self.order = np.asarray(state['order'], dtype=np.int64).copy()
        self.position = int(state['position'])


class _PoolSampler:
    """Shared drawing and state handling of the two samplers."""

    pools: list[_Pool]
    generator: np.random.Generator
    batch_size: int

    def sample(self) -> np.ndarray:
        """One batch of batch_size distinct row indices, in shuffled order."""
        batch = np.concatenate([pool.draw() for pool in self.pools])
        return self.generator.permutation(batch)

    def get_state(self) -> dict:
        """The generator's bit-generator state plus every pool's order and position (plain dicts, picklable)."""
        return {"generator": self.generator.bit_generator.state,
                "pools": {pool.name: pool.get_state() for pool in self.pools}}

    def set_state(self, state: dict) -> None:
        self.generator.bit_generator.state = state['generator']
        for pool in self.pools:
            pool.set_state(state['pools'][pool.name])


# ---------------------------------------------------------------- slot allocation

def largest_remainder_slots(targets: list[float], batch_size: int) -> list[int]:
    """
    Whole slots that add up to batch_size: round each target down, then give
    the leftover slots to the largest fractional parts (ties in pool order).
    """
    targets = np.asarray(targets, dtype=np.float64)
    slots = np.floor(targets).astype(int)
    leftover = int(batch_size - slots.sum())
    if leftover < 0:
        raise ValueError(f"Slot targets add up to more than the batch size ({targets.sum()} > {batch_size}).")
    fractional_parts = targets - slots
    for position in np.argsort(-fractional_parts, kind="stable")[:leftover]:
        slots[position] += 1
    return [int(count) for count in slots]


# ---------------------------------------------------------------- strata

def admission_type_labels(states: np.ndarray, state_columns: list[str], admission_type_columns: dict) -> np.ndarray:
    """Per row: the admission type whose one-hot column is 1, or 'Unknown' when none is."""
    labels = np.full(len(states), "Unknown", dtype=object)
    for admission_type, column_name in admission_type_columns.items():
        is_type = np.asarray(states)[:, state_columns.index(column_name)] == 1
        labels[is_type] = admission_type
    return labels


def readmission_labels(tier2_values: np.ndarray, tier2_variant_values: dict, tolerance: float = 1e-6) -> np.ndarray:
    """
    Per row: the readmission label whose scaled Tier-2 value matches tier2_values.

    tier2_variant_values is the reward.yaml variant (e.g. {"NO": 1, ">30":
    -1, "<30": -2}); it is divided by its largest absolute value, as the
    reward build does, and matched with the tolerance. Raises if a row
    matches no label.
    """
    scale = max(abs(float(value)) for value in tier2_variant_values.values())
    tier2_values = np.asarray(tier2_values, dtype=np.float64)
    labels = np.full(len(tier2_values), "", dtype=object)
    for label, raw_value in tier2_variant_values.items():
        labels[np.abs(tier2_values - float(raw_value) / scale) <= tolerance] = label
    unmatched = labels == ""
    if unmatched.any():
        raise ValueError(f"{int(unmatched.sum())} rows have a Tier-2 value that matches no readmission label: "
                         f"{np.unique(tier2_values[unmatched])}.")
    return labels


class StratifiedRuleFiringSampler(_PoolSampler):
    """
    Stratified 50/50 sampler without replacement ('rule_firing_half', T6 revised).

    Parameters
    ----------
    admission_types, readmissions : np.ndarray
        Per-row labels (admission_type_labels, readmission_labels).
    tier1_fires : np.ndarray
        1 for the rows where a Tier-1 rule fires.
    batch_size, rule_firing_share : int, float
    generator : np.random.Generator
    admission_type_order, readmission_order : list[str]
        The stratum order of the summary table and of the pools.
    """

    def __init__(self, admission_types: np.ndarray, readmissions: np.ndarray, tier1_fires: np.ndarray,
                 batch_size: int, rule_firing_share: float, generator: np.random.Generator,
                 admission_type_order: list[str], readmission_order: list[str]):
        self.batch_size = int(batch_size)
        self.rule_firing_share = float(rule_firing_share)
        self.generator = generator
        fires = np.asarray(tier1_fires).astype(bool)
        admission_types, readmissions = np.asarray(admission_types), np.asarray(readmissions)
        total_rows = len(fires)

        self.strata: list[dict] = []
        pool_rows: list[np.ndarray] = []
        targets: list[float] = []
        for admission_type in admission_type_order:
            for readmission in readmission_order:
                in_stratum = (admission_types == admission_type) & (readmissions == readmission)
                rule_firing_rows = np.flatnonzero(in_stratum & fires)
                other_rows = np.flatnonzero(in_stratum & ~fires)
                stratum_target = self.batch_size * in_stratum.sum() / total_rows
                rule_firing_target = stratum_target * self.rule_firing_share
                other_target = stratum_target - rule_firing_target
                if len(rule_firing_rows) == 0:              # the whole share goes to the pool that exists
                    rule_firing_target, other_target = 0.0, stratum_target
                elif len(other_rows) == 0:
                    rule_firing_target, other_target = stratum_target, 0.0
                self.strata.append({"admission_type": admission_type, "readmission": readmission,
                                    "rule_firing_rows": int(len(rule_firing_rows)), "other_rows": int(len(other_rows)),
                                    "natural_share_percent": float(in_stratum.sum() / total_rows * 100)})
                pool_rows += [rule_firing_rows, other_rows]
                targets += [rule_firing_target, other_target]

        slots = largest_remainder_slots(targets, self.batch_size)
        self.pools = []
        for stratum_number, stratum in enumerate(self.strata):
            rule_firing_slots, other_slots = slots[2 * stratum_number], slots[2 * stratum_number + 1]
            stratum['rule_firing_slots'], stratum['other_slots'] = rule_firing_slots, other_slots
            stratum['batch_share_percent'] = float((rule_firing_slots + other_slots) / self.batch_size * 100)
            stratum_name = f"{stratum['admission_type']}/{stratum['readmission']}"
            self.pools.append(_Pool(f"{stratum_name}/rule_firing", pool_rows[2 * stratum_number], rule_firing_slots,
                                    generator))
            self.pools.append(_Pool(f"{stratum_name}/other", pool_rows[2 * stratum_number + 1], other_slots,
                                    generator))

    def summary(self) -> list[dict]:
        """One row per stratum: rows and slots of both pools, natural and batch share in % (saved in run_config)."""
        return [dict(stratum) for stratum in self.strata]


class UniformSampler(_PoolSampler):
    """One pool of all rows, batch_size per batch, without replacement (T6 ablation, E3)."""

    def __init__(self, number_of_rows: int, batch_size: int, generator: np.random.Generator):
        self.batch_size = int(batch_size)
        self.generator = generator
        self.pools = [_Pool("all_rows", np.arange(number_of_rows), self.batch_size, generator)]

    def summary(self) -> list[dict]:
        return [{"admission_type": "all", "readmission": "all", "rule_firing_rows": None,
                 "other_rows": int(len(self.pools[0].rows)), "natural_share_percent": 100.0,
                 "rule_firing_slots": 0, "other_slots": self.batch_size, "batch_share_percent": 100.0}]


def format_sampler_summary(summary: list[dict], batch_size: int) -> str:
    """The summary as a text table (printed at the start of a run)."""
    header = (f"{'admission':<11}{'readmission':<23}{'rule-firing':>12}{'other':>9}{'natural %':>11}"
              f"{'slots rf':>10}{'slots other':>13}{'batch %':>9}")
    lines = [header]
    for row in summary:
        readmission = READMISSION_LABEL_NAMES.get(row['readmission'], row['readmission'])
        rule_firing_rows = "—" if row['rule_firing_rows'] is None else str(row['rule_firing_rows'])
        lines.append(f"{row['admission_type']:<11}{readmission:<23}{rule_firing_rows:>12}{row['other_rows']:>9}"
                     f"{row['natural_share_percent']:>11.2f}{row['rule_firing_slots']:>10}{row['other_slots']:>13}"
                     f"{row['batch_share_percent']:>9.2f}")
    rule_firing_slots = sum(row['rule_firing_slots'] for row in summary)
    lines.append(f"slots per batch: {rule_firing_slots} rule-firing + "
                 f"{sum(row['other_slots'] for row in summary)} other = {batch_size}")
    return "\n".join(lines)


def make_sampler(sampler_name: str, train_data: dict, config: dict, seed: int,
                 state_columns: list[str] | None = None) -> StratifiedRuleFiringSampler | UniformSampler:
    """
    Build the run's sampler ('rule_firing_half' or 'uniform') with numpy.random.default_rng(seed).

    The strata use sampler.admission_type_columns (one-hot state columns,
    looked up in the transitions meta's state_columns unless given) and
    the readmission labels of reward.tier2_variant from reward.yaml.
    """
    generator = np.random.default_rng(seed)
    batch_size = config['training']['batch_size']
    if sampler_name == "rule_firing_half":
        sampler_settings = config['sampler']
        if state_columns is None:
            state_columns = transitions_meta(config)['state_columns']
        admission_type_columns = sampler_settings['admission_type_columns']
        tier2_variant = config['reward']['tier2_variant']
        tier2_variant_values = config['loaded']['reward']['tier2']['variants'][tier2_variant]
        admission_types = admission_type_labels(train_data['state'], state_columns, admission_type_columns)
        readmissions = readmission_labels(train_data[f"tier2_{tier2_variant}"], tier2_variant_values)
        return StratifiedRuleFiringSampler(admission_types, readmissions, train_data['tier1_fires'], batch_size,
                                           sampler_settings['rule_firing_share'], generator,
                                           list(admission_type_columns) + ["Unknown"], list(tier2_variant_values))
    if sampler_name == "uniform":
        return UniformSampler(len(train_data['done']), batch_size, generator)
    raise ValueError(f"Unknown sampler {sampler_name!r}: expected 'rule_firing_half' or 'uniform'.")
