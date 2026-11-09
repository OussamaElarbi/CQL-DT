"""
Preview a transition split as a readable table (Spec P7).

Writes data/processed/transitions/<split>_preview.csv: one row per
transition and one column per value. The 2-D arrays (state, next_state,
action, tier1_per_drug, tier1_per_rule) are expanded into named columns,
and actions are shown as labels (No, Down, Steady, Up). Run from anywhere:

    python -m scripts.preview_transitions --split train --rows 200
"""

import argparse
import json

import pandas as pd

from src.transitions import load_config, load_transitions, project_path


def column_names_for(array_name: str, transitions_meta: dict) -> list[str]:
    """Names of the columns of one 2-D array, in the order the builder stored them."""
    state_columns = transitions_meta["state_columns"]
    action_columns = transitions_meta["action_columns"]
    drug_names = [action_column.removeprefix("action_") for action_column in action_columns]
    names_by_array = {
        "state": state_columns,
        "next_state": [f"next__{state_column}" for state_column in state_columns],
        "action": action_columns,
        "tier1_per_drug": [f"tier1__{drug_name}" for drug_name in drug_names],
        "tier1_per_rule": transitions_meta["rules"],
    }
    return names_by_array[array_name]


def transitions_to_table(transitions: dict, transitions_meta: dict, number_of_rows: int) -> pd.DataFrame:
    """One row per transition; 1-D arrays become one column, 2-D arrays one column per value."""
    table_columns = {}
    for array_name, array in transitions.items():
        first_rows = array[:number_of_rows]
        if first_rows.ndim == 1:
            table_columns[array_name] = first_rows
            continue
        for column_position, column_name in enumerate(column_names_for(array_name, transitions_meta)):
            table_columns[column_name] = first_rows[:, column_position]
    table = pd.DataFrame(table_columns)

    action_levels = transitions_meta["action_levels"]                   # index 0 No, 1 Down, 2 Steady, 3 Up
    for action_column in transitions_meta["action_columns"]:
        table[action_column] = [action_levels[level_index] for level_index in table[action_column]]
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write a readable preview of one transition split.")
    parser.add_argument("--split", default="train", help="train, val or test (default train)")
    parser.add_argument("--rows", type=int, default=200, help="number of transitions to export (default 200)")
    arguments = parser.parse_args()

    config = load_config()
    output_dir = project_path(config["output_dir"])
    transitions_meta = json.loads((output_dir / "transitions_meta.json").read_text())
    transitions = load_transitions(arguments.split, config)            # refuses stale files

    for array_name, array in transitions.items():
        print(f"{array_name:<16} shape {str(array.shape):<14} dtype {array.dtype}")

    preview = transitions_to_table(transitions, transitions_meta, arguments.rows)
    preview_path = output_dir / f"{arguments.split}_preview.csv"
    preview.to_csv(preview_path, index=False)
    print(f"Preview of {len(preview)} transitions and {preview.shape[1]} columns saved to {preview_path}")
