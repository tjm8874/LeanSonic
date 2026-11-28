"""Recreate the repository's per-phase ABBA gate inputs from the published stream records."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median

ARMS = {"base1": "a1_ms", "tile1": "b1_ms", "tile2": "b2_ms", "base2": "a2_ms"}
PHASES = ("prefill_to_first_ms", "decode_ms")


def aggregate(runs):
    expected_keys = {(cycle, case) for cycle in range(4) for case in range(4)}
    reference = None
    result = {phase: [] for phase in PHASES}
    for cycle in range(1, 6):
        round_ms = {phase: {} for phase in PHASES}
        for arm, column in ARMS.items():
            run = runs[f"{cycle}/{arm}.json"]
            records = run["records"]
            by_key = {(r["cycle"], r["case"]): r for r in records}
            if len(records) != len(expected_keys) or by_key.keys() != expected_keys:
                raise ValueError(f"invalid four-prompt run at {cycle}/{arm}")
            tokens = {key: (r["prompt"], r["generated"]) for key, r in by_key.items()}
            if any(not prompt or len(ids) != 128 for prompt, ids in tokens.values()):
                raise ValueError("missing prompt or incorrect generation length")
            if reference is not None and tokens != reference:
                raise ValueError(f"prompt or greedy IDs changed at {cycle}/{arm}")
            reference = tokens
            for phase in PHASES:
                times = [median(by_key[c, case][phase] for c in (1, 2, 3))
                         for case in range(4)]
                if not all(ms > 0 for ms in times):
                    raise ValueError(f"invalid {phase} at {cycle}/{arm}")
                round_ms[phase][column] = sum(times)
        for phase in PHASES:
            result[phase].append(round_ms[phase])
    if len(runs) != 20:
        raise ValueError("expected twenty fresh processes")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.records, "rt") as f:
        rounds = aggregate(json.load(f))
    args.output.mkdir(parents=True, exist_ok=True)
    for phase, values in rounds.items():
        (args.output / (phase + ".json")).write_text(json.dumps({"rounds": values}, indent=2) + "\n")
