"""Join profiled launches to the original CUDA event cases before comparing GPUs."""
import argparse
import csv
import json
from pathlib import Path
import sys

import compare
import profile_ncu as ncu


def align(profiles, sources):
    if not profiles or len(profiles) != len(sources):
        raise ValueError("Missing profile or timing bundle")
    tables = compare.match(sources)
    result = []
    devices = set()
    for profile, source, times in zip(profiles, sources, tables):
        if profile["sourceBundleId"] != source["bundleId"]:
            raise ValueError("Wrong timing bundle")
        if profile["gpu"] in devices:
            raise ValueError("Duplicate GPU")
        devices.add(profile["gpu"])
        for field in ("gpu", "driverVersion", "executableSha256", "cubinSha256"):
            if profile[field] != source["environment"][field]:
                raise ValueError(f"Timing profile mismatch in {field}")
        for field in ("kind", "schemaVersion", "ncuVersion", "ncuOptions"):
            if profile[field] != profiles[0][field]:
                raise ValueError(f"Profiling protocol mismatch in {field}")
        by_id = {e["evidenceId"]: (ordinal, e["values"])
                 for ordinal, group in ncu.batches(source).items() for e in group}
        cases = {}
        for sample in profile["samples"]:
            ordinal, v = by_id.pop(sample["sourceEvidenceId"])
            key = sample["kernel"], tuple(sample["shape"]), sample["pressureBytes"]
            if times.get(key) != v or sample["invocation"] != ordinal:
                raise ValueError(f"Wrong launch for {key}")
            metrics = sample["metrics"]
            rejected = {k for k, value in metrics.items() if value is None}
            if set(metrics) != set(ncu.METRICS) or rejected != set(sample["rejectedRatios"]):
                raise ValueError(f"Inconsistent counter fields for {key}")
            cases[key] = (v, sample)
        if by_id:
            raise ValueError("Incomplete profile")
        result.append(cases)
    return result


def csv_rows(profiles, tables):
    yield ["GPU", "kernel", "shape", "pressureBytes", "medianUs", "madUs",
           "invocation", "sourceEvidenceId", "evidenceId", *ncu.METRICS, "rejectedRatios"]
    for key in tables[0]:
        for profile, table in zip(profiles, tables):
            v, sample = table[key]
            yield [profile["gpu"], key[0], "×".join(map(str, key[1])), key[2],
                   v["medianUs"], v["madUs"], sample["invocation"], sample["sourceEvidenceId"],
                   sample["evidenceId"], *(sample["metrics"][k] for k in ncu.METRICS),
                   json.dumps(sample["rejectedRatios"]) if sample["rejectedRatios"] else ""]


def markdown(profiles, tables):
    names = [p["gpu"].removeprefix("NVIDIA ").removeprefix("GeForce ").removesuffix(" Blackwell")
             for p in profiles]
    sections = [
        ("CUDA event median (µs)", None),
        ("DRAM read (MiB)", "dram__bytes_op_read.sum"),
        ("DRAM write (MiB)", "dram__bytes_op_write.sum"),
        ("L2 sector hit rate (%)", "lts__t_sector_hit_rate.pct"),
        ("Active warps (% of peak)", "sm__warps_active.avg.pct_of_peak_sustained_active"),
        ("Long scoreboard stalls (%)", "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"),
    ]
    lines = []
    for title, metric in sections:
        lines.extend([f"## {title}", "", compare.row("Kernel · shape · protocol", names),
                      compare.row("---", ["---:"] * len(names))])
        for key in tables[0]:
            kernel, shape, pressure = key
            protocol = "after write" if pressure else "repeated"
            label = f"`{kernel}` {'×'.join(map(str, shape))} · {protocol}"
            cells = []
            for table in tables:
                v, sample = table[key]
                if metric is None:
                    cells.append(f"{v['medianUs']:.3f}")
                elif metric.startswith("dram__"):
                    cells.append(f"{sample['metrics'][metric] / 2**20:.3f}")
                else:
                    value = sample["metrics"][metric]
                    cells.append("—" if value is None else f"{value:.2f}")
            lines.append(compare.row(label, cells))
        lines.append("")
    return "\n".join(lines)


def load(paths):
    profiles = [json.loads(p.read_text()) for p in paths]
    sources = [json.loads(p.with_name(p.name.replace("ncu_", "strided_", 1)).read_text())
               for p in paths]
    return profiles, align(profiles, sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="+", type=Path)
    parser.add_argument("--csv", action="store_true")
    args = parser.parse_args()
    profiles, tables = load(args.profiles)
    if args.csv:
        csv.writer(sys.stdout).writerows(csv_rows(profiles, tables))
    else:
        print(markdown(profiles, tables), end="")
