"""Pack three resource replays per GPU and generate the reviewed Lean inputs."""
import argparse
from datetime import datetime
from decimal import Decimal, ROUND_CEILING
import json
import math
from pathlib import Path

import collect
import export_lean
import profile_ncu as ncu

ROOT = collect.ROOT
DEST = ROOT / "tools/blackwell_evidence/BlackwellFloors.lean"
RATE = ".sum.peak_sustained"
FIELDS = [k for k in ncu.RESOURCE_UNITS if not k.endswith(RATE)]
PIN = {
    "rtx_pro_5000_72gb_cc120": "c03bc2abd9b959e1398f26a8e5dc37cc18dfdf8426cb32f9666f12993e92836c",
    "rtx_pro_4500_32gb_cc120": "5b89dff1b2c5bc8bf6a6f8667dc99a0fbe9411139466702a9e3a0cfbeb925cae",
    "rtx_5070_ti_16gb_cc120": "8fd9981dc32e6ede660e6e971ad56d5c07467d6db86aa0f013f18c6f7128b0a6",
    "rtx_5060_ti_16gb_cc120": "eeff068be8639dc6707601d99978624661b5d6e90835db0f33dc73f737c3bbfa",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pack(source, base):
    """Keep all three counter vectors, with shared metadata and rates factored out."""
    name = "ncu_" + source["bundleId"] + ".v1.json"
    runs = [json.loads((base / f"run{i}" / name).read_text()) for i in (1, 2, 3)]
    shared = {k: v for k, v in runs[0].items() if k not in ("samples", "capturedUtc")}
    samples = {}
    rates = None
    for run in runs:
        require({k: v for k, v in run.items() if k not in ("samples", "capturedUtc")} == shared,
                "Changed GPU, clocks or replay options")
        require(len(run["samples"]) == 21, "Incomplete capture")
        seen = set()
        for row in run["samples"]:
            key = row["sourceEvidenceId"]
            require(key not in seen, "Duplicate sample")
            seen.add(key)
            m = row["metrics"]
            require(m.keys() == ncu.RESOURCE_UNITS.keys(), "Wrong metrics")
            peaks = {k: m[k] for k in m if k.endswith(RATE)}
            if rates is None:
                rates = peaks
            require(peaks == rates, "Changed peak rates")
            meta = {k: row[k] for k in ("kernel", "shape", "pressureBytes", "invocation")}
            sample = samples.setdefault(key, dict(**meta, launches=[]))
            require(all(sample[k] == v for k, v in meta.items()), "Launch drift")
            sample["launches"].append([row["evidenceId"], *(m[k] for k in FIELDS)])
    return dict(**shared, capturedUtc=[r["capturedUtc"] for r in runs], peaks=rates,
                columns=["evidenceId", *FIELDS], samples=samples)


def ps(us):
    return int((Decimal(str(us)) * 1000000).to_integral_value(rounding=ROUND_CEILING))


def project(sku, source, data):
    prior = json.loads((ROOT / "evidence" / ("ncu_" + source["bundleId"] + ".v1.json")).read_text())
    # This exact counter was also captured in the earlier matched NCU suite.
    prior_reads = {s["sourceEvidenceId"]: s["metrics"]["dram__bytes_op_read.sum"]
                   for s in prior["samples"]}
    for k in ("gpu", "driverVersion", "sourceBundleId", "executableSha256", "cubinSha256",
              "schemaVersion", "ncuVersion", "ncuOptions"):
        require(data[k] == prior[k], f"Scope mismatch in {k}")
    require(data["kind"] == "ncu_resource_replay" and data["columns"] == ["evidenceId", *FIELDS],
            "Wrong resource schema")
    dates = [datetime.fromisoformat(s) for s in data["capturedUtc"]]
    require(len(dates) == 3 and dates[0] < dates[1] < dates[2], "Need three distinct replays")
    require(len(data["samples"]) == 21, "Missing launch")
    sm, mem = data["maxSmMHz"], data["maxMemoryMHz"]
    require(set(data["peaks"]) == {k + RATE for k in ncu.RESOURCES}, "Incorrect rate fields")
    rates = [data["peaks"][k + RATE] for k in ncu.RESOURCES]
    require(all(type(x) is int and x > 0 for x in [sm, mem, *rates]), "Invalid resource limit")
    attr = source["evidence"][0]["values"]
    require(mem * 1000 == attr["MEMORY_CLOCK_RATE"] and
            rates[-1] * 4 == attr["GLOBAL_MEMORY_BUS_WIDTH"], "Memory domain mismatch")
    require(rates[0] == 4 * attr["MULTIPROCESSOR_COUNT"], "Issue rate mismatch")
    # Tensor activity (index 5) is retained as evidence. Count exact dense ops by type.
    cap = ", ".join(map(str, [sm, mem, *rates[:5], *rates[6:]]))
    lines = [f'  (⟨"{sku}", {cap}, .active⟩, [']
    for ordinal, group in ncu.batches(source).items():
        for e in group:
            key, v = e["evidenceId"], e["values"]
            sample = data["samples"][key]
            require(sample["invocation"] == ordinal and all(
                sample[k] == v[k] for k in ("kernel", "shape", "pressureBytes")), "Launch mismatch")
            require(len(sample["launches"]) == 3, "Incomplete sample")
            rows = []
            for stamp, values in zip(dates, sample["launches"], strict=True):
                require(values[0] == f"ncu_{stamp:%Y%m%dT%H%M%S}_{key}", "Wrong evidence ID")
                row = dict(zip(FIELDS, values[1:], strict=True))
                for k, x in row.items():
                    if k.endswith(".per_second"):
                        require(type(x) in (int, float) and math.isfinite(x) and x > 0, "Invalid clock")
                    else:
                        require(type(x) is int and x >= 0, "Invalid work count")
                for unit, mhz in (("sm", sm), ("lts", sm), ("dram", mem)):
                    require(row[unit + "__cycles_elapsed.avg.per_second"] <= mhz * 1000000,
                            f"{unit} clock exceeds the assumed ceiling")
                require(row["gpu__time_duration.sum"] > 0, "Missing duration")
                require(row["sm__inst_executed.sum"] > 0, "Missing instructions")
                for k, rate in data["peaks"].items():
                    mhz = mem if k.startswith("dram__") else sm
                    count = row[k.removesuffix(".peak_sustained")]
                    require(count * 1000 <= rate * mhz * row["gpu__time_duration.sum"],
                            f"Replay contradicts {k}")
                rows.append(row)
            counts = [min(r[k + ".sum"] for r in rows) for k in ncu.RESOURCES]
            reads = min(prior_reads[key], *(r["dram__bytes_op_read.sum"] for r in rows))
            require(all([r[k + ".sum"] for k in list(ncu.RESOURCES)[2:5]] == counts[2:5]
                        for r in rows), "Tensor work changed")
            ops = sum(counts[2:5])
            timing = [ps(v["medianUs"]), ps(min(v["samplesUs"]))]
            work = ", ".join(map(str, [*timing, *counts[:2], counts[6], counts[7], reads, ops]))
            lines.append(f'    ⟨"{key}", "resources_{key}", {work}, .active⟩,')
    lines[-1] = lines[-1][:-1] + "]),"
    return lines


def filename(source):
    return ROOT / "evidence" / ("resources_" + source["bundleId"] + ".v1.json")


def render():
    sources = export_lean.load()
    export_lean.counters(sources)
    lines = ["-- Generated by tools/blackwell_evidence/resource_evidence.py",
             "import KernelFloors", "", "namespace LeanSonic.Core.KernelFloors",
             "", "def measuredResources : Dataset := ["]
    for sku, source in zip(export_lean.SNAPSHOT, sources, strict=True):
        path = filename(source)
        require(collect.digest(path) == PIN[sku], f"Unreviewed resource evidence for {sku}")
        lines.extend(project(sku, source, json.loads(path.read_text())))
    lines[-1] = lines[-1][:-1] + "]"
    return "\n".join(lines + ["", "end LeanSonic.Core.KernelFloors", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--pack", type=Path, help="Root with run1, run2 and run3 (fresh files only)")
    args = parser.parse_args()
    if args.pack:
        for sku, source in zip(export_lean.SNAPSHOT, export_lean.load(), strict=True):
            data = pack(source, args.pack)
            project(sku, source, data)
            path = filename(source)
            with path.open("x") as f:
                json.dump(data, f, indent=2, allow_nan=False)
                f.write("\n")
            print(sku, collect.digest(path))
    elif args.check:
        require(DEST.read_text() == render(), "Lean resources differ from reviewed profiles")
    else:
        DEST.write_text(render())
