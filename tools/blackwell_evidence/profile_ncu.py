"""Collect matched Nsight Compute samples for the corrected Blackwell timing suite."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import collect


STALLS = ("long_scoreboard", "short_scoreboard", "barrier", "wait", "not_selected",
          "math_pipe_throttle", "mio_throttle", "lg_throttle", "no_instruction",
          "dispatch_stall", "tex_throttle", "drain", "membar", "misc")
METRICS = ("dram__bytes_op_read.sum", "dram__bytes_op_write.sum",
           "lts__t_sectors_lookup_hit.sum", "lts__t_sectors_lookup_miss.sum",
           "lts__t_sector_hit_rate.pct", "sm__warps_active.avg.pct_of_peak_sustained_active",
           *(f"smsp__warp_issue_stalled_{s}_per_warp_active.pct" for s in STALLS))
# Pin launch ordering: one check + 12 warmups, then 16 samples of 10
# launches (repeated) or one (after-write), counted separately per symbol.
PROBE_SHA = "c019fdc715a2853f354c3ae25817072d11193623daa803b06dbeaa1d4baa4427"


def batches(reference):
    collect.validate(reference)
    cursors, groups = {}, {}
    for e in reference["evidence"]:
        if e["kind"] != "cuda_event_kernel":
            continue
        v = e["values"]
        name = v["kernel"]
        first = cursors.get(name, 0) + 1 + reference["method"]["warmupLaunches"] + 1
        cursors[name] = first - 1 + v["launchesPerSample"] * len(v["samplesUs"])
        groups.setdefault(first, []).append(e)
    if {i: len(g) for i, g in groups.items()} != {14: 13, 187: 2, 216: 2, 245: 2, 274: 2}:
        raise ValueError("Launch protocol changed")
    return groups


# Per-launch resource demands and device-wide rates in each unit's own cycles.
RESOURCES = {
    "sm__inst_executed": "inst",
    "sm__inst_executed_pipe_lsu": "inst",
    "sm__ops_path_tensor_op_imma_src_int8_sparsity_off": "",
    "sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off": "",
    "sm__ops_path_tensor_src_fp4_dst_fp32_sparsity_off": "",
    "sm__pipe_tensor_cycles_active": "cycle",
    "l1tex__t_sectors": "sector",
    "lts__t_sectors": "sector",
    "dram__bytes": "byte",
}
RESOURCE_UNITS = {
    **{name + ".sum": unit for name, unit in RESOURCES.items()},
    **{name + ".sum.peak_sustained": unit + "/cycle" if unit in ("inst", "sector", "byte") else ""
       for name, unit in RESOURCES.items()},
    **{unit + "__cycles_elapsed.avg.per_second": "hz" for unit in ("sm", "lts", "dram")},
    "dram__bytes_op_read.sum": "byte",
    "gpu__time_duration.sum": "ns",
}


def read_metrics(path, group, resources=False):
    # NCU interleaves progress, units and CSV. Keep only approved numeric
    # counters and launch geometry, never raw host/process/device metadata.
    lines = list(csv.reader(path.read_text().splitlines()))
    if any(r and r[0].startswith("==ERROR==") for r in lines):
        raise ValueError("NCU reported an error")
    headers, = [i for i, r in enumerate(lines) if r[:1] == ["ID"]]
    cols, units = lines[headers:headers+2]
    rows = [dict(zip(cols, r, strict=True)) for r in lines[headers+2:] if r and r[0].isdigit()]
    if len(rows) != len(group):
        raise ValueError("Unexpected number of profiled launches")
    by_name = {r["Kernel Name"]: r for r in rows}
    result = {}
    for source in group:
        v = source["values"]
        r = by_name[v["kernel"]]
        grid = [int(r[f"launch__grid_dim_{d}"]) for d in "xyz"]
        block = [int(r[f"launch__block_dim_{d}"]) for d in "xyz"]
        if grid != v["grid"] or block != [v["threads"], 1, 1] or r["CC"] != "12.0":
            raise ValueError(f"Launch mismatch for {v['kernel']}")
        metrics, rejected = {}, {}
        if resources:
            for key, unit in RESOURCE_UNITS.items():
                if units[cols.index(key)] != unit:
                    raise ValueError(f"Unexpected units for {key}: {units[cols.index(key)]}")
                val = float(r[key])
                if not math.isfinite(val) or val < 0 or (unit != "hz" and not val.is_integer()):
                    raise ValueError(f"Invalid {key}: {val}")
                metrics[key] = val if unit == "hz" else int(val)
            result[source["evidenceId"]] = dict(metrics=metrics)
            continue
        for key in METRICS:
            unit = "byte" if key.startswith("dram__") else "sector" if key.endswith(".sum") else "%"
            if units[cols.index(key)] != unit:
                raise ValueError(f"Unexpected units for {key}")
            value = int(r[key]) if unit != "%" else float(r[key])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {key}: {value}")
            if unit == "%" and value > 100:
                # Multipass ratios for short launches may fall outside the physical range.
                rejected[key] = value
                print("Out of range", v["kernel"], key, value, flush=True)
                metrics[key] = None
            else:
                metrics[key] = value
        result[source["evidenceId"]] = dict(metrics=metrics, rejectedRatios=rejected)
    return result


def profile(index, reference, folder, out, resources=False):
    env = reference["environment"]
    if env["executableSha256"] != PROBE_SHA or collect.digest(folder / "probe") != PROBE_SHA:
        raise ValueError("Unknown probe executable or launch schedule")
    for model in collect.MODULES:
        if env["cubinSha256"][model] != collect.digest(folder / (model + ".cubin")):
            raise ValueError("Cubin mismatch")
    with open(f"/tmp/gpu{index}.lock", "a") as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu, driver, mem, uuid = collect.query(index, "name,driver_version,memory.total,uuid")
        if ((gpu, driver, int(mem)) != (env["gpu"], env["driverVersion"], env["memoryMiB"])
                or not uuid.startswith("GPU-") or int(collect.snapshot(index)["utilization.gpu"]) > 5):
            raise RuntimeError("Wrong device, driver or busy GPU")
        run_env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid, LC_ALL="C")
        ncu = re.search(r"Version ([0-9.]+)", collect.output("ncu", "--version", env=run_env))[1]
        now = datetime.now(timezone.utc)
        args = ["--config-file", "off", "--clock-control", "none", "--cache-control", "none",
                "--replay-mode", "application", "--app-replay-match", "grid",
                "--kernel-name-base", "function", "--page", "raw", "--csv", "--print-units", "base"]
        names = RESOURCE_UNITS if resources else METRICS
        samples = []
        for ordinal, group in batches(reference).items():
            path = Path(tmp) / f"{ordinal}.csv"
            regex = "^(" + "|".join(e["values"]["kernel"] for e in group) + ")$"
            cmd = ["ncu", *args, "--kernel-id", f"::regex:{regex}:{ordinal}",
                   "--metrics", ",".join(names), "--log-file", str(path), "./probe"]
            print(gpu, "invocation", ordinal, flush=True)
            run = subprocess.run(cmd, cwd=folder, env=run_env, text=True, capture_output=True, timeout=180)
            if run.returncode:
                raise RuntimeError(f"NCU failed with {run.returncode}: {run.stderr[-300:]}")
            metrics = read_metrics(path, group, resources)
            for src in group:
                key, v = src["evidenceId"], src["values"]
                samples.append(dict(evidenceId=f"ncu_{now.strftime('%Y%m%dT%H%M%S')}_{key}",
                                    sourceEvidenceId=key, kernel=v["kernel"], shape=v["shape"],
                                    pressureBytes=v["pressureBytes"], invocation=ordinal,
                                    **metrics[key]))
        data = dict(schemaVersion=1, kind="ncu_application_replay", capturedUtc=now.isoformat(),
                    sourceBundleId=reference["bundleId"], gpu=gpu, driverVersion=driver,
                    executableSha256=PROBE_SHA, cubinSha256=env["cubinSha256"], ncuVersion=ncu,
                    ncuOptions=args, samples=samples)
        if resources:
            sm, mem_clock = collect.query(index, "clocks.max.sm,clocks.max.memory")
            data.update(kind="ncu_resource_replay", maxSmMHz=int(sm), maxMemoryMHz=int(mem_clock))
        out.mkdir(exist_ok=True, parents=True)
        with (out / ("ncu_" + reference["bundleId"] + ".v1.json")).open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resources", action="store_true", help="Capture workload and peak rates")
    a = ap.parse_args()
    if a.index < 0:
        ap.error("Invalid physical device index")
    profile(a.index, json.loads(a.reference.read_text()), a.folder.resolve(), a.out, a.resources)
