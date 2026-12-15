"""Render aligned Blackwell evidence tables. Input order sets column order."""
import argparse
import json
from pathlib import Path

import collect


def cases(bundle):
    collect.validate(bundle)
    rows = {}
    for item in bundle["evidence"][1:]:
        v = item["values"]
        if "kernel" in v:
            key = v["kernel"], tuple(v["shape"]), v["pressureBytes"]
        else:
            key = v["copy"], (v["bytes"],), None
        if key in rows:
            raise ValueError(f"Repeated case {key}")
        rows[key] = v
    return rows


def match(bundles):
    first = bundles[0]
    tables = [cases(b) for b in bundles]
    for bundle, rows in zip(bundles[1:], tables[1:]):
        for field in ("probeSha256", "collectorSha256", "sourceSha256", "cubinSha256", "executableSha256",
                      "nvccFlags", "cudaToolkit", "computeCapability"):
            if first["environment"][field] != bundle["environment"][field]:
                raise ValueError(f"Build mismatch in {field}")
        if first["method"] != bundle["method"] or rows.keys() != tables[0].keys():
            raise ValueError("Different cases or measurement protocol")
    for bundle, rows in zip(bundles, tables):
        sms = bundle["evidence"][0]["values"]["MULTIPROCESSOR_COUNT"]
        for key, row in rows.items():
            if "kernel" not in row:
                continue
            ref = tables[0][key]
            for field in ("threads", "dynamicSmemBytes", "order", "launchesPerSample"):
                if row[field] != ref[field]:
                    raise ValueError(f"{key} differs in {field}")
            # Stream-K uses one CTA per SM on each device.
            grid = [sms, 1, 1] if key[0] == "q4_pf_nvfp4_streamk_gemm" else ref["grid"]
            if row["grid"] != grid:
                raise ValueError(f"Unexpected grid for {key}")
    return tables


def row(label, values):
    return "| " + " | ".join([label, *map(str, values)]) + " |"


def comparison(a, b):
    if a["order"] != "ABBA:A" or b["order"] != "ABBA:B":
        raise ValueError("Wrong ABBA roles")
    runs_a, runs_b = a["samplesUs"], b["samplesUs"]
    wins = sum(sum(runs_b[j:j+2]) < sum(runs_a[j:j+2]) for j in range(0, 16, 2))
    reduction = 100 * (1 - b["medianUs"] / a["medianUs"])
    return f"{reduction:+.2f}% ({wins}/8)"


def markdown(bundles):
    tables = match(bundles)
    envs = [b["environment"] for b in bundles]
    names = [e["gpu"].removeprefix("NVIDIA ").removeprefix("GeForce ").removesuffix(" Blackwell")
             for e in envs]
    attrs = [b["evidence"][0]["values"] for b in bundles]
    lines = []

    def header(label):
        lines.extend([row(label, names), row("---", ["---:"] * len(names))])

    header("Device or transfer")
    lines.append(row("Driver", [e["driverVersion"] for e in envs]))
    lines.append(row("SMs", [a["MULTIPROCESSOR_COUNT"] for a in attrs]))
    lines.append(row("L2 (MiB)", [a["L2_CACHE_SIZE"] >> 20 for a in attrs]))
    lines.append(row("Max CTAs/SM", [a["MAX_BLOCKS_PER_MULTIPROCESSOR"] for a in attrs]))
    lines.append(row("Reserved bytes/CTA", [a["RESERVED_SHARED_MEMORY_PER_BLOCK"] for a in attrs]))
    lines.append(row("Memory bus (bits)", [a["GLOBAL_MEMORY_BUS_WIDTH"] for a in attrs]))
    links = [e["after"] for e in envs]
    lines.append(row("PCIe after run", [f"Gen {a['pcie.link.gen.current']} ×{a['pcie.link.width.current']}"
                                        for a in links]))
    for key in tables[0]:
        if key[2] is None:
            label = f"{key[0]} {key[1][0] >> 20} MiB"
            lines.append(row(label + " payload (GB/s)", [f"{t[key]['payloadGBps']:.2f}" for t in tables]))
            if key[0] == "D2D":
                lines.append(row(label + " read + write (GB/s)",
                                 [f"{t[key]['readPlusWriteGBps']:.2f}" for t in tables]))

    for pressure in (0, 128 << 20):
        title = "Repeated inputs" if not pressure else "Single launch after a separate 128 MiB write"
        lines.extend(["", f"### {title}", ""])
        header("Kernel and shape (µs per launch)")
        for key in tables[0]:
            kernel, shape, size = key
            if size == pressure:
                label = f"`{kernel}` {'×'.join(map(str, shape))}"
                lines.append(row(label, [f"{t[key]['medianUs']:.2f}" for t in tables]))

    lines.extend(["", "### Median latency reduction and paired wins", ""])
    header("B relative to A")
    for key, v in tables[0].items():
        if v.get("order") != "ABBA:A":
            continue
        symbol, shape, pressure = key
        if symbol == "q38_q4_gemv_2560":
            other = symbol + "_r2"
            label = f"R2 vs R1, {shape[1]} rows, " + ("after write" if pressure else "repeated")
        elif symbol == "q38_prefill_i8_gemm_128":
            other = "q38_prefill_i8_gemm_64x128"
            label = "INT8 64×128 vs 128×128"
        else:
            raise ValueError(f"Unknown comparison {symbol}")
        lines.append(row(label, [comparison(t[key], t[other, shape, pressure]) for t in tables]))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    print(markdown([json.loads(path.read_text()) for path in parser.parse_args().files]))
