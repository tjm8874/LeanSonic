"""Build pinned LeanSonic kernels and collect GPU-scoped microbenchmarks on Linux."""
import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODULES = ("qwen38", "qwen4", "inkling2")
FLAGS = ["-std=c++17", "-arch=sm_120a", "--cubin", "-O3", "-lineinfo", "-I", "kernels"]
SOURCES = sorted([*(ROOT / "kernels/include").rglob("*.cuh"),
                  *(ROOT / f"kernels/{x}_sm120.cu" for x in
                    (*MODULES, "qwen38_prefill", "qwen38_qsa", "qwen38_gdn_wy", "qwen38_loop"))])
SKUS = {"RTX 5070 Ti": "rtx_5070_ti", "RTX 5060 Ti": "rtx_5060_ti",
        "RTX PRO 6000": "rtx_pro_6000", "RTX PRO 5000": "rtx_pro_5000",
        "RTX PRO 4500": "rtx_pro_4500"}
KERNELS = (
    "q38_q4_gemv_2560", "q38_q4_gemv_2560_r2", "q38_q4_gemv_2560_b2",
    "q38_q4_gemv_2560_b4", "q38_prefill_i8_gemm_128", "q38_prefill_i8_gemm_64x128",
    "q4_pf_bf16_gemm_tc_128x128", "q4_pf_nvfp4_streamk_gemm", "q4_mtp_rmsnorm",
    "q4_mtp_fuse_hc", "q4_mtp_embed_f32", "ink2_quant_mxfp8_b", "ink2_quant_q8_16_2t_b",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def source_info():
    files = {str(p.relative_to(ROOT)): digest(p) for p in SOURCES}
    if (HERE / "revision.json").exists():
        info = json.loads((HERE / "revision.json").read_text())
        if info["files"] != files or not re.fullmatch("[a-f0-9]{40}", info["commit"]):
            raise ValueError("Kernel archive mismatch")
        return info
    commit = output("git", "rev-parse", "HEAD", cwd=ROOT)
    for path, sha in files.items():
        raw = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Uncommitted kernel input: {path}")
    return {"files": files, "commit": commit}


def build(folder):
    info = source_info()
    nvcc = Path(shutil.which("nvcc")).resolve()
    toolkit = re.search(r"\bV(\d+\.\d+\.\d+)", output(nvcc, "--version"))[1]
    subprocess.run(["g++", "-std=c++17", "-O2", "-I", nvcc.parents[1] / "include",
                    HERE / "probe.cpp", "-l:libcuda.so.1", "-o", folder / "probe"], check=True)
    cubins = {}
    for model in MODULES:
        dest = folder / (model + ".cubin")
        subprocess.run([nvcc, *FLAGS, f"kernels/{model}_sm120.cu", "-o", dest], cwd=ROOT, check=True)
        cubins[model] = digest(dest)
    if source_info() != info:
        raise RuntimeError("Kernel sources changed while compiling")
    return dict(leansonicBaseCommit=info["commit"], cudaToolkit=toolkit, nvccFlags=FLAGS,
                sourceSha256=info["files"], cubinSha256=cubins, probeSha256=digest(HERE / "probe.cpp"),
                collectorSha256=digest(HERE / "collect.py"), executableSha256=digest(folder / "probe"))


def query(index, fields):
    line = output("nvidia-smi", "-i", str(index), "--query-gpu=" + fields,
                  "--format=csv,noheader,nounits")
    return [x.strip() for x in line.split(",")]


def snapshot(index):
    fields = "utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem,pstate,pcie.link.gen.current,pcie.link.width.current"
    return dict(zip(fields.split(","), query(index, fields)))


def summarize(row):
    times = row["samplesUs"]
    if len(times) != 16 or not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("Invalid CUDA event times")
    mid = statistics.median(times)
    row["medianUs"] = round(mid, 7)
    row["madUs"] = round(statistics.median(abs(t - mid) for t in times), 7)
    if "copy" in row:
        row["payloadGBps"] = round(row["bytes"] / mid / 1000, 4)
        if row["copy"] == "D2D":
            row["readPlusWriteGBps"] = round(2 * row["bytes"] / mid / 1000, 4)
    return row


def checks(folder, env, diagnostics):
    result = {"output": "full synthetic output checked before timing",
              "memcheck": "not_run", "ncu": "not_run"}
    if diagnostics:
        run = subprocess.run(["compute-sanitizer", "--tool", "memcheck", "--padding", "65536",
                              "--error-exitcode", "77", "./probe", "--once"], env=env,
                             cwd=folder, text=True, capture_output=True, check=True)
        if "ERROR SUMMARY: 0 errors" not in run.stderr + run.stdout:
            raise RuntimeError("Missing clean memcheck summary")
        result["memcheck"] = "0 errors (--padding 65536)"
        if shutil.which("ncu"):
            run = subprocess.run(["ncu", "--launch-count", "1", "--metrics", "gpu__time_duration.sum",
                                  "./probe", "--once"], env=env, cwd=folder, text=True, capture_output=True)
            result["ncu"] = ("ERR_NVGPUCTRPERM" if "ERR_NVGPUCTRPERM" in run.stderr + run.stdout
                             else "access_test_failed" if run.returncode else "access_test_passed")
    return result


def collect(folder, build_info, index, expected, diagnostics):
    with open(f"/tmp/gpu{index}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu, driver, mem, uuid = query(index, "name,driver_version,memory.total,uuid")
        if expected not in gpu or not uuid.startswith("GPU-"):
            raise ValueError("Unexpected device")
        sku = SKUS[expected] + f"_{round(int(mem)/1024)}gb_cc120"
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid)
        before = snapshot(index)
        if int(before["utilization.gpu"]) > 5:
            raise RuntimeError("GPU busy")
        tests = checks(folder, env, diagnostics)
        # Discard a complete pass before collecting the recorded pass.
        output("./probe", cwd=folder, env=env, stderr=subprocess.DEVNULL)
        now = datetime.datetime.now(datetime.timezone.utc)
        raw = output("./probe", cwd=folder, env=env)
        after = snapshot(index)
    hw, *rows = map(json.loads, raw.splitlines())
    api = hw["driverApiVersion"]
    date = now.strftime("%Y%m%dT%H%M%S")
    tag = f"{sku}_drv{api}_{date}"
    scope = dict(skuId=sku, driverApiVersion=api)
    ev = [dict(evidenceId="ev_driver_attrs_" + tag, kind="driver_api_device_attributes",
               status="verified", scope=scope, values=hw["attributes"])]
    for i, row in enumerate(rows):
        name = row.get("kernel", row.get("copy"))
        if name.startswith("q38_prefill_i8_gemm_"):
            row["scaleStrides"] = [4096, 4096]
            row["scalePattern"] = "group_token_row_parity_v1"
        kind = "cuda_event_kernel" if "kernel" in row else "cuda_event_copy"
        ev.append(dict(evidenceId=f"ev_{name}_{tag}_{i}", kind=kind, status="measured",
                       scope=scope, values=summarize(row)))
    env_info = dict(build_info, os=f"{platform.system()} {platform.machine()} {platform.release()}",
                    gpu=gpu, driverVersion=driver, driverApiVersion=api, memoryMiB=int(mem),
                    computeCapability="12.0", before=before, after=after)
    bundle = dict(schemaVersion=1, bundleId="blackwell_" + tag, capturedDate=now.date().isoformat(),
                  capturedUtc=now.isoformat(), environment=env_info, checks=tests, evidence=ev,
                  method=dict(warmupLaunches=12, abbaRounds=8, copyWarmup=3,
                              discardedPasses=1, timer="CUDA events, microseconds per launch",
                              observedDramBytes=None))
    validate(bundle)
    return bundle


def validate(bundle):
    ev = bundle["evidence"]
    if len(ev) != 25 or len({e["evidenceId"] for e in ev}) != 25:
        raise ValueError("Incomplete or duplicate evidence")
    rows = [e["values"] for e in ev[1:]]
    kernels = [r for r in rows if "kernel" in r]
    if {r["kernel"] for r in kernels} != set(KERNELS) or len(kernels) != 21:
        raise ValueError("Kernel coverage changed")
    if {r["copy"] for r in rows if "copy" in r} != {"H2D", "D2H", "D2D"}:
        raise ValueError("Missing copy")
    for name in KERNELS[:2]:
        shapes = {(tuple(r["shape"]), r["pressureBytes"]) for r in kernels if r["kernel"] == name}
        expected = {((1, n, 2560), 128 << 20) for n in (4096, 8192, 16480, 32768)}
        if shapes != expected | {((1, 16480, 2560), 0)}:
            raise ValueError("Missing GEMV shape")
    if any(summarize(r.copy()) != r for r in rows):
        raise ValueError("Inconsistent statistics")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", action="append", required=True, help="nvidia-smi index=expected name substring")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--diagnostics", action="store_true", help="require memcheck and test NCU access")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        info = build(folder)
        for device in args.device:
            index, expected = device.split("=", 1)
            if not index.isdigit() or expected not in SKUS:
                p.error("Expected index=one of " + ", ".join(SKUS))
            data = collect(folder, info, int(index), expected, args.diagnostics)
            path = args.out / (data["bundleId"] + ".v1.json")
            with path.open("x") as f:
                json.dump(data, f, indent=2, allow_nan=False)
                f.write("\n")
            print(path, flush=True)


if __name__ == "__main__":
    main()
