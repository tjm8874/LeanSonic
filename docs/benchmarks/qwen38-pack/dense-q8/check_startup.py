"""Time a fresh native q38_stream process up to its ready message, then quit."""
import argparse
import json
from pathlib import Path
import subprocess
import time


def measure(binary, model, log):
    with log.open("x") as diagnostics:
        start = time.monotonic_ns()
        with subprocess.Popen(
            [str(binary), str(model), "256"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=diagnostics, text=True,
        ) as proc:
            try:
                for line in proc.stdout:
                    if line.strip() == "READY 256":
                        elapsed = (time.monotonic_ns() - start) / 1e6
                        break
                else:
                    raise RuntimeError("engine exited before READY")
                proc.communicate("QUIT\n", timeout=90)
                if proc.returncode:
                    raise RuntimeError(f"engine exited with {proc.returncode}")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    lines = [s.partition("| Experts: ")[2] for s in log.read_text().splitlines() if "| Experts: " in s]
    if len(lines) != 1:
        raise ValueError("missing or ambiguous placement record")
    return dict(launch_to_ready_ms=elapsed, placement=lines[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.binary, args.model, args.log)))
