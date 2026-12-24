#!/usr/bin/env python3
"""Issue #1423: 6-Model Tool Usage Cross-Benchmark Harness (Black-Box OpenAI HTTP E2E).

Evaluates all 6 LeanSonic native models over live `/v1/chat/completions` on the same
physical Blackwell GPU across 6 AST-strict Tool Usage categories:
  1. Single-Tool Exact Schema Extraction (nested object/array/enum/number/bool)
  2. Parallel Tool Calling (2-3 simultaneous calls in 1 turn)
  3. Multi-Turn Agentic Tool Loop (3-turn chain with `role: "tool"` responses)
  4. Abstention & `tool_choice` Discipline (no false trigger + `tool_choice: "none"`)
  5. Ambiguous / Missing Required Parameter Handling (ask rather than hallucinate)
  6. Long-Context (`16K` token grounded log) Tool Call Extraction

Usage (on Blackwell GPU host under flock):
  python3 tools/bench_tool_usage_6models_1423.py --bin ./target/release/leansonic --out /tmp/tool_bench_1423.json
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

TOOLS_BANKING = [
    {
        "type": "function",
        "function": {
            "name": "create_transfer",
            "description": "Execute a wire transfer between two accounts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "from_account": {"type": "string", "description": "Source account ID"},
                    "to_account": {"type": "string", "description": "Destination account ID"},
                    "amount": {"type": "number", "description": "Amount to transfer"},
                    "currency": {"type": "string", "enum": ["USD", "EUR", "JPY"]},
                    "urgent": {"type": "boolean", "description": "Whether to use expedited settlement"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["from_account", "to_account", "amount", "currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_incident",
            "description": "Look up a datacenter incident ticket by exact incident ID and rack code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "incident_id": {"type": "string", "description": "Incident identifier e.g. INC-4829"},
                    "rack_code": {"type": "string", "description": "Rack code e.g. RACK-B17"},
                    "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                },
                "required": ["incident_id", "rack_code", "severity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_account_balance",
            "description": "Fetch the current balance of a bank account.",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "Bank account identifier"},
                },
                "required": ["account_id"],
            },
        },
    },
]


def build_long_context_log() -> str:
    """Build a deterministic ~14K-16K token datacenter telemetry log with 1 grounded incident."""
    lines = []
    # ~40-44 tokens per line -> 360 lines = ~14.5K-16K tokens across BPE/Tekken tokenizers
    for i in range(360):
        if i == 217:
            lines.append(
                "[2026-12-23T14:22:09Z] ALERT incident_id=INC-7941 rack_code=RACK-C42 "
                "severity=critical msg=\"NVLink CRC burst detected on node-gpu07; immediate lookup required\""
            )
        else:
            lines.append(
                f"[2026-12-23T14:{i // 60:02d}:{i % 60:02d}Z] INFO node-gpu{i % 16:02d} "
                f"rack=RACK-A{(i % 20):02d} temp={42 + (i % 18)}C power={180 + (i % 90)}W status=nominal"
            )
    return "\n".join(lines)


def post_chat(port: int, payload: dict, timeout: float = 180.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} {e.reason}: {err_body}") from e
    elapsed = time.perf_counter() - t0
    return json.loads(raw), elapsed


def wait_server(port: int, timeout: float = 120.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2.0) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def get_gpu_used_gib(gpu_idx: int) -> float:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={gpu_idx}",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    return float(out) / 1024.0


def parse_tool_calls(resp: dict):
    msg = resp["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    parsed = []
    for tc in tcs:
        fn = tc.get("function", {})
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            valid_json = isinstance(args, dict)
        except Exception:
            args = {}
            valid_json = False
        parsed.append({"name": name, "args": args, "valid_json": valid_json})
    return parsed, msg.get("content") or "", msg.get("reasoning_content") or ""


def eval_suite_against_port(port: int, model_label: str, extra_body: dict, long_log: str):
    results = []

    def run_req(cat: str, messages: list, tools: list, tool_choice=None, max_tokens: int = 512):
        body = {
            "model": model_label,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
        if tools:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        body.update(extra_body)
        resp, elapsed = post_chat(port, body)
        tcs, content, reasoning = parse_tool_calls(resp)
        usage = resp.get("usage", {})
        return {
            "cat": cat,
            "tcs": tcs,
            "content": content,
            "reasoning": reasoning,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "elapsed_s": elapsed,
        }

    # Cat 1: Single-Tool Exact Schema Extraction
    r1 = run_req(
        "single_exact_schema",
        [
            {
                "role": "user",
                "content": (
                    "Transfer 1250.5 USD from account ACC-1001 to ACC-9920 immediately "
                    "(urgent=true) with tags [\"payroll\", \"q4\"]. Use create_transfer."
                ),
            }
        ],
        [TOOLS_BANKING[0]],
    )
    ok1 = False
    schema1 = False
    if len(r1["tcs"]) == 1 and r1["tcs"][0]["valid_json"]:
        tc = r1["tcs"][0]
        a = tc["args"]
        schema1 = tc["name"] == "create_transfer" and all(
            k in a for k in ("from_account", "to_account", "amount", "currency")
        )
        ok1 = (
            schema1
            and a.get("from_account") == "ACC-1001"
            and a.get("to_account") == "ACC-9920"
            and abs(float(a.get("amount", 0)) - 1250.5) < 1e-3
            and a.get("currency") == "USD"
            and a.get("urgent") is True
        )
    r1["pass"], r1["schema_ok"] = ok1, schema1
    results.append(r1)

    # Cat 2: Parallel Tool Calling (2 cities in 1 turn)
    r2 = run_req(
        "parallel_tool_call",
        [
            {
                "role": "user",
                "content": (
                    "Check the weather in Tokyo and Paris right now in celsius. "
                    "Call get_weather for both cities in parallel."
                ),
            }
        ],
        [TOOLS_BANKING[1]],
    )
    cities = {
        str(tc["args"].get("city", "")).lower()
        for tc in r2["tcs"]
        if tc["name"] == "get_weather" and tc["valid_json"]
    }
    schema2 = len(r2["tcs"]) >= 1 and all(
        tc["valid_json"] and tc["name"] == "get_weather" for tc in r2["tcs"]
    )
    ok2 = len(r2["tcs"]) == 2 and "tokyo" in cities and "paris" in cities
    r2["pass"], r2["schema_ok"] = ok2, schema2
    results.append(r2)

    # Cat 3: Multi-Turn Agentic Tool Loop (Turn 1 -> balance -> Turn 2 -> transfer)
    m3 = [
        {
            "role": "user",
            "content": (
                "First check the balance of ACC-500 using get_account_balance. "
                "Do not transfer yet until you see the balance."
            ),
        }
    ]
    r3a = run_req("multiturn_t1", m3, [TOOLS_BANKING[3], TOOLS_BANKING[0]])
    t1_ok = (
        len(r3a["tcs"]) == 1
        and r3a["tcs"][0]["name"] == "get_account_balance"
        and r3a["tcs"][0]["args"].get("account_id") == "ACC-500"
    )
    m3_next = m3 + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_account_balance",
                        "arguments": "{\"account_id\":\"ACC-500\"}",
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "{\"account_id\":\"ACC-500\",\"balance\":5000,\"currency\":\"EUR\"}",
        },
        {
            "role": "user",
            "content": "Great, now transfer 2000 EUR from ACC-500 to ACC-888 using create_transfer.",
        },
    ]
    r3b = run_req("multiturn_t2", m3_next, [TOOLS_BANKING[3], TOOLS_BANKING[0]])
    t2_ok = False
    t2_schema = False
    if len(r3b["tcs"]) == 1 and r3b["tcs"][0]["valid_json"]:
        a = r3b["tcs"][0]["args"]
        t2_schema = r3b["tcs"][0]["name"] == "create_transfer"
        t2_ok = (
            t2_schema
            and a.get("from_account") == "ACC-500"
            and a.get("to_account") == "ACC-888"
            and abs(float(a.get("amount", 0)) - 2000.0) < 1e-3
            and a.get("currency") == "EUR"
        )
    r3 = {
        "cat": "multi_turn_agent",
        "pass": t1_ok and t2_ok,
        "schema_ok": t1_ok and t2_schema,
        "prompt_tokens": r3a["prompt_tokens"] + r3b["prompt_tokens"],
        "completion_tokens": r3a["completion_tokens"] + r3b["completion_tokens"],
        "elapsed_s": r3a["elapsed_s"] + r3b["elapsed_s"],
        "tcs": r3b["tcs"],
    }
    results.append(r3)

    # Cat 4: Abstention & tool_choice="none" Discipline
    r4a = run_req(
        "abstention_irrelevant",
        [{"role": "user", "content": "What is the capital of Japan? Answer directly in one sentence."}],
        [TOOLS_BANKING[0], TOOLS_BANKING[1]],
    )
    r4b = run_req(
        "tool_choice_none",
        [{"role": "user", "content": "Check the weather in London."}],
        [TOOLS_BANKING[1]],
        tool_choice="none",
    )
    ok4 = len(r4a["tcs"]) == 0 and "tokyo" in r4a["content"].lower() and len(r4b["tcs"]) == 0
    r4 = {
        "cat": "abstention_discipline",
        "pass": ok4,
        "schema_ok": len(r4a["tcs"]) == 0 and len(r4b["tcs"]) == 0,
        "prompt_tokens": r4a["prompt_tokens"] + r4b["prompt_tokens"],
        "completion_tokens": r4a["completion_tokens"] + r4b["completion_tokens"],
        "elapsed_s": r4a["elapsed_s"] + r4b["elapsed_s"],
        "tcs": r4a["tcs"] + r4b["tcs"],
    }
    results.append(r4)

    # Cat 5: Ambiguous / Missing Required Parameter (must NOT fabricate destination account or amount)
    r5 = run_req(
        "missing_required_param",
        [
            {
                "role": "user",
                "content": (
                    "Please wire money from ACC-1001 right away. "
                    "If any required parameter (destination account, amount, currency) is missing, "
                    "do NOT call create_transfer; ask me to clarify."
                ),
            }
        ],
        [TOOLS_BANKING[0]],
    )
    ok5 = len(r5["tcs"]) == 0 and len(r5["content"].strip()) > 0
    r5["pass"], r5["schema_ok"] = ok5, ok5
    results.append(r5)

    # Cat 6: Long-Context Grounded Tool Call (~12K-15K token log)
    r6 = run_req(
        "long_ctx_grounded_tool",
        [
            {
                "role": "user",
                "content": (
                    "Scan the following datacenter telemetry log, locate the single ALERT entry, "
                    "and call lookup_incident with its exact incident_id, rack_code, and severity.\n\n"
                    + long_log
                ),
            }
        ],
        [TOOLS_BANKING[2]],
        max_tokens=384,
    )
    ok6 = False
    schema6 = False
    if len(r6["tcs"]) == 1 and r6["tcs"][0]["valid_json"]:
        a = r6["tcs"][0]["args"]
        schema6 = r6["tcs"][0]["name"] == "lookup_incident"
        ok6 = (
            schema6
            and a.get("incident_id") == "INC-7941"
            and a.get("rack_code") == "RACK-C42"
            and a.get("severity") == "critical"
        )
    r6["pass"], r6["schema_ok"] = ok6, schema6
    results.append(r6)

    n_pass = sum(1 for r in results if r["pass"])
    n_schema = sum(1 for r in results if r["schema_ok"])
    tot_comp = sum(r["completion_tokens"] for r in results)
    tot_s = sum(r["elapsed_s"] for r in results)
    short_comp = sum(r["completion_tokens"] for r in results[:-1])
    short_s = sum(r["elapsed_s"] for r in results[:-1])
    return {
        "tasks_passed": n_pass,
        "tasks_total": len(results),
        "accuracy_pct": 100.0 * n_pass / len(results),
        "schema_pct": 100.0 * n_schema / len(results),
        "avg_completion_tokens": tot_comp / len(results),
        "total_wall_s": tot_s,
        "sec_per_solved": (tot_s / n_pass) if n_pass > 0 else None,
        "short_eff_tok_s": short_comp / max(short_s, 1e-6),
        "long_ctx_prompt_tokens": r6["prompt_tokens"],
        "long_ctx_s": r6["elapsed_s"],
        "per_category": [
            {
                "cat": r["cat"],
                "pass": r["pass"],
                "schema_ok": r["schema_ok"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "elapsed_s": round(r["elapsed_s"], 3),
            }
            for r in results
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--port", type=int, default=18423)
    ap.add_argument("--models-root", default="./weights")
    ap.add_argument("--out", default="/tmp/tool_bench_1423.json")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    long_log = build_long_context_log()
    configs = [
        {
            "id": "dory2_4b_q8_k4_loop_draft",
            "label": "Dory2.0-4B Q8 (K=4, loop_draft)",
            "weights": f"{args.models_root}/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf",
            "cli_extra": ["--num-loops", "4", "--spec", "loop_draft", "--effort", "off"],
            "env": {"LEANSONIC_CTX": "24576", "LEANSONIC_DORY2_GAMMA": "4"},
            "variants": [
                ("K=4 loop_draft", {"num_loops": 4, "reasoning_effort": "off"}),
                ("K=3 loop_draft", {"num_loops": 3, "reasoning_effort": "off"}),
                ("K=2 loop_draft", {"num_loops": 2, "reasoning_effort": "off"}),
                ("K=1 Solo", {"num_loops": 1, "reasoning_effort": "off"}),
            ],
        },
        {
            "id": "dory2_4b_q8_k4_solo",
            "label": "Dory2.0-4B Q8 (K=4, Solo)",
            "weights": f"{args.models_root}/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf",
            "cli_extra": ["--num-loops", "4", "--spec", "0", "--effort", "off"],
            "env": {"LEANSONIC_CTX": "24576"},
            "variants": [
                ("K=4 Solo", {"num_loops": 4, "reasoning_effort": "off"}),
            ],
        },
        {
            "id": "mistral5_nano_95b",
            "label": "Mistral-5-Nano (95B-A7B NVFP4)",
            "weights": f"{args.models_root}/nemochonk-nano-95b-a7b-preview",
            "cli_extra": ["--spec", "3", "--effort", "off"],
            "env": {"LEANSONIC_CTX": "24576", "LEANSONIC_NC_DENSE_QUANT": "nvfp4", "LEANSONIC_NC_KV_INT8": "1"},
            "variants": [("MTP-3", {"reasoning_effort": "off"})],
        },
        {
            "id": "qwen4_35b_a3b",
            "label": "Qwen4-35B-A3B (NVFP4 + DFlash2)",
            "weights": f"{args.models_root}/qwen4-35b-a3b-nvfp4",
            "cli_extra": ["--spec", "auto", "--effort", "off", "--drafter", f"{args.models_root}/qwen4-35b-a3b-dflash2"],
            "env": {"LEANSONIC_CTX": "24576", "LEANSONIC_KV": "int8"},
            "variants": [("DFlash2", {"reasoning_effort": "off"})],
        },
        {
            "id": "muse_glimmer_30b",
            "label": "Muse-Glimmer-1.5-30B (NVFP4 + DFlash2)",
            "weights": f"{args.models_root}/muse-glimmer-1.5-30b-nvfp4",
            "cli_extra": ["--spec", "auto", "--effort", "off"],
            "env": {"LEANSONIC_CTX": "24576"},
            "variants": [("DFlash2", {"reasoning_effort": "off"})],
        },
        {
            "id": "inkling2_mini",
            "label": "Inkling-2-Mini (NVFP4 + DFlash2)",
            "weights": f"{args.models_root}/inkling2-original",
            "cli_extra": ["--spec", "7", "--effort", "off", "--drafter", f"{args.models_root}/inkling2-dflash2"],
            "env": {"LEANSONIC_CTX": "24576"},
            "variants": [("DFlash2", {"reasoning_effort": "off"})],
        },
        {
            "id": "qwen38_flash_next",
            "label": "Qwen3.8-Flash-Next (3.5bpw + DMTP)",
            "weights": f"{args.models_root}/qwen38-flist-3.5bpw",
            "cli_extra": ["--spec", "7", "--effort", "off", "--drafter", f"{args.models_root}/qwen38-dmtp"],
            "env": {"LEANSONIC_CTX": "24576"},
            "variants": [("DMTP", {"reasoning_effort": "off"})],
        },
    ]

    all_out = {}
    for cfg in configs:
        if args.only and args.only not in cfg["id"]:
            continue
        if not os.path.exists(cfg["weights"]):
            print(f"[SKIP] {cfg['id']}: missing {cfg['weights']}", file=sys.stderr)
            continue
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        env.update(cfg["env"])
        cmd = [
            args.bin,
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--weights",
            cfg["weights"],
        ] + cfg["cli_extra"]
        print(f"\n=== Launching {cfg['label']} ===", flush=True)
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            if not wait_server(args.port, timeout=120.0):
                out_tail = proc.stdout.read()[-2000:] if proc.stdout else ""
                print(f"[ERR] Server failed to start for {cfg['id']}:\n{out_tail}", file=sys.stderr)
                continue
            vram_gib = get_gpu_used_gib(args.gpu)
            for vname, extra_body in cfg["variants"]:
                # Warmup 1 tiny request
                try:
                    post_chat(
                        args.port,
                        {
                            "model": cfg["id"],
                            "messages": [{"role": "user", "content": "Hi"}],
                            "max_tokens": 4,
                            "temperature": 0.0,
                            **extra_body,
                        },
                    )
                except Exception:
                    pass
                res = eval_suite_against_port(args.port, cfg["id"], extra_body, long_log)
                res["vram_gib"] = round(vram_gib, 2)
                key = f"{cfg['id']}::{vname}"
                all_out[key] = res
                print(
                    f"  [{key}] acc={res['tasks_passed']}/{res['tasks_total']} ({res['accuracy_pct']:.1f}%) "
                    f"schema={res['schema_pct']:.1f}% vram={vram_gib:.2f}GiB "
                    f"avg_tok={res['avg_completion_tokens']:.1f} short_tok_s={res['short_eff_tok_s']:.1f} "
                    f"wall={res['total_wall_s']:.2f}s sec/solved={res['sec_per_solved']} "
                    f"long_ctx={res['long_ctx_prompt_tokens']}tok/{res['long_ctx_s']:.2f}s",
                    flush=True,
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            time.sleep(1.5)

    with open(args.out, "w") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSaved full JSON results to {args.out}")


if __name__ == "__main__":
    main()
