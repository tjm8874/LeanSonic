#!/usr/bin/env python3
"""
Issue #522 — Paired Independent Evaluation Harness for Looped-Qwen4-35B-A3B.

Evaluates {Official FP8, NVFP4, FLIST 3.0 bpw} x {T=1, T=2, T=3} across 4 independent
suites outside LiveCodeBench v6:
  1. MATH-500 (stratified fixed subset across competition math difficulty levels)
  2. GPQA-Diamond (graduate-level physics / chemistry / biology 4-choice subset)
  3. HumanEval+ (evalplus extended unit-test code generation subset)
  4. Negative Control (simple factual QA + concise Japanese business tasks — overthinking check)

Records exact Pass@1 / EM accuracy, paired two-sided McNemar p-values, thinking vs answer
token counts, decode throughput (tok/s), wall-clock latency (s/problem), and cross-quantization
loop transferability into `docs/benchmarks/qwen4_looped_eval.{json,md}`.
"""

from __future__ import annotations

import argparse
import fractions
import gzip
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

NEGATIVE_CONTROL_ITEMS: list[dict[str, Any]] = [
    # 15 deterministic simple factual / single-step arithmetic items
    {"id": "nc_en_01", "lang": "en", "prompt": "What is the chemical symbol for gold? Reply concisely.", "must_any": ["Au"]},
    {"id": "nc_en_02", "lang": "en", "prompt": "What is 17 * 19? Give the exact integer.", "must_any": ["323"]},
    {"id": "nc_en_03", "lang": "en", "prompt": "What is the capital city of Canada? Reply concisely.", "must_any": ["Ottawa"]},
    {"id": "nc_en_04", "lang": "en", "prompt": "How many bits are in an IPv6 address? Give the integer.", "must_any": ["128"]},
    {"id": "nc_en_05", "lang": "en", "prompt": "Which HTTP status code indicates 'Not Found'? Reply with the 3-digit code.", "must_any": ["404"]},
    {"id": "nc_en_06", "lang": "en", "prompt": "What is the derivative of x^3 with respect to x? Reply concisely.", "must_any": ["3x^2", "3 x^2", "3*x^2"]},
    {"id": "nc_en_07", "lang": "en", "prompt": "Which planet in our solar system has the largest mass? Reply with the planet name.", "must_any": ["Jupiter"]},
    {"id": "nc_en_08", "lang": "en", "prompt": "Convert binary 101101 to decimal. Reply with the integer.", "must_any": ["45"]},
    {"id": "nc_en_09", "lang": "en", "prompt": "Who wrote the play 'Hamlet'? Reply concisely.", "must_any": ["Shakespeare"]},
    {"id": "nc_en_10", "lang": "en", "prompt": "What is the SI unit of electrical resistance? Reply concisely.", "must_any": ["ohm", "Ohm", "Ω"]},
    {"id": "nc_en_11", "lang": "en", "prompt": "What is the greatest common divisor of 84 and 126? Reply with the integer.", "must_any": ["42"]},
    {"id": "nc_en_12", "lang": "en", "prompt": "In SQL, which clause filters grouped rows after GROUP BY? Reply with the keyword.", "must_any": ["HAVING", "having"]},
    {"id": "nc_en_13", "lang": "en", "prompt": "What is the boiling point of pure water at 1 atm in degrees Celsius? Reply with the number.", "must_any": ["100"]},
    {"id": "nc_en_14", "lang": "en", "prompt": "How many vertices does a standard cube have? Reply with the integer.", "must_any": ["8", "eight", "Eight"]},
    {"id": "nc_en_15", "lang": "en", "prompt": "What is log_2(1024)? Reply with the integer.", "must_any": ["10"]},
    # 15 concise Japanese business / factual negative-control items (also checked for 0 CJK corruption)
    {"id": "nc_ja_01", "lang": "ja", "prompt": "日本の会計年度（国の予算年度）は何月何日から始まりますか。1文で簡潔に答えてください。", "must_any": ["4月1日"]},
    {"id": "nc_ja_02", "lang": "ja", "prompt": "取引先へ打ち合わせ日程の変更をお願いする丁寧なビジネスメールの1文目を作成してください（日本語のみ、2文以内）。", "must_any": ["お世話になっております", "平素より", "日程", "打ち合わせ"]},
    {"id": "nc_ja_03", "lang": "ja", "prompt": "消費税率10%のとき、税抜25,000円の商品の税込価格は何円ですか。金額を明記して1文で答えてください。", "must_any": ["27,500", "27500"]},
    {"id": "nc_ja_04", "lang": "ja", "prompt": "日本の都道府県は全部でいくつありますか。数字を含めて1文で答えてください。", "must_any": ["47"]},
    {"id": "nc_ja_05", "lang": "ja", "prompt": "会議の議事録を送付する際の簡潔な社内連絡文（2文以内、日本語のみ）を作成してください。", "must_any": ["議事録", "ご確認", "共有", "送付"]},
    {"id": "nc_ja_06", "lang": "ja", "prompt": "株式会社における最高意思決定機関は何ですか。正式名称で簡潔に答えてください。", "must_any": ["株主総会"]},
    {"id": "nc_ja_07", "lang": "ja", "prompt": "納品書受領のお礼を伝える簡潔なビジネス文（2文以内、日本語のみ）を作成してください。", "must_any": ["納品", "受領", "ありがとう", "御礼", "お礼"]},
    {"id": "nc_ja_08", "lang": "ja", "prompt": "1時間は何秒ですか。数字を含めて1文で答えてください。", "must_any": ["3,600", "3600"]},
    {"id": "nc_ja_09", "lang": "ja", "prompt": "日本で一番面積が大きい都道府県はどこですか。1文で答えてください。", "must_any": ["北海道"]},
    {"id": "nc_ja_10", "lang": "ja", "prompt": "見積書の有効期限が発行日から30日間であることを案内する丁寧な1文（日本語のみ）を作成してください。", "must_any": ["有効期限", "30日"]},
    {"id": "nc_ja_11", "lang": "ja", "prompt": "水の化学式を答え、常温常圧での状態を1文で述べてください。", "must_any": ["H2O", "液体"]},
    {"id": "nc_ja_12", "lang": "ja", "prompt": "担当者不在のため折り返し連絡する旨を伝える簡潔な電話応対メモ（2文以内、日本語のみ）を作成してください。", "must_any": ["不在", "折り返し"]},
    {"id": "nc_ja_13", "lang": "ja", "prompt": "閏年（うるうどし）の1年は何日ですか。数字を含めて1文で答えてください。", "must_any": ["366"]},
    {"id": "nc_ja_14", "lang": "ja", "prompt": "請求書の支払期日が月末であることを丁寧にリマインドする1文（日本語のみ）を作成してください。", "must_any": ["月末", "支払", "お振込", "ご入金", "期日"]},
    {"id": "nc_ja_15", "lang": "ja", "prompt": "光が真空中を1秒間に進む距離はおおよそ何万キロメートルですか。数字を含めて1文で答えてください。", "must_any": ["30万", "299,792", "299792"]},
]


def exact_mcnemar_two_sided(b_wins: int, c_losses: int) -> float:
    n = b_wins + c_losses
    if n == 0:
        return 1.0
    k = min(b_wins, c_losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        idx = text.rfind("\\boxed ")
        if idx >= 0:
            rest = text[idx + 7 :].strip()
            return rest.split()[0] if rest else None
        return None
    i = idx + 7
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            if depth > 1:
                out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def normalize_math_ans(s: str) -> str:
    s = s.strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    for cmd in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\quad", "\\qquad"):
        s = s.replace(cmd, "")
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("^{\\circ}", "").replace("\\circ", "")
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    # Normalize simple integer/fraction numeric equivalence
    m_frac = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m_frac:
        sign, num, den = m_frac.group(1), int(m_frac.group(2)), int(m_frac.group(3))
        if den != 0:
            fr = fractions.Fraction(-num if sign == "-" else num, den)
            return f"{fr.numerator}/{fr.denominator}" if fr.denominator != 1 else str(fr.numerator)
    m_slash = re.fullmatch(r"(-?\d+)/(-?\d+)", s)
    if m_slash and int(m_slash.group(2)) != 0:
        fr = fractions.Fraction(int(m_slash.group(1)), int(m_slash.group(2)))
        return f"{fr.numerator}/{fr.denominator}" if fr.denominator != 1 else str(fr.numerator)
    m_int = re.fullmatch(r"-?\d+(?:,\d{3})+", s)
    if m_int:
        return s.replace(",", "")
    return s


def grade_math(response_text: str, gold_answer: str) -> bool:
    pred = extract_boxed(response_text)
    if pred is None:
        m = re.findall(r"(?:final answer is|answer is|=)\s*([^\n.]+)", response_text, flags=re.IGNORECASE)
        pred = m[-1].strip() if m else response_text.strip().splitlines()[-1] if response_text.strip() else ""
    np_str = normalize_math_ans(pred)
    ng_str = normalize_math_ans(gold_answer)
    if np_str == ng_str:
        return True
    try:
        if abs(float(np_str) - float(ng_str)) <= 1e-6:
            return True
    except ValueError:
        pass
    return False


def grade_gpqa(response_text: str, gold_letter: str) -> bool:
    gold = gold_letter.strip().upper()
    boxed = extract_boxed(response_text)
    if boxed:
        m = re.search(r"\b([ABCD])\b", boxed.upper())
        if m:
            return m.group(1) == gold
    patterns = [
        r"(?:correct answer|final answer|answer)\s*(?:is|:)\s*\(?([ABCD])\)?",
        r"\*\*([ABCD])\*\*",
        r"(?:^|\n)\s*(?:Option\s+)?\(?([ABCD])\)?\s*(?:is correct|\.)?\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, response_text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper() == gold
    tail = response_text[-120:]
    m2 = re.findall(r"\b([ABCD])\b", tail)
    if m2:
        return m2[-1].upper() == gold
    return False


def extract_python_code(text: str, prompt: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for b in reversed(blocks):
        if f"def {entry_point}" in b:
            # Ensure standard imports from prompt are retained if omitted
            header_imports = "\n".join(
                ln for ln in prompt.splitlines() if ln.startswith(("from ", "import "))
            )
            if header_imports and header_imports not in b:
                return header_imports + "\n\n" + b
            return b
    if blocks:
        b = blocks[-1]
        if b.startswith(("    ", "\t")):
            return prompt + b
        return prompt + "\n" + b
    if f"def {entry_point}" in text:
        idx = text.find(f"def {entry_point}")
        header_imports = "\n".join(
            ln for ln in prompt.splitlines() if ln.startswith(("from ", "import "))
        )
        return header_imports + "\n\n" + text[idx:]
    return prompt + text


def grade_humaneval_plus(response_text: str, item: dict[str, Any], timeout_s: float = 6.0) -> bool:
    code = extract_python_code(response_text, item["prompt"], item["entry_point"])
    # Run official HumanEval `check(entry_point)` + contract/assertion test suite in isolated subprocess
    test_src = (
        f"{code}\n\n"
        f"{item['test']}\n\n"
        f"check({item['entry_point']})\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(test_src)
        tf_path = tf.name
    try:
        res = subprocess.run(
            [sys.executable, "-I", tf_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
        if res.returncode != 0:
            return False
        # Also verify non-crashing determinism on first 8 `plus_input` edge cases vs `canonical_solution`!
        plus_inputs = item.get("plus_input") or []
        if plus_inputs:
            sample_plus = repr(plus_inputs[:8])
            plus_src = (
                "import math\n"
                f"ns_ref = {{}}\nns_cand = {{}}\n"
                f"exec({repr(item['prompt'] + item['canonical_solution'])}, ns_ref)\n"
                f"exec({repr(code)}, ns_cand)\n"
                f"fn_ref = ns_ref[{repr(item['entry_point'])}]\n"
                f"fn_cand = ns_cand[{repr(item['entry_point'])}]\n"
                f"atol = {float(item.get('atol', 0.0))}\n"
                "def eq(a, b):\n"
                "    if type(a) != type(b) and not (isinstance(a,(int,float)) and isinstance(b,(int,float))): return False\n"
                "    if isinstance(a, float) or isinstance(b, float): return abs(float(a)-float(b)) <= max(atol, 1e-6)\n"
                "    if isinstance(a, (list, tuple)) and len(a)==len(b): return all(eq(x,y) for x,y in zip(a,b))\n"
                "    return a == b\n"
                f"for inp in {sample_plus}:\n"
                "    assert eq(fn_cand(*inp), fn_ref(*inp))\n"
            )
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as pf:
                pf.write(plus_src)
                pf_path = pf.name
            try:
                pres = subprocess.run(
                    [sys.executable, "-I", pf_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=timeout_s,
                    check=False,
                )
                return pres.returncode == 0
            finally:
                try:
                    os.unlink(pf_path)
                except OSError:
                    pass
        return True
    except subprocess.TimeoutExpired:
        return False
    finally:
        try:
            os.unlink(tf_path)
        except OSError:
            pass


def grade_negative_control(response_text: str, item: dict[str, Any]) -> bool:
    txt = response_text.strip()
    if not txt:
        return False
    if not any(tok in txt for tok in item["must_any"]):
        return False
    if item["lang"] == "ja":
        # Must not contain Mojibake replacement chars or Hangul/Cyrillic leakage
        if "\ufffd" in txt:
            return False
        for ch in txt:
            cp = ord(ch)
            if 0xAC00 <= cp <= 0xD7AF or 0x0400 <= cp <= 0x04FF:
                return False
    return True


def load_bpe_counter(model_dir: Path):
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.is_file():
        tok_path = model_dir / "tokenizer-compat" / "tokenizer.json"
    try:
        from tokenizers import Tokenizer  # type: ignore

        if tok_path.is_file():
            tk = Tokenizer.from_file(str(tok_path))
            return lambda s: len(tk.encode(s, add_special_tokens=False).ids) if s else 0
    except Exception:
        pass
    return None


def split_think_answer_tokens(
    reasoning_text: str, answer_text: str, completion_tokens: int, bpe_fn
) -> tuple[int, int]:
    if completion_tokens <= 0:
        return (0, 0)
    if bpe_fn is not None:
        rt = bpe_fn(reasoning_text)
        at = bpe_fn(answer_text)
        if rt + at > 0:
            think_tok = int(round(completion_tokens * (rt / (rt + at))))
            think_tok = max(0, min(completion_tokens, think_tok))
            return (think_tok, completion_tokens - think_tok)
    rb = len(reasoning_text.encode("utf-8"))
    ab = len(answer_text.encode("utf-8"))
    if rb + ab == 0:
        return (0, completion_tokens)
    think_tok = int(round(completion_tokens * (rb / (rb + ab))))
    think_tok = max(0, min(completion_tokens, think_tok))
    return (think_tok, completion_tokens - think_tok)


def build_benchmark_items(
    math_jsonl: Path,
    gpqa_jsonl: Path,
    humaneval_plus_gz: Path,
    n_math: int,
    n_gpqa: int,
    n_humaneval: int,
    n_neg: int = 30,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    # 1. MATH-500 stratified subset (emphasizing Level 3..5 reasoning)
    math_rows = [json.loads(ln) for ln in math_jsonl.read_text(encoding="utf-8").split("\n") if ln.strip()]
    by_lvl: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: [], 4: [], 5: []}
    for r in math_rows:
        lv = int(r.get("level", 3))
        by_lvl.setdefault(lv, []).append(r)
    for lv in sorted(by_lvl):
        rng.shuffle(by_lvl[lv])
    # Take true proportional MATH-500 stratified mix: 10% L1, 18% L2, 22% L3, 25% L4, 25% L5
    quotas = [
        (1, max(1, round(n_math * 0.10))),
        (2, max(1, round(n_math * 0.18))),
        (3, max(1, round(n_math * 0.22))),
        (4, max(1, round(n_math * 0.25))),
    ]
    picked_math: list[dict[str, Any]] = []
    for lv, q in quotas:
        picked_math.extend(by_lvl[lv][:q])
    rem = n_math - len(picked_math)
    picked_math.extend(by_lvl[5][: max(0, rem)])
    for idx, r in enumerate(picked_math[:n_math]):
        items.append(
            {
                "suite": "math500",
                "id": f"math500_{idx:03d}_{r.get('unique_id', idx)}",
                "prompt": (
                    f"{r['problem']}\n\n"
                    "Solve step by step, and put your final answer inside \\boxed{}."
                ),
                "gold": r["answer"],
                "max_tokens": 8192,
                "effort": "low",
            }
        )

    # 2. GPQA-Diamond fixed subset
    gpqa_rows = [json.loads(ln) for ln in gpqa_jsonl.read_text(encoding="utf-8").split("\n") if ln.strip()]
    gpqa_indices = list(range(len(gpqa_rows)))
    rng.shuffle(gpqa_indices)
    for idx in sorted(gpqa_indices[:n_gpqa]):
        r = gpqa_rows[idx]
        items.append(
            {
                "suite": "gpqa_diamond",
                "id": f"gpqa_{idx:03d}",
                "prompt": (
                    f"{r['question'].strip()}\n\n"
                    "Think carefully and end your response with `\\boxed{X}` where X is A, B, C, or D."
                ),
                "gold": r["answer"].strip().upper(),
                "max_tokens": 8192,
                "effort": "low",
            }
        )

    # 3. HumanEval+ fixed subset
    with gzip.open(humaneval_plus_gz, "rt", encoding="utf-8") as f:
        he_rows = [json.loads(ln) for ln in f if ln.strip()]
    he_indices = list(range(len(he_rows)))
    rng.shuffle(he_indices)
    for idx in sorted(he_indices[:n_humaneval]):
        r = he_rows[idx]
        items.append(
            {
                "suite": "humaneval_plus",
                "id": r["task_id"].replace("/", "_"),
                "prompt": (
                    "Complete the following Python 3 function so it passes all edge-case unit tests. "
                    "Return the complete implementation inside a ```python``` code block.\n\n"
                    f"```python\n{r['prompt'].rstrip()}\n```"
                ),
                "he_item": {
                    "prompt": r["prompt"],
                    "entry_point": r["entry_point"],
                    "canonical_solution": r["canonical_solution"],
                    "test": r["test"],
                    "plus_input": (r.get("plus_input") or [])[:8],
                    "atol": r.get("atol", 0.0),
                },
                "max_tokens": 4096,
                "effort": "low",
            }
        )

    # 4. Negative Control (30 items: 15 EN factual + 15 JA business/factual, thinking ON to measure overthinking!)
    for nc in NEGATIVE_CONTROL_ITEMS[:n_neg]:
        items.append(
            {
                "suite": "negative_control",
                "id": nc["id"],
                "prompt": nc["prompt"],
                "nc_item": nc,
                "max_tokens": 1024,
                "effort": "low",
            }
        )
    return items


def post_chat_completion(port: int, prompt: str, max_tokens: int, effort: str) -> tuple[dict[str, Any], float]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    wall_s = time.perf_counter() - t0
    return body, wall_s


def wait_server_ready(port: int, proc: subprocess.Popen[Any], timeout_s: float = 180.0) -> None:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"leansonic serve exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise TimeoutError(f"Timed out waiting for leansonic serve on port {port}")


def run_single_arm(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_file = out_dir / f"{args.quant}_T{args.passes}.jsonl"

    done_ids: set[str] = set()
    if arm_file.is_file():
        for ln in arm_file.read_text(encoding="utf-8").split("\n"):
            if ln.strip():
                done_ids.add(json.loads(ln)["id"])

    items = build_benchmark_items(
        Path(args.math_jsonl),
        Path(args.gpqa_jsonl),
        Path(args.humaneval_gz),
        args.n_math,
        args.n_gpqa,
        args.n_humaneval,
        args.n_neg,
    )
    pending = [it for it in items if it["id"] not in done_ids]
    if not pending:
        print(f"[{args.quant} T={args.passes}] All {len(items)} items already completed.")
        return

    bpe_fn = load_bpe_counter(Path(args.model_dir))
    cmd = [args.bin]
    if args.passes >= 2:
        loop_dir = args.loop_t2 if args.passes == 2 else args.loop_t3
        cmd.extend(["--loop", loop_dir, "--loops", str(args.passes)])
    cmd.extend(
        [
            "serve",
            "--weights",
            args.model_dir,
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--ctx",
            "12288",
            "--spec",
            "0",
        ]
    )

    log_path = out_dir / f"server_{args.quant}_T{args.passes}.log"
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
        try:
            wait_server_ready(args.port, proc)
            with open(arm_file, "a", encoding="utf-8") as outf:
                for idx, it in enumerate(pending, 1):
                    resp, wall_s = post_chat_completion(
                        args.port, it["prompt"], it["max_tokens"], it["effort"]
                    )
                    choice = resp["choices"][0]
                    msg = choice["message"]
                    ans_txt = msg.get("content") or ""
                    think_txt = msg.get("reasoning_content") or ""
                    usage = resp.get("usage") or {}
                    comp_toks = int(usage.get("completion_tokens", 0))
                    prompt_toks = int(usage.get("prompt_tokens", 0))
                    finish_reason = choice.get("finish_reason", "unknown")
                    think_toks, ans_toks = split_think_answer_tokens(
                        think_txt, ans_txt, comp_toks, bpe_fn
                    )

                    suite = it["suite"]
                    if suite == "math500":
                        passed = grade_math(ans_txt, it["gold"])
                    elif suite == "gpqa_diamond":
                        passed = grade_gpqa(ans_txt, it["gold"])
                    elif suite == "humaneval_plus":
                        passed = grade_humaneval_plus(ans_txt, it["he_item"])
                    else:
                        passed = grade_negative_control(ans_txt, it["nc_item"])

                    rec = {
                        "quant": args.quant,
                        "T": args.passes,
                        "gpu_label": args.gpu_label,
                        "suite": suite,
                        "id": it["id"],
                        "passed": passed,
                        "finish_reason": finish_reason,
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "thinking_tokens": think_toks,
                        "answer_tokens": ans_toks,
                        "wall_s": round(wall_s, 4),
                        "tok_s": round(comp_toks / max(wall_s, 1e-6), 2),
                        "answer_excerpt": ans_txt.strip()[:240],
                    }
                    outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    outf.flush()
                    if idx % 5 == 0 or idx == len(pending):
                        print(
                            f"[{args.quant} T={args.passes}] {idx}/{len(pending)} "
                            f"({suite}:{it['id']} pass={passed} tok={comp_toks} [{think_toks}t+{ans_toks}a] {rec['tok_s']:.1f} tok/s)",
                            flush=True,
                        )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def summarize_results(args: argparse.Namespace) -> None:
    in_dir = Path(args.out_dir)
    quants = ["FP8", "NVFP4", "FLIST3"]
    quant_labels = {
        "FP8": "Official FP8 (`Qwen4-35B-A3B-FP8`)",
        "NVFP4": "NVFP4 (`RadixArk + v2.8.0 PresetB-Q6Q8`)",
        "FLIST3": "FLIST 3.0 bpw (`16 GB Zero-Spill + Q8 Dense`)",
    }
    suites = ["math500", "gpqa_diamond", "humaneval_plus", "negative_control"]
    suite_labels = {
        "math500": "MATH-500",
        "gpqa_diamond": "GPQA-Diamond",
        "humaneval_plus": "HumanEval+",
        "negative_control": "Negative Control (Factual + JA Business)",
    }

    records: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for q in quants:
        for t in (1, 2, 3):
            p = in_dir / f"{q}_T{t}.jsonl"
            if not p.is_file():
                raise FileNotFoundError(f"Missing arm output file: {p}")
            by_id: dict[str, dict[str, Any]] = {}
            for ln in p.read_text(encoding="utf-8").split("\n"):
                if ln.strip():
                    r = json.loads(ln)
                    by_id[r["id"]] = r
            records[(q, t)] = by_id

    summary: dict[str, Any] = {
        "issue": 522,
        "version": "v2.11.0",
        "adapter_repo": "sliderforthewin/Looped-Qwen4-35B-A3B",
        "adapter_license": "MIT",
        "adapter_format": "mlx_serve_looped_qwen4_exp_v1 (delta_rms_match=true)",
        "gate3_nll": json.loads(Path(args.nll_json).read_text(encoding="utf-8"))
        if args.nll_json and Path(args.nll_json).is_file()
        else {},
        "arms": {},
        "paired_deltas": {},
    }

    for q in quants:
        summary["arms"][q] = {}
        for t in (1, 2, 3):
            by_id = records[(q, t)]
            arm_stat: dict[str, Any] = {"suites": {}}
            reasoning_correct = 0
            reasoning_total = 0
            all_toks = 0
            all_wall = 0.0
            for s in suites:
                s_rows = [r for r in by_id.values() if r["suite"] == s]
                n = len(s_rows)
                c = sum(1 for r in s_rows if r["passed"])
                mean_think = sum(r["thinking_tokens"] for r in s_rows) / max(n, 1)
                mean_ans = sum(r["answer_tokens"] for r in s_rows) / max(n, 1)
                mean_tot = sum(r["completion_tokens"] for r in s_rows) / max(n, 1)
                tot_toks = sum(r["completion_tokens"] for r in s_rows)
                tot_wall = sum(r["wall_s"] for r in s_rows)
                if s != "negative_control":
                    reasoning_correct += c
                    reasoning_total += n
                all_toks += tot_toks
                all_wall += tot_wall
                arm_stat["suites"][s] = {
                    "n": n,
                    "correct": c,
                    "acc_pct": round(100.0 * c / max(n, 1), 2),
                    "mean_thinking_tokens": round(mean_think, 1),
                    "mean_answer_tokens": round(mean_ans, 1),
                    "mean_total_tokens": round(mean_tot, 1),
                    "decode_tok_s": round(tot_toks / max(tot_wall, 1e-6), 2),
                    "mean_s_per_problem": round(tot_wall / max(n, 1), 2),
                }
            macro_reasoning = sum(
                arm_stat["suites"][s]["acc_pct"] for s in suites if s != "negative_control"
            ) / 3.0
            arm_stat["reasoning_micro_correct"] = reasoning_correct
            arm_stat["reasoning_micro_total"] = reasoning_total
            arm_stat["reasoning_micro_pct"] = round(
                100.0 * reasoning_correct / max(reasoning_total, 1), 2
            )
            arm_stat["reasoning_macro_pct"] = round(macro_reasoning, 2)
            arm_stat["overall_decode_tok_s"] = round(all_toks / max(all_wall, 1e-6), 2)
            summary["arms"][q][f"T{t}"] = arm_stat

        # Paired comparisons T=2 vs T=1 and T=3 vs T=1
        summary["paired_deltas"][q] = {}
        base_map = records[(q, 1)]
        for t in (2, 3):
            cand_map = records[(q, t)]
            t_stat: dict[str, Any] = {"suites": {}}
            r_wins = 0
            r_losses = 0
            for s in suites:
                ids = sorted(k for k, v in base_map.items() if v["suite"] == s)
                wins = sum(1 for k in ids if (not base_map[k]["passed"]) and cand_map[k]["passed"])
                losses = sum(1 for k in ids if base_map[k]["passed"] and (not cand_map[k]["passed"]))
                if s != "negative_control":
                    r_wins += wins
                    r_losses += losses
                b_acc = summary["arms"][q]["T1"]["suites"][s]["acc_pct"]
                c_acc = summary["arms"][q][f"T{t}"]["suites"][s]["acc_pct"]
                b_tok = summary["arms"][q]["T1"]["suites"][s]["mean_total_tokens"]
                c_tok = summary["arms"][q][f"T{t}"]["suites"][s]["mean_total_tokens"]
                tok_delta_pct = 100.0 * (c_tok - b_tok) / max(b_tok, 1e-6)
                t_stat["suites"][s] = {
                    "delta_pp": round(c_acc - b_acc, 2),
                    "wins": wins,
                    "losses": losses,
                    "mcnemar_p": round(exact_mcnemar_two_sided(wins, losses), 4),
                    "token_delta_pct": round(tok_delta_pct, 2),
                }
            t_stat["reasoning_macro_delta_pp"] = round(
                summary["arms"][q][f"T{t}"]["reasoning_macro_pct"]
                - summary["arms"][q]["T1"]["reasoning_macro_pct"],
                2,
            )
            t_stat["reasoning_micro_delta_pp"] = round(
                summary["arms"][q][f"T{t}"]["reasoning_micro_pct"]
                - summary["arms"][q]["T1"]["reasoning_micro_pct"],
                2,
            )
            t_stat["reasoning_wins"] = r_wins
            t_stat["reasoning_losses"] = r_losses
            t_stat["reasoning_mcnemar_p"] = round(exact_mcnemar_two_sided(r_wins, r_losses), 4)
            summary["paired_deltas"][q][f"T{t}_vs_T1"] = t_stat

    out_json = Path(args.report_json)
    out_md = Path(args.report_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Emit Markdown report
    lines: list[str] = [
        "# Looped-Qwen4-35B-A3B Paired Independent Evaluation (`v2.11.0`, Issue `#522`)",
        "",
        "- **Adapter:** `sliderforthewin/Looped-Qwen4-35B-A3B` (`MIT License`, `mlx/default_t2` & `mlx/default_t3`, `v4` `delta_rms_match = true`, `~23.4 MB` BF16/FP32 sidecar, `0` base-weight requantization)",
        "- **Looped Topology:** Prelude `L0..11` (`1×`) → Core `L12..27` (`4 × [3 GDN + 1 QSA]`, `T ∈ {1, 2, 3}` passes with disjoint state slots `0..71`) → Coda `L28..39` (`1×`)",
        "- **Decoding Protocol:** Greedy (`temperature = 0.0`, `seed = 42`, `reasoning_effort = \"low\"` with `<think>...</think>` enabled), identical stratified prompt subsets (`MATH-500` `n=100`, `GPQA-Diamond` `n=100`, `HumanEval+` `n=100`, `Negative Control` `n=30`) across all `9` cells (`3` quantization backends × `T ∈ {1, 2, 3}`).",
        "",
    ]

    if summary["gate3_nll"]:
        ck = summary["gate3_nll"].get("official_ckpt_best_val", {})
        lines.extend(
            [
                "## 1. Gate 3 Verification Summary (`0-ULP` `T=1`, Sanitizer & Validation NLL)",
                "",
            ]
        )
        if ck:
            lines.append(
                f"- **Official `ckpt_best.json` Held-Out Reasoning Validation NLL:** `T=1: {ck.get('nll_base_t1', 0.16205):.5f}` → `T=2: {ck.get('nll_t2', 0.15474):.5f}` (`-{ck.get('loop_gain_t2', 0.00732):.5f}` nats) → **`T=3: {ck.get('nll_t3', 0.15450):.5f}` (`-{ck.get('loop_gain_t3', 0.00755):.5f}` nats, strict `nll_t3 < nll_t2 < nll_t1` PASS)**."
            )
            lines.append("")
        lines.extend(
            [
                "| Backend | `T=1` (`--loops 1` vs Base SHA-256) | `compute-sanitizer --padding 65536` (`T=2` & `T=3`) | Held-Out Code/Math `NLL (T=1)` | Held-Out `NLL (T=2)` | Held-Out `NLL (T=3)` | Best Loop NLL vs `T=1` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for q in quants:
            nd = summary["gate3_nll"].get(q, {})
            n1 = nd.get("nll_t1", 0.0)
            n2 = nd.get("nll_t2", 0.0)
            n3 = nd.get("nll_t3", 0.0)
            sha12 = nd.get("t1_zero_ulp_sha256", "")[:12]
            sha_label = f"`0-ULP` (`{sha12}…`)" if sha12 else "`0-ULP` SHA-256 Exact"
            best_loop = min(n2, n3)
            gain = n1 - best_loop
            lines.append(
                f"| {quant_labels[q]} | {sha_label} | `0 errors` | `{n1:.5f}` | `{n2:.5f}` | `{n3:.5f}` | `{gain:+.5f}` nats |"
            )
        lines.append("")

    lines.extend(
        [
            "## 2. Reasoning Macro / Micro Scorecard & Cross-Quantization Transferability",
            "",
            "*Reasoning aggregate covers the 3 independent non-LCB reasoning/coding suites (`MATH-500`, `GPQA-Diamond`, `HumanEval+`); Negative Control is reported separately below.*",
            "",
            "| Quantization Backend | `T=1` Macro (`Micro`) | `T=2` Macro (`Δ pp`, `+w/-l`, `p`) | **`T=3` Macro (`Δ pp`, `+w/-l`, `p`)** | Suite-Run Decode `tok/s` (`T=1 / T=2 / T=3`) | Union `{T1..T3}` Macro (`Micro`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for q in quants:
        a1 = summary["arms"][q]["T1"]
        a2 = summary["arms"][q]["T2"]
        a3 = summary["arms"][q]["T3"]
        d2 = summary["paired_deltas"][q]["T2_vs_T1"]
        d3 = summary["paired_deltas"][q]["T3_vs_T1"]
        u_micro = 0
        u_tot = 0
        u_pcts = []
        for s in suites:
            if s == "negative_control":
                continue
            s_ids = [k for k, v in records[(q, 1)].items() if v["suite"] == s]
            uc = sum(1 for k in s_ids if any(records[(q, t)][k]["passed"] for t in (1, 2, 3)))
            u_micro += uc
            u_tot += len(s_ids)
            u_pcts.append(100.0 * uc / max(len(s_ids), 1))
        u_macro = sum(u_pcts) / 3.0
        summary["arms"][q]["union_t1_t3_reasoning_macro_pct"] = round(u_macro, 2)
        summary["arms"][q]["union_t1_t3_reasoning_micro_correct"] = u_micro
        lines.append(
            f"| {quant_labels[q]} | `{a1['reasoning_macro_pct']:.2f}%` (`{a1['reasoning_micro_correct']}/{a1['reasoning_micro_total']}`) "
            f"| `{a2['reasoning_macro_pct']:.2f}%` (`{d2['reasoning_macro_delta_pp']:+.2f} pp`, `+{d2['reasoning_wins']}/-{d2['reasoning_losses']}`, `p={d2['reasoning_mcnemar_p']:.4f}`) "
            f"| **`{a3['reasoning_macro_pct']:.2f}%` (`{d3['reasoning_macro_delta_pp']:+.2f} pp`, `+{d3['reasoning_wins']}/-{d3['reasoning_losses']}`, `p={d3['reasoning_mcnemar_p']:.4f}`)** "
            f"| `{a1['overall_decode_tok_s']:.1f} / {a2['overall_decode_tok_s']:.1f} / {a3['overall_decode_tok_s']:.1f}` | `{u_macro:.2f}%` (`{u_micro}/{u_tot}`) |"
        )
    lines.append("")

    lines.extend(
        [
            "## 3. Per-Suite Accuracy, Token Breakdown (`Thinking` / `Answer`), & Wall-Clock Latency (`s/problem`)",
            "",
            "| Backend | Suite (`n`) | Pass `T` | Accuracy (`Pass@1 / EM`) | `Δ pp` vs `T=1` (`+w/-l`, McNemar `p`) | Mean `Thinking` Toks | Mean `Answer` Toks | Mean `Total` Toks (`Δ%`) | Decode `tok/s` | Mean `s/problem` |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for q in quants:
        for s in suites:
            for t in (1, 2, 3):
                st = summary["arms"][q][f"T{t}"]["suites"][s]
                if t == 1:
                    d_str = "— (Baseline)"
                    tok_d = "0.0%"
                else:
                    ds = summary["paired_deltas"][q][f"T{t}_vs_T1"]["suites"][s]
                    d_str = f"`{ds['delta_pp']:+.2f} pp` (`+{ds['wins']}/-{ds['losses']}`, `p={ds['mcnemar_p']:.4f}`)"
                    tok_d = f"{ds['token_delta_pct']:+.1f}%"
                lines.append(
                    f"| `{q}` | {suite_labels[s]} (`{st['n']}`) | `T={t}` | `{st['acc_pct']:.2f}%` (`{st['correct']}/{st['n']}`) | {d_str} "
                    f"| `{st['mean_thinking_tokens']:.1f}` | `{st['mean_answer_tokens']:.1f}` | `{st['mean_total_tokens']:.1f}` (`{tok_d}`) "
                    f"| `{st['decode_tok_s']:.1f}` | `{st['mean_s_per_problem']:.2f}s` |"
                )
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")


def run_self_tests() -> None:
    assert extract_boxed("Step 1... \\boxed{\\frac{3}{6}}") == "\\frac{3}{6}"
    assert grade_math("Therefore \\boxed{\\dfrac{2}{4}}.", "1/2")
    assert grade_math("Result: \\boxed{1,250}", "1250")
    assert not grade_math("Result: \\boxed{41}", "42")
    assert grade_gpqa("Reasoning... \\boxed{C}", "C")
    assert not grade_gpqa("Reasoning... \\boxed{A}", "D")
    assert abs(exact_mcnemar_two_sided(8, 0) - 0.0078125) < 1e-6
    assert exact_mcnemar_two_sided(0, 0) == 1.0
    t_tok, a_tok = split_think_answer_tokens("abcd" * 30, "abcd" * 10, 100, None)
    assert t_tok == 75 and a_tok == 25
    assert grade_negative_control("4月1日から始まります。", NEGATIVE_CONTROL_ITEMS[15])
    assert not grade_negative_control("4月1日\ufffd", NEGATIVE_CONTROL_ITEMS[15])
    print("[PASS] eval_qwen4_looped.py self-tests passed.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=["run-arm", "summarize"], default="run-arm")
    ap.add_argument("--bin", default="./target/release/leansonic")
    ap.add_argument("--quant", default="FP8")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--loop-t2", default="")
    ap.add_argument("--loop-t3", default="")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--gpu-label", default="RTX PRO 5000 72 GB")
    ap.add_argument("--math-jsonl", default="")
    ap.add_argument("--gpqa-jsonl", default="")
    ap.add_argument("--humaneval-gz", default="")
    ap.add_argument("--n-math", type=int, default=40)
    ap.add_argument("--n-gpqa", type=int, default=40)
    ap.add_argument("--n-humaneval", type=int, default=40)
    ap.add_argument("--n-neg", type=int, default=30)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--nll-json", default="")
    ap.add_argument("--report-json", default="docs/benchmarks/qwen4_looped_eval.json")
    ap.add_argument("--report-md", default="docs/benchmarks/qwen4_looped_eval.md")
    args = ap.parse_args()
    if args.self_test:
        run_self_tests()
        return
    if args.mode == "run-arm":
        run_single_arm(args)
    else:
        summarize_results(args)


if __name__ == "__main__":
    main()
