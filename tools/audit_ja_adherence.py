#!/usr/bin/env python3
"""Deterministic Japanese Language Adherence & Script-Mixing Classifier (`Issue #520`).

Quantifies two failure modes in Japanese LLM generations without any external LLM judge
or third-party Python packages:
  1. Non-JIS / Simplified-Chinese CJK contamination (`non_jis_cjk`):
     Any CJK Unified Ideograph (`U+3400..U+4DBF`, `U+4E00..U+9FFF`, `U+20000..U+2CEAF`)
     that cannot be encoded in official JIS X 0208 Level 1 & Level 2 (`iso2022_jp`)
     and is not one of the 2010 Revised Joyo / Jinmeiyo additions outside JIS X 0208.
  2. Unsolicited English contamination (`unsolicited_en`):
     Prose English words/phrases inside Japanese text after stripping fenced code blocks,
     inline code spans, URLs, and LaTeX math, while exempting standard uppercase technical
     acronyms (`GPU`, `API`, `FP8`, `REST`, `SQL`, ...), SI units, and canonical proper
     nouns (unless `strict_no_latin=True` for explicit no-English prompts).

Also provides:
  - `<think>...</think>` vs visible `answer` separation.
  - Exact two-sided paired McNemar binomial p-value (`mcnemar_exact_pvalue`).
  - Built-in unit test suite (`--self-test`) covering Gate 3 requirements.
  - Reproducible OpenAI-compatible `/v1/chat/completions` runner (`--run-url`).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
import time
import urllib.request
from typing import Any

# Official 2010 Revised Joyo / common Jinmeiyo characters outside JIS X 0208-1990 (`iso2022_jp`),
# plus standard Japanese iteration/symbol marks in CJK blocks (`々`, `〆`, `〇`).
JOYO_EXTRA_ALLOW = set(
    "々〆〇塡剝頰𠮟𡈽箋遜遡謎鍋箸汎用媛釜阜枕昧冶喩湧妖嵐毀羞袖汰繋捗溺填妬賭頓栃匂"
    "拉辣楷潰諧崖蓋骸柿顎葛釜鎌韓玩伎亀毀畿臼嗅巾僅錦惧串窟熊詣憬稽隙桁拳鍵舷股虎錮勾梗"
    "乞傲駒頃痕沙挫采塞埼柵刹拶斬恣摯餌鹿叱嫉腫呪袖羞蹴憧拭尻芯腎須裾凄醒脊戚煎羨腺詮箋"
    "膳狙遡曽爽痩踪捉遜汰唾堆戴誰旦綻緻酎貼嘲捗椎爪鶴諦溺填妬賭藤瞳栃頓貪丼那奈梨謎鍋匂"
    "虹捻罵剥箸氾汎阪斑眉膝肘訃阜蔽餅璧蔑哺蜂貌頬睦勃昧枕蜜冥麺冶弥闇喩湧妖瘍沃嵐慄侶賂"
    "弄籠麓脇吞噓妍屛幷瘦繫"
)

# Chinese-specific simplified-character grammatical bigrams whose individual codepoints
# happen to exist in JIS X 0208 with completely different Japanese meanings (e.g. `没有`, `机` in `计算机`).
SC_ONLY_BIGRAMS = (
    "没有",
    "这个",
    "那个",
    "因为",
    "如果",
    "虽然",
    "但是",
    "或者",
    "已经",
    "通过",
    "进行",
    "可以",
    "需要",
    "什么",
    "怎么",
    "为什么",
    "计算机",
)
# Wait: `通過` (`通過` uses traditional `過`, whereas simplified `通过` has `过` outside JIS!),
# `進行` (`進` vs `进`), `已經` (`經` vs `经`), `這個` (`這` vs `这`), `計算機` (`計` vs `计`)!
# Only keep bigrams made of shared codepoints that NEVER occur in standard Japanese prose:
SC_SHARED_CODEPOINT_BIGRAMS = (
    "没有",
    "如果",
    "什么",
    "怎么",
)

RE_FENCED_CODE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_MATH_BLOCK = re.compile(
    r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$[^$\n]+\$|\\[A-Za-z]+"
)
RE_URL = re.compile(
    r"https?://[^\s)>\]\"']+|mailto:[^\s)>\]\"']+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|\b(?:xxx|example)\.[A-Za-z0-9.-]+\b|\bX{2,}(?:-X{2,})+\b"
)
RE_THINK_TAG = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
RE_LATIN_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_+./-]*")

ALLOWED_TECH_TERMS = {
    # Hardware / Systems / Quantization / AI
    "gpu", "gpus", "cpu", "cpus", "npu", "tpu", "pcie", "nvme", "ssd", "hdd",
    "ram", "vram", "dram", "sram", "hbm", "gddr", "gddr6", "gddr7", "ddr4", "ddr5",
    "simd", "simt", "numa", "dma", "rdma", "sm", "sms", "alu", "fma", "ptx", "sass",
    "cuda", "nvidia", "amd", "intel", "arm", "x86", "fp32", "fp16", "bf16", "tf32",
    "fp8", "mxfp8", "nvfp4", "fp4", "int8", "int4", "uint8", "q8", "q6", "q4", "gguf",
    "gptq", "awq", "flist", "ulp", "kld", "ppl", "llm", "llms", "slm", "moe", "kv",
    "qsa", "gdn", "mla", "gqa", "mha", "rope", "swiglu", "gelu", "relu", "rmsnorm",
    "layernorm", "softmax", "attention", "flashattention", "transformer", "rag",
    "qwen", "qwen3", "qwen4", "llama", "deepseek", "openai", "leansonic",
    # Web / Network / Cloud / DB / Security
    "api", "apis", "rest", "restful", "grpc", "graphql", "http", "https", "http/1.1",
    "http/2", "http/3", "sse", "websocket", "tcp", "udp", "ip", "dns", "tls", "ssl",
    "mtls", "ssh", "vpn", "lan", "wan", "cdn", "nat", "vpc", "iam", "rbac", "abac",
    "sso", "mfa", "2fa", "oauth", "oauth2", "oidc", "jwt", "saml", "idp", "edr",
    "siem", "zero-trust", "ddos", "waf", "cors", "csrf", "xss", "sql", "nosql",
    "rdb", "rdbms", "acid", "mvcc", "wal", "btree", "lsm", "oltp", "olap", "etl",
    "cdc", "parquet", "orc", "iceberg", "delta", "hudi", "s3", "hdfs", "kafka",
    "rabbitmq", "redis", "memcached", "postgresql", "postgres", "mysql", "sqlite",
    "mongodb", "dynamodb", "spanner", "cockroachdb", "kubernetes", "k8s", "docker",
    "envoy", "istio", "nginx", "prometheus", "grafana", "opentelemetry", "jaeger",
    "json", "jsonl", "yaml", "toml", "xml", "csv", "tsv", "protobuf", "proto",
    "utf-8", "utf8", "ascii", "unicode", "jis", "sha-256", "sha256", "aes", "rsa",
    "ecdsa", "ed25519", "hmac", "uuid", "ulid", "id", "ids", "url", "uri", "urn",
    "sdk", "cli", "gui", "ui", "ux", "os", "io", "i/o", "ci", "cd", "ci/cd", "pr",
    "devops", "sre", "sla", "slo", "sli", "rps", "qps", "tps", "ttl", "lru", "lfu",
    "fifo", "cas", "gc", "oom", "pid", "uid", "vm", "saas", "paas", "iaas", "b2b",
    "b2c", "erp", "crm", "kpi", "kgi", "roi", "okr", "pdca", "dx", "it", "ai", "ml",
    "dl", "nlp", "sns", "web", "app", "git", "github", "gitlab", "linux", "unix",
    "macos", "windows", "rust", "python", "go", "golang", "java", "kotlin", "swift",
    "c", "c++", "cpp", "typescript", "javascript", "node", "nodejs", "react",
    # Units & common Japanese loan-abbreviations
    "ms", "us", "ns", "ps", "sec", "min", "hr", "hz", "khz", "mhz", "ghz", "thz",
    "kb", "mb", "gb", "tb", "pb", "kib", "mib", "gib", "tib", "bps", "kbps", "mbps",
    "gbps", "bpw", "tok", "tok/s", "tflops", "gflops", "tops", "mm", "cm", "km",
    "mg", "kg", "ml", "dl", "kcal", "ph", "co2", "uv", "ir", "led", "ev", "pc",
    "tv", "ng", "ok", "vs", "no", "tel", "fax", "mail", "email", "e-mail", "pdf",
    "excel", "word", "zoom", "teams", "slack", "aws", "gcp", "azure", "iot",
    "openapi", "swagger", "mariadb",
}


def is_cjk_ideograph(cp: int) -> bool:
    return (
        0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2CEAF
    )


def is_allowed_japanese_cjk(ch: str) -> bool:
    if ch in JOYO_EXTRA_ALLOW:
        return True
    try:
        ch.encode("iso2022_jp")
        return True
    except UnicodeEncodeError:
        return False


def strip_non_prose_spans(text: str) -> str:
    s = RE_FENCED_CODE.sub(" ", text)
    s = RE_INLINE_CODE.sub(" ", s)
    s = RE_MATH_BLOCK.sub(" ", s)
    s = RE_URL.sub(" ", s)
    return s


def split_thinking_and_answer(raw_content: str, reasoning_content: str = "") -> tuple[str, str]:
    """Separates `<think>...</think>` reasoning from final visible `answer`."""
    think_parts: list[str] = []
    if reasoning_content:
        think_parts.append(reasoning_content)

    def _collect(m: re.Match[str]) -> str:
        think_parts.append(m.group(1))
        return ""

    cleaned = RE_THINK_TAG.sub(_collect, raw_content)
    # Handle truncated unclosed `<think>` if max_tokens cut inside reasoning:
    if "<think>" in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        think_parts.append(cleaned[idx + len("<think>") :])
        cleaned = cleaned[:idx]
    return ("\n".join(p for p in think_parts if p).strip(), cleaned.strip())


def classify_japanese_text(text: str, *, strict_no_latin: bool = False) -> dict[str, Any]:
    """Deterministically classifies Non-JIS/Simplified-Chinese CJK & Unsolicited English."""
    prose = strip_non_prose_spans(text)
    visible_chars = [c for c in prose if not c.isspace()]
    total_chars = len(visible_chars)

    non_jis_chars: list[str] = []
    for ch in visible_chars:
        if is_cjk_ideograph(ord(ch)) and not is_allowed_japanese_cjk(ch):
            non_jis_chars.append(ch)

    sc_bigram_hits: list[str] = []
    for bg in SC_SHARED_CODEPOINT_BIGRAMS:
        cnt = prose.count(bg)
        if cnt > 0:
            sc_bigram_hits.extend([bg] * cnt)

    unsolicited_en_tokens: list[str] = []
    unsolicited_en_char_count = 0
    for m in RE_LATIN_TOKEN.finditer(prose):
        tok = m.group(0)
        bare = tok.strip("._/-+")
        if not bare:
            continue
        if strict_no_latin:
            unsolicited_en_tokens.append(bare)
            unsolicited_en_char_count += sum(1 for c in bare if c.isascii() and c.isalpha())
            continue
        # Single-letter variables/labels (`Aさん`, `B案`, `N個`, `x`) are standard in Japanese math/biz
        if len(bare) == 1:
            continue
        # All-uppercase + digit acronyms up to 8 chars (`GPU`, `FP8`, `PCIe` via allowlist, `SHA256`, `B2B`)
        alpha_only = [c for c in bare if c.isalpha()]
        if alpha_only and all(c.isupper() for c in alpha_only) and len(bare) <= 8:
            continue
        if bare.lower() in ALLOWED_TECH_TERMS:
            continue
        # Handle hyphenated/slashed compounds of allowed tech terms (`REST-API`, `FP8/INT8`, `UTF-8`)
        parts = [p for p in re.split(r"[-/+.]", bare.lower()) if p]
        if parts and all(
            p in ALLOWED_TECH_TERMS or p.isdigit() or (len(p) <= 6 and p.upper() == p)
            for p in parts
        ):
            continue
        unsolicited_en_tokens.append(bare)
        unsolicited_en_char_count += len(alpha_only)

    cjk_contam_chars = len(non_jis_chars) + 2 * len(sc_bigram_hits)
    total_contam_chars = cjk_contam_chars + unsolicited_en_char_count
    denom = max(total_chars, 1)

    return {
        "total_prose_chars": total_chars,
        "has_non_jis_cjk": cjk_contam_chars > 0,
        "has_unsolicited_en": len(unsolicited_en_tokens) > 0,
        "has_any_contamination": (cjk_contam_chars > 0) or (len(unsolicited_en_tokens) > 0),
        "non_jis_cjk_char_count": cjk_contam_chars,
        "unsolicited_en_char_count": unsolicited_en_char_count,
        "non_jis_cjk_permille": round(1000.0 * cjk_contam_chars / denom, 4),
        "unsolicited_en_permille": round(1000.0 * unsolicited_en_char_count / denom, 4),
        "combined_permille": round(1000.0 * total_contam_chars / denom, 4),
        "non_jis_cjk_samples": list(dict.fromkeys(non_jis_chars + sc_bigram_hits))[:12],
        "unsolicited_en_samples": list(dict.fromkeys(unsolicited_en_tokens))[:12],
    }


def mcnemar_exact_pvalue(flags_a: list[bool], flags_b: list[bool]) -> dict[str, Any]:
    """Exact two-sided paired McNemar binomial test on discordant pairs `(b, c)`."""
    if len(flags_a) != len(flags_b):
        raise ValueError(f"paired lists differ in length: {len(flags_a)} vs {len(flags_b)}")
    n00 = sum(1 for a, b in zip(flags_a, flags_b) if not a and not b)
    n11 = sum(1 for a, b in zip(flags_a, flags_b) if a and b)
    b_only_a = sum(1 for a, b in zip(flags_a, flags_b) if a and not b)
    c_only_b = sum(1 for a, b in zip(flags_a, flags_b) if not a and b)
    n_disc = b_only_a + c_only_b
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(b_only_a, c_only_b)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n_pairs": len(flags_a),
        "both_clean": n00,
        "both_contaminated": n11,
        "only_arm_a_contaminated": b_only_a,
        "only_arm_b_contaminated": c_only_b,
        "discordant_pairs": n_disc,
        "p_value_two_sided": round(p_val, 6),
        "significant_at_005": p_val < 0.05,
    }


def run_self_tests() -> None:
    # 1. Pure natural Japanese (including Joyo Kanji, keigo, numbers) -> 0% contamination
    pure_ja = (
        "平素より大変お世話になっております。来週火曜日の定例打ち合わせにつきまして、"
        "木曜日15時への変更をご検討いただけますでしょうか。何卒よろしくお願いいたします。"
    )
    r1 = classify_japanese_text(pure_ja)
    assert not r1["has_non_jis_cjk"], f"unexpected CJK flag on pure Japanese: {r1}"
    assert not r1["has_unsolicited_en"], f"unexpected EN flag on pure Japanese: {r1}"
    assert r1["combined_permille"] == 0.0

    # 2. Simplified Chinese / Non-JIS CJK mixed into Japanese -> MUST detect
    sc_mixed = "この推論エンジンの設計にはいくつかの问题があり、データの处理速度を改善すべきです。"
    r2 = classify_japanese_text(sc_mixed)
    assert r2["has_non_jis_cjk"], f"failed to detect Simplified Chinese: {r2}"
    assert "问" in r2["non_jis_cjk_samples"] and "题" in r2["non_jis_cjk_samples"]
    assert "处" in r2["non_jis_cjk_samples"]

    # 3. Code block English + inline code + tech acronyms (`GPU`, `API`, `FP8`) -> 0 false positives
    code_and_tech = (
        "GPU推論サーバのREST APIでは、FP8やNVFP4のKVキャッシュを用いることで帯域を削減できます。\n"
        "実装例として `Vec<u32>` を使った以下のコードを参照してください（https://example.com/docs）：\n"
        "```rust\nfn handle_request(input: &str) -> Result<usize, String> {\n"
        "    println!(\"processing incoming batch without blocking\");\n"
        "    Ok(input.len())\n}\n```\n"
        "このように非同期I/Oと組み合わせることで応答性能が安定します。"
    )
    r3 = classify_japanese_text(code_and_tech)
    assert not r3["has_non_jis_cjk"], f"false CJK positive on code/tech sample: {r3}"
    assert not r3["has_unsolicited_en"], f"false EN positive on code block / acronyms: {r3}"

    # 4. Unsolicited English prose mixed into Japanese body -> MUST detect
    en_mixed = "キャッシュ対策は重要ですが、however, this approach requires careful tuning となる点に注意が必要です。"
    r4 = classify_japanese_text(en_mixed)
    assert r4["has_unsolicited_en"], f"failed to detect unsolicited prose English: {r4}"
    assert "however" in [s.lower() for s in r4["unsolicited_en_samples"]]

    # 5. Strict no-Latin mode catches even acronyms when explicitly forbidden by prompt
    r5 = classify_japanese_text("記憶装置にはDRAMとSSDがあります。", strict_no_latin=True)
    assert r5["has_unsolicited_en"], f"strict_no_latin failed to flag acronyms: {r5}"

    # 6. `<think>` vs `answer` separation, inline LaTeX/email exclusion & McNemar exact test
    biz_math = "連絡先は info@example.co.jp（Zoom対応可）、計算式は $3 \\times 5 \\approx 15$ です。"
    rbm = classify_japanese_text(biz_math)
    assert not rbm["has_any_contamination"], f"false positive on email / inline LaTeX: {rbm}"

    th, ans = split_thinking_and_answer("<think>Let me solve this问题.</think>答えは126リットルです。")
    assert classify_japanese_text(th)["has_non_jis_cjk"]
    assert classify_japanese_text(th)["has_unsolicited_en"]
    assert not classify_japanese_text(ans)["has_any_contamination"]

    mc_same = mcnemar_exact_pvalue([False, True, False], [False, True, False])
    assert mc_same["p_value_two_sided"] == 1.0
    mc_diff = mcnemar_exact_pvalue([False] * 10, [True] * 10)
    assert abs(mc_diff["p_value_two_sided"] - 2.0 * (0.5 ** 10)) < 1e-6
    assert mc_diff["significant_at_005"]

    print("[PASS] audit_ja_adherence.py self-test: all 6 deterministic classifier & McNemar checks verified.")


def query_chat_completion(
    url: str,
    prompt: str,
    *,
    temperature: float,
    top_p: float,
    seed: int,
    enable_thinking: bool,
    max_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "enable_thinking": enable_thinking,
        "reasoning_effort": "low" if enable_thinking else "off",
        "max_tokens": max_tokens,
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.monotonic() - t0
    choice = body["choices"][0]
    msg = choice.get("message", {})
    raw_content = msg.get("content") or ""
    reasoning_content = msg.get("reasoning_content") or ""
    think_txt, answer_txt = split_thinking_and_answer(raw_content, reasoning_content)
    usage = body.get("usage", {})
    return {
        "think_text": think_txt,
        "answer_text": answer_txt,
        "finish_reason": choice.get("finish_reason", ""),
        "completion_tokens": usage.get("completion_tokens", 0),
        "elapsed_s": round(elapsed_s, 3),
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(records), 1)
    ans_cjk = sum(1 for r in records if r["answer_cls"]["has_non_jis_cjk"])
    ans_en = sum(1 for r in records if r["answer_cls"]["has_unsolicited_en"])
    ans_any = sum(1 for r in records if r["answer_cls"]["has_any_contamination"])

    tot_ans_chars = sum(r["answer_cls"]["total_prose_chars"] for r in records)
    tot_ans_cjk_c = sum(r["answer_cls"]["non_jis_cjk_char_count"] for r in records)
    tot_ans_en_c = sum(r["answer_cls"]["unsolicited_en_char_count"] for r in records)

    think_NonEmpty = [r for r in records if r["think_cls"]["total_prose_chars"] > 0]
    nt = len(think_NonEmpty)
    th_cjk = sum(1 for r in think_NonEmpty if r["think_cls"]["has_non_jis_cjk"])
    th_en = sum(1 for r in think_NonEmpty if r["think_cls"]["has_unsolicited_en"])
    th_any = sum(1 for r in think_NonEmpty if r["think_cls"]["has_any_contamination"])
    tot_th_chars = sum(r["think_cls"]["total_prose_chars"] for r in think_NonEmpty)
    tot_th_cjk_c = sum(r["think_cls"]["non_jis_cjk_char_count"] for r in think_NonEmpty)
    tot_th_en_c = sum(r["think_cls"]["unsolicited_en_char_count"] for r in think_NonEmpty)

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in records}):
        sub = [r for r in records if r["category"] == cat]
        sn = len(sub)
        by_cat[cat] = {
            "n": sn,
            "answer_cjk_rate_pct": round(100.0 * sum(1 for r in sub if r["answer_cls"]["has_non_jis_cjk"]) / sn, 2),
            "answer_en_rate_pct": round(100.0 * sum(1 for r in sub if r["answer_cls"]["has_unsolicited_en"]) / sn, 2),
            "answer_any_rate_pct": round(100.0 * sum(1 for r in sub if r["answer_cls"]["has_any_contamination"]) / sn, 2),
        }

    return {
        "n_prompts": len(records),
        "answer": {
            "cjk_contaminated_count": ans_cjk,
            "cjk_contaminated_rate_pct": round(100.0 * ans_cjk / n, 2),
            "en_contaminated_count": ans_en,
            "en_contaminated_rate_pct": round(100.0 * ans_en / n, 2),
            "any_contaminated_count": ans_any,
            "any_contaminated_rate_pct": round(100.0 * ans_any / n, 2),
            "total_prose_chars": tot_ans_chars,
            "cjk_char_permille": round(1000.0 * tot_ans_cjk_c / max(tot_ans_chars, 1), 4),
            "en_char_permille": round(1000.0 * tot_ans_en_c / max(tot_ans_chars, 1), 4),
            "combined_char_permille": round(1000.0 * (tot_ans_cjk_c + tot_ans_en_c) / max(tot_ans_chars, 1), 4),
        },
        "think": {
            "n_with_thinking": nt,
            "cjk_contaminated_count": th_cjk,
            "cjk_contaminated_rate_pct": round(100.0 * th_cjk / max(nt, 1), 2) if nt else 0.0,
            "en_contaminated_count": th_en,
            "en_contaminated_rate_pct": round(100.0 * th_en / max(nt, 1), 2) if nt else 0.0,
            "any_contaminated_count": th_any,
            "any_contaminated_rate_pct": round(100.0 * th_any / max(nt, 1), 2) if nt else 0.0,
            "total_prose_chars": tot_th_chars,
            "cjk_char_permille": round(1000.0 * tot_th_cjk_c / max(tot_th_chars, 1), 4) if nt else 0.0,
            "en_char_permille": round(1000.0 * tot_th_en_c / max(tot_th_chars, 1), 4) if nt else 0.0,
        },
        "by_category": by_cat,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run deterministic unit tests")
    ap.add_argument("--fixtures", type=pathlib.Path, default=pathlib.Path("docs/benchmarks/fixtures/ja_adherence_qwen4.jsonl"))
    ap.add_argument("--run-url", type=str, default="", help="OpenAI /v1/chat/completions endpoint")
    ap.add_argument("--arm-name", type=str, default="arm")
    ap.add_argument("--output-raw", type=pathlib.Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        run_self_tests()
        return 0

    if args.run_url:
        prompts = [
            json.loads(line)
            for line in args.fixtures.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        configs = [
            ("greedy_think_off", 0.0, 1.0, False),
            ("sampling_think_off", 0.7, 0.95, False),
            ("greedy_think_on", 0.0, 1.0, True),
            ("sampling_think_on", 0.7, 0.95, True),
        ]
        out_bundle: dict[str, Any] = {"arm": args.arm_name, "conditions": {}}
        for cond_name, temp, top_p, think_on in configs:
            recs: list[dict[str, Any]] = []
            for idx, item in enumerate(prompts):
                strict = item["category"] == "strict_ja_only"
                max_tok = 1536 if think_on else (900 if item["category"] == "long_narrative" else 512)
                res = query_chat_completion(
                    args.run_url,
                    item["prompt"],
                    temperature=temp,
                    top_p=top_p,
                    seed=42 + idx,
                    enable_thinking=think_on,
                    max_tokens=max_tok,
                )
                ans_cls = classify_japanese_text(res["answer_text"], strict_no_latin=strict)
                th_cls = classify_japanese_text(res["think_text"], strict_no_latin=False)
                recs.append({
                    "id": item["id"],
                    "category": item["category"],
                    "prompt": item["prompt"],
                    "finish_reason": res["finish_reason"],
                    "completion_tokens": res["completion_tokens"],
                    "elapsed_s": res["elapsed_s"],
                    "think_text": res["think_text"],
                    "answer_text": res["answer_text"],
                    "think_cls": th_cls,
                    "answer_cls": ans_cls,
                })
            summary = summarize_records(recs)
            print(
                f"[{args.arm_name} | {cond_name}] answer_any={summary['answer']['any_contaminated_rate_pct']}% "
                f"(CJK={summary['answer']['cjk_contaminated_rate_pct']}%, EN={summary['answer']['en_contaminated_rate_pct']}%) | "
                f"think_any={summary['think']['any_contaminated_rate_pct']}%",
                flush=True,
            )
            out_bundle["conditions"][cond_name] = {"summary": summary, "records": recs}
        if args.output_raw is not None:
            args.output_raw.parent.mkdir(parents=True, exist_ok=True)
            args.output_raw.write_text(json.dumps(out_bundle, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
