#!/usr/bin/env python3
"""Deterministic 3-Variant CJK Bitmap Generator & Drift Checker (`Issue #1685`).

Generates and verifies the three symmetric BMP CJK Unified Ideographs (`U+4E00..=U+9FFF`,
`20,992` codepoints = `328 x u64` per variant, `7,872 B` total) allowlist bitmaps:
  1. `HAN_JA_BITMAP_1685`:
     JIS X 0208 Level 1 & 2 (`iso2022_jp`) + 2010 Revised Joyo / Jinmeiyo additions
     (`6,365` BMP codepoints; bit-for-bit identical to `#520`/`#585` `is_allowed_japanese_cjk`).
  2. `HAN_ZH_HANS_BITMAP_1685`:
     GB 2312-80 Level 1 & 2 Simplified Hanzi (`gb2312` `0xB0..=0xF7 x 0xA1..=0xFE`, `6,763` chars)
     plus standard Table of General Standard Chinese Characters (`通用規範漢字表`) modern additions,
     strictly excluding Traditional-only and Japanese-Shinjitai-only forms.
  3. `HAN_ZH_HANT_BITMAP_1685`:
     Big5 Level 1 & 2 Standard Form of National Characters (`big5` `0xA4..=0xC6`, `0xC9..=0xF9`,
     `13,051` chars) plus standard Taiwan/HK orthodox Traditional variants (`~13,060` chars),
     strictly excluding Simplified-only and Japanese-Shinjitai-only forms.

Zero external packages or network downloads required (pure Python 3 stdlib).
Modes:
  - `--write`: Write `crates/leansonic-core/src/serving/cjk_script_tables_1685.rs`
  - `--check`: Verify zero drift against the checked-in Rust table + run 3-variant self-tests
"""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import audit_ja_adherence as aja  # noqa: E402

BMP_CJK_START = 0x4E00
BMP_CJK_END = 0x9FFF
BMP_CJK_WORDS = 328  # (0x9FFF - 0x4E00 + 1) // 64 == 20,992 // 64 == 328

# Explicit Table of General Standard Chinese Characters (通用規範漢字表) modern Simplified
# characters outside GB 2312-80 (`0` Traditional-only or Japanese-Shinjitai-only forms).
HANS_GENERAL_STANDARD_EXTRAS = set("镕喆犇啰瞭焗煲")

# Explicit Taiwan/HK orthodox Traditional forms outside Big5-1984 (`0` Simplified-only forms).
HANT_ORTHODOX_EXTRAS = set("裏着啓爲羣峯衞麪邨")

TARGET_RS = REPO_ROOT / "crates" / "leansonic-core" / "src" / "serving" / "cjk_script_tables_1685.rs"


def is_allowed_zh_hans_bmp(cp: int) -> bool:
    ch = chr(cp)
    if ch in HANS_GENERAL_STANDARD_EXTRAS:
        return True
    try:
        b = ch.encode("gb2312")
        return len(b) == 2 and (0xB0 <= b[0] <= 0xF7) and (0xA1 <= b[1] <= 0xFE)
    except UnicodeEncodeError:
        return False


def is_allowed_zh_hant_bmp(cp: int) -> bool:
    ch = chr(cp)
    if ch in HANT_ORTHODOX_EXTRAS:
        return True
    try:
        b = ch.encode("big5")
        return len(b) == 2 and ((0xA4 <= b[0] <= 0xC6) or (0xC9 <= b[0] <= 0xF9))
    except UnicodeEncodeError:
        return False


def build_bitmaps() -> tuple[list[int], list[int], list[int], int, int, int]:
    ja_words = [0] * BMP_CJK_WORDS
    hans_words = [0] * BMP_CJK_WORDS
    hant_words = [0] * BMP_CJK_WORDS
    ja_cnt = 0
    hans_cnt = 0
    hant_cnt = 0

    for cp in range(BMP_CJK_START, BMP_CJK_END + 1):
        idx = cp - BMP_CJK_START
        w = idx >> 6
        bit = 1 << (idx & 63)
        ch = chr(cp)
        if aja.is_allowed_japanese_cjk(ch):
            ja_words[w] |= bit
            ja_cnt += 1
        if is_allowed_zh_hans_bmp(cp):
            hans_words[w] |= bit
            hans_cnt += 1
        if is_allowed_zh_hant_bmp(cp):
            hant_words[w] |= bit
            hant_cnt += 1

    return ja_words, hans_words, hant_words, ja_cnt, hans_cnt, hant_cnt


def _bit_set(words: list[int], ch: str) -> bool:
    cp = ord(ch)
    assert BMP_CJK_START <= cp <= BMP_CJK_END, f"not BMP CJK: {ch} ({hex(cp)})"
    idx = cp - BMP_CJK_START
    return ((words[idx >> 6] >> (idx & 63)) & 1) != 0


def run_self_tests(
    ja_words: list[int],
    hans_words: list[int],
    hant_words: list[int],
    ja_cnt: int,
    hans_cnt: int,
    hant_cnt: int,
) -> None:
    assert ja_cnt == 6365, f"expected exact 6,365 JA BMP codepoints, got {ja_cnt}"
    assert hans_cnt == 6769, f"expected exact 6,769 ZH-Hans BMP codepoints, got {hans_cnt}"
    assert hant_cnt == 13060, f"expected exact 13,060 ZH-Hant BMP codepoints, got {hant_cnt}"

    # 3-way disjoint separation on canonical variants:
    # '戸' (JA Shinjitai) / '户' (ZH-Hans) / '戶' (ZH-Hant)
    assert (_bit_set(ja_words, "戸"), _bit_set(hans_words, "戸"), _bit_set(hant_words, "戸")) == (
        True,
        False,
        False,
    )
    assert (_bit_set(ja_words, "户"), _bit_set(hans_words, "户"), _bit_set(hant_words, "户")) == (
        False,
        True,
        False,
    )
    assert (_bit_set(ja_words, "戶"), _bit_set(hans_words, "戶"), _bit_set(hant_words, "戶")) == (
        False,
        False,
        True,
    )
    # '説' (JA) / '说' (ZH-Hans) / '說' (ZH-Hant)
    assert (_bit_set(ja_words, "説"), _bit_set(hans_words, "説"), _bit_set(hant_words, "説")) == (
        True,
        False,
        False,
    )
    assert (_bit_set(ja_words, "说"), _bit_set(hans_words, "说"), _bit_set(hant_words, "说")) == (
        False,
        True,
        False,
    )
    assert (_bit_set(ja_words, "說"), _bit_set(hans_words, "說"), _bit_set(hant_words, "說")) == (
        False,
        False,
        True,
    )

    # Simplified-exclusive blocked in JA and ZH-Hant:
    for ch in "这进经变实图处线为语开问题发读":
        assert _bit_set(hans_words, ch), f"expected in ZH-Hans: {ch}"
        assert not _bit_set(ja_words, ch), f"expected blocked in JA: {ch}"
        assert not _bit_set(hant_words, ch), f"expected blocked in ZH-Hant: {ch}"

    # Traditional-exclusive blocked in ZH-Hans:
    for ch in "臺灣體國學語開問題發讀經變實圖處線為":
        assert _bit_set(hant_words, ch), f"expected in ZH-Hant: {ch}"
        assert not _bit_set(hans_words, ch), f"expected blocked in ZH-Hans: {ch}"

    # Japanese-Shinjitai-exclusive blocked in both ZH-Hans and ZH-Hant:
    for ch in "戸説発読経変実図処気広":
        assert _bit_set(ja_words, ch), f"expected in JA: {ch}"
        assert not _bit_set(hans_words, ch), f"expected blocked in ZH-Hans: {ch}"
        assert not _bit_set(hant_words, ch), f"expected blocked in ZH-Hant: {ch}"


def _fmt_array(name: str, doc: str, words: list[int]) -> str:
    lines = [
        doc,
        "#[rustfmt::skip]",
        f"pub const {name}: [u64; CJK_BMP_BITMAP_WORDS_1685_SSOT] = [",
    ]
    for i in range(0, len(words), 4):
        chunk = ", ".join(f"0x{w:016x}" for w in words[i : i + 4])
        lines.append(f"    {chunk},")
    lines.append("];")
    return "\n".join(lines)


def render_rust(
    ja_words: list[int],
    hans_words: list[int],
    hant_words: list[int],
    ja_cnt: int,
    hans_cnt: int,
    hant_cnt: int,
) -> str:
    parts = [
        "//! Symmetric 3-Variant BMP CJK (`U+4E00..=U+9FFF`) Bitmaps (`Issue #1685`).",
        "//!",
        "//! Deterministically generated by `tools/gen_cjk_script_tables_1685.py` (do not hand-edit).",
        "//! Verified zero-drift in Gate 2/3 (`tools/gen_cjk_script_tables_1685.py --check`).",
        "",
        "use crate::generated_spec::CJK_BMP_BITMAP_WORDS_1685_SSOT;",
        "",
        _fmt_array(
            "HAN_JA_BITMAP_1685",
            f"/// JIS X 0208 Level 1 & 2 + 2010 Revised Joyo / Jinmeiyo (`{ja_cnt} / 20,992` BMP codepoints).",
            ja_words,
        ),
        "",
        _fmt_array(
            "HAN_ZH_HANS_BITMAP_1685",
            f"/// GB 2312-80 + General Standard Simplified Hanzi (`{hans_cnt} / 20,992` BMP codepoints).",
            hans_words,
        ),
        "",
        _fmt_array(
            "HAN_ZH_HANT_BITMAP_1685",
            f"/// Big5 Level 1 & 2 + Orthodox Traditional Hanzi (`{hant_cnt} / 20,992` BMP codepoints).",
            hant_words,
        ),
        "",
    ]
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="Write Rust bitmap module")
    ap.add_argument("--check", action="store_true", help="Verify zero drift and run self-tests")
    args = ap.parse_args()

    ja_w, hans_w, hant_w, ja_c, hans_c, hant_c = build_bitmaps()
    run_self_tests(ja_w, hans_w, hant_w, ja_c, hans_c, hant_c)
    rendered = render_rust(ja_w, hans_w, hant_w, ja_c, hans_c, hant_c)

    if args.write:
        TARGET_RS.write_text(rendered, encoding="utf-8")
        print(
            f"[WROTE] {TARGET_RS.relative_to(REPO_ROOT)} "
            f"(JA={ja_c}, ZH-Hans={hans_c}, ZH-Hant={hant_c})"
        )
        return 0

    if args.check:
        if not TARGET_RS.exists():
            print(f"[FAIL] missing {TARGET_RS.relative_to(REPO_ROOT)}", file=sys.stderr)
            return 1
        actual = TARGET_RS.read_text(encoding="utf-8")
        if actual != rendered:
            print(
                f"[FAIL] {TARGET_RS.relative_to(REPO_ROOT)} drifted from tools/gen_cjk_script_tables_1685.py",
                file=sys.stderr,
            )
            return 1
        print(
            f"[PASS] gen_cjk_script_tables_1685.py --check: zero drift "
            f"(JA={ja_c}, ZH-Hans={hans_c}, ZH-Hant={hant_c}; 3-variant separation verified)."
        )
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
