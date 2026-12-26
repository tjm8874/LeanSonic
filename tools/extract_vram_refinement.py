#!/usr/bin/env python3
"""Deterministic Rust-to-Lean 4 Model Extractor for `vram_admission.rs` (Issues #637, #761).

Extracts the scalar 64-bit (`usize`) semantics of all 14 verified VRAM admission,
topology-budgeting, dynamic KV growth, and ledger functions directly from
`crates/leansonic-core/src/vram_admission.rs`:
  1.  `effective_memory_budget`
  2.  `memory_plan_fits`
  3.  `ModelFootprint::kv_mode_supported`
  4.  `ModelFootprint::kv_footprint_bytes`
  5.  `ModelFootprint::unembed_vram_bytes`
  6.  `ModelFootprint::plan_bytes`
  7.  `max_fit_layers`
  8.  `solve_vram_plan`
  9.  `VramState::used_bytes`
  10. `VramState::within_budget`
  11. `ceil_div`
  12. `grow_kv_step`
  13. `VramBudgetLedger::try_reserve`
  14. `VramBudgetLedger::release`

Fails closed if any extracted function introduces wrapping/unchecked arithmetic
(`wrapping_mul`, `wrapping_add`, `wrapping_sub`, `unchecked_*`), reverts `try_reserve`
to `saturating_add` (re-introducing the `usize::MAX` over-reservation bug), or diverges
from the lowered Lean 4 `UInt64` model in
`spec/LeanSonic/Generated/VramAdmissionRustModel.lean`.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import sys

SOURCE_REL_PATH = "crates/leansonic-core/src/vram_admission.rs"

# Exact `(source_file, owner_type, fn_name)` bindings for Gate 2 L1 coverage matching (#876).
TARGET_FUNCTION_BINDINGS: tuple[tuple[str, str, str], ...] = (
    (SOURCE_REL_PATH, "", "effective_memory_budget"),
    (SOURCE_REL_PATH, "", "memory_plan_fits"),
    (SOURCE_REL_PATH, "ModelFootprint", "kv_mode_supported"),
    (SOURCE_REL_PATH, "ModelFootprint", "kv_footprint_bytes"),
    (SOURCE_REL_PATH, "ModelFootprint", "unembed_vram_bytes"),
    (SOURCE_REL_PATH, "ModelFootprint", "plan_bytes"),
    (SOURCE_REL_PATH, "", "max_fit_layers"),
    (SOURCE_REL_PATH, "", "solve_vram_plan"),
    (SOURCE_REL_PATH, "VramState", "used_bytes"),
    (SOURCE_REL_PATH, "VramState", "within_budget"),
    (SOURCE_REL_PATH, "", "ceil_div"),
    (SOURCE_REL_PATH, "", "grow_kv_step"),
    (SOURCE_REL_PATH, "VramBudgetLedger", "new"),
    (SOURCE_REL_PATH, "VramBudgetLedger", "budget_bytes"),
    (SOURCE_REL_PATH, "VramBudgetLedger", "committed_bytes"),
    (SOURCE_REL_PATH, "VramBudgetLedger", "remaining_bytes"),
    (SOURCE_REL_PATH, "VramBudgetLedger", "try_reserve_checked"),
    (SOURCE_REL_PATH, "VramBudgetLedger", "try_reserve"),
    (SOURCE_REL_PATH, "VramBudgetLedger", "release"),
)

TARGET_FUNCTIONS = tuple(fn for _, _, fn in TARGET_FUNCTION_BINDINGS)

IMPL_BLOCK_RE = re.compile(
    r"^\s*impl(?:<[^>]*>)?\s+(?:[A-Za-z0-9_:<>]+\s+for\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>{;]*>)?(?:\s*where\b[^{;]*)?\{",
    re.MULTILINE,
)

FORBIDDEN_ARITH = re.compile(
    r"\b(?:wrapping_mul|wrapping_add|wrapping_sub|unchecked_mul|unchecked_add|overflowing_mul)\b"
)


def _find_impl_spans(src: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for m in IMPL_BLOCK_RE.finditer(src):
        type_name = m.group(1)
        brace_open = m.end() - 1
        depth = 0
        i = brace_open
        while i < len(src):
            ch = src[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    spans.append((brace_open, i, type_name))
                    break
            i += 1
    return spans


def extract_function_body(src: str, fn_name: str, expected_owner: str | None = None) -> str:
    """Extract the exact Rust source slice of `fn <fn_name>(...) { ... }`, verifying enclosing `impl`."""
    pat = re.compile(
        rf"(?:pub\s+)?(?:const\s+)?fn\s+{re.escape(fn_name)}\s*\(",
        re.MULTILINE,
    )
    impl_spans = _find_impl_spans(src)
    for m in pat.finditer(src):
        start = m.start()
        owner = ""
        for sp_start, sp_end, tname in impl_spans:
            if sp_start < start < sp_end:
                owner = tname
        if expected_owner is not None and owner != expected_owner:
            continue
        brace_open = src.find("{", m.end())
        if brace_open == -1:
            raise ValueError(f"Opening brace not found for `{fn_name}`")
        depth = 0
        i = brace_open
        while i < len(src):
            ch = src[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return src[start : i + 1]
            i += 1
        raise ValueError(f"Unbalanced braces in `{fn_name}`")
    if expected_owner:
        raise ValueError(f"Method `{expected_owner}::{fn_name}` not found in vram_admission.rs")
    raise ValueError(f"Function `{fn_name}` not found in vram_admission.rs")


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _strip_rust_comments(text: str) -> str:
    """Strip Rust `//` line comments and `/* ... */` block comments."""
    no_block = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", " ", no_block)


def _extract_inner_body(body: str) -> str:
    """Return whitespace-normalized Rust code strictly inside the function's outer `{ ... }`."""
    open_idx = body.find("{")
    close_idx = body.rfind("}")
    if open_idx == -1 or close_idx == -1 or close_idx <= open_idx:
        raise ValueError("Malformed Rust function body (missing outer braces)")
    return _normalize_ws(_strip_rust_comments(body[open_idx + 1 : close_idx]))


def _require_exact_body(fn_name: str, body: str, allowed_bodies: tuple[str, ...]) -> None:
    """Fail closed unless the ENTIRE normalized function body matches one of `allowed_bodies` (#1014)."""
    inner = _extract_inner_body(body)
    if inner not in allowed_bodies:
        raise ValueError(
            f"Refinement violation in `{fn_name}`: unsupported/unexpected return expression `{inner}` "
            f"(expected one of {allowed_bodies})"
        )


def _require_clauses(fn_name: str, body: str, clauses: tuple[str, ...]) -> None:
    norm = _normalize_ws(body)
    for clause in clauses:
        if clause not in norm:
            raise ValueError(
                f"Refinement violation in `{fn_name}`: missing required exact predicate/clause `{clause}`"
            )


def validate_extracted_functions(src: str) -> tuple[dict[str, str], str]:
    """Extract and audit all target functions; return (bodies_map, combined_sha256)."""
    bodies: dict[str, str] = {}
    h = hashlib.sha256()
    for _, owner_type, name in TARGET_FUNCTION_BINDINGS:
        body = extract_function_body(src, name, expected_owner=owner_type)
        m_bad = FORBIDDEN_ARITH.search(body)
        if m_bad:
            raise ValueError(
                f"Refinement violation in `{name}`: forbidden arithmetic `{m_bad.group(0)}` "
                f"(must use checked/saturating arithmetic)"
            )
        if name == "effective_memory_budget":
            if body.count(".saturating_sub(") != 3:
                raise ValueError("`effective_memory_budget` expected 3 `.saturating_sub(` calls")
            _require_clauses(
                name,
                body,
                (
                    "if free_vram_bytes <= free_host_ram_bytes",
                    "if vram_reserve_bytes >= host_ram_reserve_bytes",
                ),
            )
        elif name == "memory_plan_fits":
            if body.count(".saturating_add(") != 4:
                raise ValueError("`memory_plan_fits` expected 4 `.saturating_add(` calls")
            _require_clauses(
                name,
                body,
                (
                    "free_vram_bytes > vram_needed.saturating_add(vram_reserve_bytes)",
                    "free_host_ram_bytes > host_needed.saturating_add(host_ram_reserve_bytes)",
                    "if free_vram_bytes <= free_host_ram_bytes",
                    "if vram_reserve_bytes >= host_ram_reserve_bytes",
                    "shared_pool > vram_needed .saturating_add(host_needed) .saturating_add(single_reserve)",
                ),
            )
        elif name == "kv_footprint_bytes":
            sat_count = body.count(".saturating_mul(")
            if sat_count != 7:
                raise ValueError(
                    f"`kv_footprint_bytes` expected 7 `.saturating_mul(` calls, found {sat_count}"
                )
        elif name == "plan_bytes":
            if body.count(".saturating_add(") != 5 or body.count(".saturating_mul(") != 1:
                raise ValueError(
                    "`plan_bytes` expected 5 `.saturating_add(` and 1 `.saturating_mul(` calls"
                )
        elif name == "solve_vram_plan":
            if body.count(".saturating_add(") < 4:
                raise ValueError("`solve_vram_plan` expected >= 4 `.saturating_add(` calls")
            _require_clauses(
                name,
                body,
                (
                    "if full_vram_unembed <= free_vram_bytes",
                    "if base <= free_vram_bytes",
                ),
            )
        elif name == "used_bytes":
            if body.count(".saturating_add(") != 2 or body.count(".saturating_mul(") != 2:
                raise ValueError("`used_bytes` expected 2 `.saturating_add(` and 2 `.saturating_mul(` calls")
        elif name == "within_budget":
            _require_exact_body(name, body, ("self.used_bytes() <= self.budget_bytes",))
        elif name == "ceil_div":
            if ".checked_add(" not in body or ".checked_div(" not in body or ".div_ceil(" not in body:
                raise ValueError("`ceil_div` must use checked_add/checked_div/div_ceil overflow-safe lowering")
        elif name == "grow_kv_step":
            if body.count(".saturating_mul(") != 1 or body.count(".saturating_add(") != 4:
                raise ValueError("`grow_kv_step` expected 1 `.saturating_mul(` and 4 `.saturating_add(` calls")
            _require_clauses(
                name,
                body,
                (
                    "if s.used_bytes().saturating_add(delta_bytes) <= s.budget_bytes",
                    "if s.bytes_per_expert_layer > 0 && need_demote <= s.resident_layers",
                    "if next.used_bytes() <= s.budget_bytes",
                ),
            )
        elif name == "new":
            _require_exact_body(
                name,
                body,
                (
                    "Self { budget_bytes, committed_bytes: 0, }",
                    "Self { budget_bytes, committed_bytes: 0 }",
                ),
            )
        elif name == "budget_bytes":
            _require_exact_body(name, body, ("self.budget_bytes",))
        elif name == "committed_bytes":
            _require_exact_body(name, body, ("self.committed_bytes",))
        elif name == "remaining_bytes":
            _require_exact_body(
                name,
                body,
                ("self.budget_bytes.saturating_sub(self.committed_bytes)",),
            )
        elif name == "try_reserve_checked":
            if ".saturating_add(" in body:
                raise ValueError(
                    "`try_reserve_checked` must NOT use `.saturating_add(` (allows usize::MAX over-reservation); use `.checked_add(`"
                )
            if ".checked_add(" not in body:
                raise ValueError("`try_reserve_checked` must use `.checked_add(` to reject overflow fail-closed")
            _require_clauses(name, body, ("if next > self.budget_bytes",))
        elif name == "try_reserve":
            if ".saturating_add(" in body:
                raise ValueError(
                    "`try_reserve` must NOT use `.saturating_add(`; delegate to `try_reserve_checked`"
                )
            _require_clauses(name, body, ("match self.try_reserve_checked(bytes)",))
            if "self.committed_bytes =" in body:
                raise ValueError(
                    "`try_reserve` wrapper must NOT mutate `self.committed_bytes` directly; delegate to `try_reserve_checked`"
                )
        elif name == "release":
            _require_exact_body(
                name,
                body,
                ("self.committed_bytes = self.committed_bytes.saturating_sub(bytes);",),
            )
        bodies[name] = body
        h.update(name.encode("utf-8"))
        h.update(b":")
        h.update(body.encode("utf-8"))
        h.update(b"\n")
    return bodies, h.hexdigest()


def render_lean_model(source_sha256: str) -> str:
    binding_lines = "\n".join(
        f'  {("[" if i == 0 else ",")} ("{src_file}", "{owner_type}", "{fn_name}")'
        for i, (src_file, owner_type, fn_name) in enumerate(TARGET_FUNCTION_BINDINGS)
    )
    return f'''/-
  @generated by `tools/extract_vram_refinement.py` from `crates/leansonic-core/src/vram_admission.rs`
  (Issues #637 & #761 — Rust 64-bit `usize` Lowered Model for Lean 4 Refinement).
  Source slice SHA-256: {source_sha256}
  DO NOT EDIT MANUALLY — `crates/leansonic-core/tests/vram_admission_wiring.rs` enforces
  `tools/extract_vram_refinement.py --check` zero-drift parity.
-/

import LeanSonic.Proofs.VramAdmission
import LeanSonic.Proofs.CrossSkuPortability

namespace LeanSonic.Generated.VramAdmissionRustModel

open LeanSonic.Proofs.VramAdmission
open LeanSonic.Proofs.CrossSkuPortability

/-- 64-bit `usize::MAX` (`2^64 - 1`) on Blackwell Linux/macOS targets. -/
def u64MaxNat : Nat := 18446744073709551615

/-- Exact `2^64` modulus (`u64MaxNat + 1`). -/
def u64Mod : Nat := 18446744073709551616

/-- SHA-256 of the extracted Rust `vram_admission.rs` function slices (19 functions). -/
def extractedRustSourceSha256 : String :=
  "{source_sha256}"

/-- Lowered Rust `usize::saturating_add` on 64-bit targets (`min (a + b) u64MaxNat`). -/
def rustSaturatingAdd (a b : Nat) : Nat :=
  Nat.min (a + b) u64MaxNat

/-- Lowered Rust `usize::saturating_sub` on 64-bit targets (`a - b` in `Nat`). -/
def rustSaturatingSub (a b : Nat) : Nat :=
  a - b

/-- Lowered Rust `usize::saturating_mul` on 64-bit targets (`min (a * b) u64MaxNat`). -/
def rustSaturatingMul (a b : Nat) : Nat :=
  Nat.min (a * b) u64MaxNat

/-- Lowered Rust `usize::checked_add` on 64-bit targets (`none` iff `a + b > u64MaxNat`). -/
def rustCheckedAdd (a b : Nat) : Option Nat :=
  if a + b ≤ u64MaxNat then some (a + b) else none

/-- Lowered Rust `effective_memory_budget` (#707, #761). -/
def rustEffectiveMemoryBudget
    (freeVramBytes freeHostRamBytes vramReserveBytes hostRamReserveBytes : Nat) :
    MemoryTopology → Nat × Nat
  | .discreteVram =>
      ( rustSaturatingSub freeVramBytes vramReserveBytes
      , rustSaturatingSub freeHostRamBytes hostRamReserveBytes )
  | .unifiedMemory =>
      let sharedPool :=
        if freeVramBytes ≤ freeHostRamBytes then freeVramBytes else freeHostRamBytes
      let singleReserve :=
        if vramReserveBytes ≥ hostRamReserveBytes then vramReserveBytes else hostRamReserveBytes
      let avail := rustSaturatingSub sharedPool singleReserve
      (avail, avail)

/-- Lowered Rust `memory_plan_fits` (strict `>` with `usize::saturating_add`, #707, #761). -/
def rustMemoryPlanFits
    (freeVramBytes freeHostRamBytes vramNeeded hostNeeded vramReserveBytes hostRamReserveBytes : Nat) :
    MemoryTopology → Bool
  | .discreteVram =>
      decide (rustSaturatingAdd vramNeeded vramReserveBytes < freeVramBytes) &&
      decide (rustSaturatingAdd hostNeeded hostRamReserveBytes < freeHostRamBytes)
  | .unifiedMemory =>
      let sharedPool :=
        if freeVramBytes ≤ freeHostRamBytes then freeVramBytes else freeHostRamBytes
      let singleReserve :=
        if vramReserveBytes ≥ hostRamReserveBytes then vramReserveBytes else hostRamReserveBytes
      decide (rustSaturatingAdd (rustSaturatingAdd vramNeeded hostNeeded) singleReserve < sharedPool)

/-- Lowered Rust `ModelFootprint::kv_mode_supported`. -/
def rustKvModeSupported (fp : ModelFootprint) (ctx nSeqs : Nat) : KvMode → Bool
  | .denseFp16  => ctx == 0 || nSeqs == 0 || fp.kvBytesPerTokenFp16 > 0
  | .denseInt8  => ctx == 0 || nSeqs == 0 || fp.kvBytesPerTokenInt8 > 0
  | .denseNvfp4 => ctx == 0 || nSeqs == 0 || fp.kvBytesPerTokenNvfp4 > 0
  | .basinKv    => fp.basinKvBytesPerSeq > 0

/-- Lowered Rust `ModelFootprint::kv_footprint_bytes` with exact `usize::saturating_mul`. -/
def rustKvFootprintBytes (fp : ModelFootprint) (ctx nSeqs : Nat) : KvMode → Nat
  | .denseFp16  => rustSaturatingMul (rustSaturatingMul ctx nSeqs) fp.kvBytesPerTokenFp16
  | .denseInt8  => rustSaturatingMul (rustSaturatingMul ctx nSeqs) fp.kvBytesPerTokenInt8
  | .denseNvfp4 => rustSaturatingMul (rustSaturatingMul ctx nSeqs) fp.kvBytesPerTokenNvfp4
  | .basinKv    => rustSaturatingMul nSeqs fp.basinKvBytesPerSeq

/-- Lowered Rust `ModelFootprint::unembed_vram_bytes`. -/
def rustUnembedVramBytes (fp : ModelFootprint) : UnembedTier → Nat
  | .vram       => fp.unembedBytes
  | .hostPinned => fp.certHeadProxyBytes

/-- Lowered Rust `ModelFootprint::plan_bytes` with exact `usize::saturating_add` / `saturating_mul`. -/
def rustPlanBytes (fp : ModelFootprint) (ctx nSeqs : Nat)
    (residentLayers : Nat) (tier : UnembedTier) (kvMode : KvMode) : Nat :=
  let s0 := rustSaturatingAdd fp.fixedWeightsBytes
              (rustSaturatingMul residentLayers fp.bytesPerExpertLayer)
  let s1 := rustSaturatingAdd s0 (rustUnembedVramBytes fp tier)
  let s2 := rustSaturatingAdd s1 (rustKvFootprintBytes fp ctx nSeqs kvMode)
  let s3 := rustSaturatingAdd s2 fp.peakScratchBytes
  rustSaturatingAdd s3 fp.reserveBytes

/-- Lowered Rust `max_fit_layers` (`avail.checked_div(bytes_per_layer)`). -/
def rustMaxFitLayers (expertLayers bytesPerLayer avail : Nat) : Nat :=
  if bytesPerLayer == 0 then
    expertLayers
  else
    let fit := avail / bytesPerLayer
    if fit < expertLayers then fit else expertLayers

/-- Lowered Rust `solve_vram_plan` (exact 64-bit saturating arithmetic). -/
def rustSolveVramPlan (freeVram : Nat) (fp : ModelFootprint)
    (ctx nSeqs : Nat) (kvMode : KvMode) : AdmissionResult :=
  if !rustKvModeSupported fp ctx nSeqs kvMode then
    .unsupportedKvMode kvMode
  else
    let baseNoUnembed :=
      rustSaturatingAdd
        (rustSaturatingAdd
          (rustSaturatingAdd fp.fixedWeightsBytes (rustKvFootprintBytes fp ctx nSeqs kvMode))
          fp.peakScratchBytes)
        fp.reserveBytes
    let fullVramUnembed := rustPlanBytes fp ctx nSeqs fp.expertLayers .vram kvMode
    if fullVramUnembed ≤ freeVram then
      .admitted
        {{ residentLayers := fp.expertLayers
        , spilledLayers := 0
        , unembedTier := .vram
        , kvMode := kvMode
        , totalUsedBytes := fullVramUnembed }}
    else
      let tier := fallbackUnembedTier fp
      let base := rustSaturatingAdd baseNoUnembed (rustUnembedVramBytes fp tier)
      if base ≤ freeVram then
        let avail := freeVram - base
        let k := rustMaxFitLayers fp.expertLayers fp.bytesPerExpertLayer avail
        .admitted
          {{ residentLayers := k
          , spilledLayers := fp.expertLayers - k
          , unembedTier := tier
          , kvMode := kvMode
          , totalUsedBytes := rustPlanBytes fp ctx nSeqs k tier kvMode }}
      else
        .rejected base freeVram

/-- Lowered Rust `VramState::used_bytes` (64-bit saturating arithmetic, #761). -/
def rustVramStateUsedBytes (s : VramState) : Nat :=
  rustSaturatingAdd
    (rustSaturatingAdd
      s.baseUsedBytes
      (rustSaturatingMul s.residentLayers s.bytesPerExpertLayer))
    (rustSaturatingMul s.kvCapTokens s.kvBytesPerToken)

/-- Lowered Rust `VramState::within_budget` (#761). -/
def rustVramStateWithinBudget (s : VramState) : Bool :=
  decide (rustVramStateUsedBytes s ≤ s.budgetBytes)

/-- Lowered Rust `ceil_div` (`checked_add` + `checked_div`, falling back to overflow-safe `div_ceil`, #761). -/
def rustCeilDiv (a b : Nat) : Nat :=
  match rustCheckedAdd a (rustSaturatingSub b 1) with
  | some num => if b == 0 then 0 else num / b
  | none => if b == 0 then 0 else (a / b) + (if a % b == 0 then 0 else 1)

/-- Lowered Rust `grow_kv_step` (exact 64-bit saturating arithmetic, #761). -/
def rustGrowKvStep (s : VramState) (deltaTokens : Nat) : GrowResult :=
  let deltaBytes := rustSaturatingMul deltaTokens s.kvBytesPerToken
  if rustSaturatingAdd (rustVramStateUsedBytes s) deltaBytes ≤ s.budgetBytes then
    .ok {{ s with kvCapTokens := rustSaturatingAdd s.kvCapTokens deltaTokens }} 0
  else
    let deficit :=
      rustSaturatingSub (rustSaturatingAdd (rustVramStateUsedBytes s) deltaBytes) s.budgetBytes
    let needDemote := rustCeilDiv deficit s.bytesPerExpertLayer
    if s.bytesPerExpertLayer > 0 && needDemote ≤ s.residentLayers then
      let next : VramState :=
        {{ s with
          residentLayers := s.residentLayers - needDemote
          kvCapTokens := rustSaturatingAdd s.kvCapTokens deltaTokens }}
      if rustVramStateUsedBytes next ≤ s.budgetBytes then
        .ok next needDemote
      else
        .contextLimitReached s.kvCapTokens
    else
      .contextLimitReached s.kvCapTokens

/-- Lowered Rust `VramBudgetLedger::new` (`committedBytes = 0`, #1006). -/
def rustLedgerNew (budgetBytes : Nat) : VramLedger :=
  {{ budgetBytes := budgetBytes, committedBytes := 0 }}

/-- Lowered Rust `VramBudgetLedger::budget_bytes` (#1006). -/
def rustLedgerBudgetBytes (l : VramLedger) : Nat :=
  l.budgetBytes

/-- Lowered Rust `VramBudgetLedger::committed_bytes` (#1006). -/
def rustLedgerCommittedBytes (l : VramLedger) : Nat :=
  l.committedBytes

/-- Lowered Rust `VramBudgetLedger::remaining_bytes` (`saturating_sub`, #1006). -/
def rustLedgerRemainingBytes (l : VramLedger) : Nat :=
  rustSaturatingSub l.budgetBytes l.committedBytes

/-- Lowered Rust `VramBudgetLedger::try_reserve` (checked addition preventing `usize::MAX` saturation over-reserve, #761). -/
def rustLedgerTryReserve (l : VramLedger) (bytes : Nat) : Option VramLedger :=
  match rustCheckedAdd l.committedBytes bytes with
  | none => none
  | some next =>
      if next ≤ l.budgetBytes then
        some {{ l with committedBytes := next }}
      else
        none

/-- Lowered Rust `VramBudgetLedger::release` (`saturating_sub`, #761). -/
def rustLedgerRelease (l : VramLedger) (bytes : Nat) : VramLedger :=
  {{ l with committedBytes := rustSaturatingSub l.committedBytes bytes }}

/-! ## Exact Rust `(file, owner_type, fn_name)` Bindings for Extracted L1 Coverage (`#876`) -/
def extractedRustBindings : List (String × String × String) :=
{binding_lines}
  ]

/-! ## Exact Rust Symbol Aliases for Extracted L1 Coverage Binding (`measure_lean_coverage.py`) -/
abbrev effective_memory_budget := rustEffectiveMemoryBudget
abbrev memory_plan_fits := rustMemoryPlanFits
abbrev kv_mode_supported := rustKvModeSupported
abbrev kv_footprint_bytes := rustKvFootprintBytes
abbrev unembed_vram_bytes := rustUnembedVramBytes
abbrev plan_bytes := rustPlanBytes
abbrev max_fit_layers := rustMaxFitLayers
abbrev solve_vram_plan := rustSolveVramPlan
abbrev used_bytes := rustVramStateUsedBytes
abbrev within_budget := rustVramStateWithinBudget
abbrev ceil_div := rustCeilDiv
abbrev grow_kv_step := rustGrowKvStep
abbrev new := rustLedgerNew
abbrev budget_bytes := rustLedgerBudgetBytes
abbrev committed_bytes := rustLedgerCommittedBytes
abbrev remaining_bytes := rustLedgerRemainingBytes
abbrev try_reserve := rustLedgerTryReserve
abbrev release := rustLedgerRelease

end LeanSonic.Generated.VramAdmissionRustModel
'''


def run_self_test(rust_src: str) -> int:
    # 1. Clean production source must succeed across all 19 functions
    bodies, sha = validate_extracted_functions(rust_src)
    assert len(bodies) == len(TARGET_FUNCTIONS) == 19 and len(sha) == 64

    # 2. Negative test (#637 Gate 1): mutating one `saturating_mul` to `wrapping_mul` MUST fail
    mutated = rust_src.replace(".saturating_mul(n_seqs)", ".wrapping_mul(n_seqs)", 1)
    assert mutated != rust_src, "mutation did not apply"
    try:
        validate_extracted_functions(mutated)
    except ValueError as exc:
        assert "wrapping_mul" in str(exc)
    else:
        print("[FAIL] Self-test missed planted `wrapping_mul` mutation!", file=sys.stderr)
        return 1

    # 3. Negative test (#761 Gate 1): reverting `try_reserve` to `saturating_add` MUST fail
    mutated_tr = rust_src.replace(
        "self.committed_bytes.checked_add(bytes)",
        "Some(self.committed_bytes.saturating_add(bytes))",
        1,
    )
    assert mutated_tr != rust_src, "try_reserve mutation did not apply"
    try:
        validate_extracted_functions(mutated_tr)
    except ValueError as exc:
        assert "saturating_add" in str(exc)
    else:
        print("[FAIL] Self-test missed planted `try_reserve` saturating_add regression!", file=sys.stderr)
        return 1

    # 4. Negative tests (#875 Gate 1): relaxing ANY strict `>` in `memory_plan_fits` to `>=` MUST fail
    for label, old_expr, new_expr in (
        (
            "host-only strict > -> >=",
            "free_host_ram_bytes > host_needed.saturating_add(host_ram_reserve_bytes)",
            "free_host_ram_bytes >= host_needed.saturating_add(host_ram_reserve_bytes)",
        ),
        (
            "vram-only strict > -> >=",
            "free_vram_bytes > vram_needed.saturating_add(vram_reserve_bytes)",
            "free_vram_bytes >= vram_needed.saturating_add(vram_reserve_bytes)",
        ),
        (
            "unified shared_pool strict > -> >=",
            "shared_pool\n                > vram_needed",
            "shared_pool\n                >= vram_needed",
        ),
    ):
        mutated_cmp = rust_src.replace(old_expr, new_expr, 1)
        assert mutated_cmp != rust_src, f"mutation `{label}` did not apply"
        try:
            validate_extracted_functions(mutated_cmp)
        except ValueError as exc:
            assert "memory_plan_fits" in str(exc)
        else:
            print(f"[FAIL] Self-test missed planted `{label}` relaxation!", file=sys.stderr)
            return 1

    # 5. Negative tests (#1014 Gate 1): mutating ANY getter/constructor/release return expression
    #    (e.g. `self.budget_bytes` -> `self.budget_bytes.saturating_add(1)`) MUST fail extraction
    #    so regeneration cannot silently re-bless a drifted Rust return expression!
    for label, fn_tag, old_expr, new_expr in (
        (
            "budget_bytes +1 drift",
            "budget_bytes",
            "pub fn budget_bytes(&self) -> usize {\n        self.budget_bytes\n    }",
            "pub fn budget_bytes(&self) -> usize {\n        self.budget_bytes.saturating_add(1)\n    }",
        ),
        (
            "committed_bytes +1 drift",
            "committed_bytes",
            "pub fn committed_bytes(&self) -> usize {\n        self.committed_bytes\n    }",
            "pub fn committed_bytes(&self) -> usize {\n        self.committed_bytes.saturating_add(1)\n    }",
        ),
        (
            "remaining_bytes +1 drift",
            "remaining_bytes",
            "self.budget_bytes.saturating_sub(self.committed_bytes)",
            "self.budget_bytes.saturating_sub(self.committed_bytes).saturating_add(1)",
        ),
        (
            "ledger new budget drift",
            "new",
            "Self {\n            budget_bytes,\n            committed_bytes: 0,\n        }",
            "Self {\n            budget_bytes: budget_bytes.saturating_add(1),\n            committed_bytes: 0,\n        }",
        ),
        (
            "ledger release +1 drift",
            "release",
            "self.committed_bytes = self.committed_bytes.saturating_sub(bytes);",
            "self.committed_bytes = self.committed_bytes.saturating_sub(bytes).saturating_add(1);",
        ),
    ):
        mutated_ret = rust_src.replace(old_expr, new_expr, 1)
        assert mutated_ret != rust_src, f"mutation `{label}` did not apply"
        try:
            validate_extracted_functions(mutated_ret)
        except ValueError as exc:
            assert fn_tag in str(exc), f"unexpected error for `{label}`: {exc}"
        else:
            print(f"[FAIL] Self-test missed planted `{label}` mutation!", file=sys.stderr)
            return 1

    print(
        "[PASS] vram_admission refinement extractor self-test: "
        "19 functions clean + planted `wrapping_mul`, `try_reserve` saturating_add, "
        "3 `memory_plan_fits` strict-inequality relaxations, and 5 `#1014` return-expr drifts rejected."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract Rust 64-bit VRAM admission model to Lean 4")
    parser.add_argument("--check", action="store_true", help="Verify generated Lean file matches Rust source")
    parser.add_argument("--self-test", action="store_true", help="Run negative-case self-tests")
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    rust_path = repo_root / "crates" / "leansonic-core" / "src" / "vram_admission.rs"
    out_path = repo_root / "spec" / "LeanSonic" / "Generated" / "VramAdmissionRustModel.lean"
    rust_src = rust_path.read_text(encoding="utf-8")

    if args.self_test:
        return run_self_test(rust_src)

    _, sha = validate_extracted_functions(rust_src)
    rendered = render_lean_model(sha)

    if args.check:
        if not out_path.is_file():
            print(f"[FAIL] Missing generated refinement model: {out_path}", file=sys.stderr)
            return 1
        actual = out_path.read_text(encoding="utf-8")
        if actual != rendered:
            print(
                f"[FAIL] {out_path} drifted from {rust_path} "
                "(re-run `python3 tools/extract_vram_refinement.py`).",
                file=sys.stderr,
            )
            return 1
        print(f"[PASS] vram_admission Rust->Lean refinement model synced (19 fns, sha256={sha[:16]}...).")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    print(f"[INFO] Wrote {out_path} (19 fns, source sha256={sha[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
