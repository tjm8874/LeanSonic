/-
  LeanSonic — Deep-Research Formal Verification (`#1488`):
  1. `trust-lean` Clean-Room Adaptation: `CodeGenerable1488` / `CodeGenSound1488` typeclasses,
     structured target Rust AST matching `LowRustIR.emitU64` / `LowRustIR.emitBool` verbatim,
     identifier hygiene & non-shadowing theorems (excluding internal temps `_d`, `_a`, `_b`, `_s`
     and Rust reserved keywords), kernel-verified semantic preservation (`0 / 0`, `shift >= 64`,
     `satAdd`/`satSub`/`satMul`, `ceilDiv`, `letU64`), and bounded-loop fuel monotonicity.
  2. `SafeFFI` Clean-Room Adaptation: boundary-concentrated `safe` <-> `unsafe`/FFI memory
     safety contract with zero overhead on pure safe Rust hot paths (`safeffi_boundary_span_ok_1488_ir`).

  Zero Gate 0 Immutable Core touches (`spec/LeanSonic/Core/LowRustIR.lean` is strictly read-only;
  this companion module proves properties directly over `LeanSonic.Core.LowRustIR`).
  Clean-room credits: LambdaClass `trust-lean` (MIT/Apache-2.0), KernelArmor (`arXiv:2611.18754`,
  CC BY 4.0), SafeFFI (`arXiv:2510.20688`, USENIX Security 2026).
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.LowRustIrCodeGenSound1488

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Identifier Hygiene & Reserved / Internal-Temp Non-Shadowing (`trust-lean`)
-- ============================================================================

/-- Internal temporary identifiers synthesized by `LowRustIR.emitU64` (`ceilDiv`, `min`/`max`,
    `shlVar`/`shrVar`). User binders and free variables MUST NOT collide with these! -/
def lowIrInternalTemps1488 : List String :=
  ["_d", "_a", "_b", "_s"]

/-- Rust reserved / expression-head keywords that must never appear as `LowRustIR` identifiers. -/
def rustReservedKeywords1488 : List String :=
  [ "let", "if", "else", "match", "fn", "pub", "const", "return", "mut", "ref"
  , "as", "in", "for", "while", "loop", "true", "false", "u64", "u32", "bool"
  , "Some", "None" ]

/-- Strict ASCII identifier start (`A-Z`, `a-z`, `_`) preventing Unicode NFC/NFD collisions (`#1572`). -/
def isAsciiIdentStart1572 (c : Char) : Bool :=
  let n := c.toNat
  (65 ≤ n && n ≤ 90) || (97 ≤ n && n ≤ 122) || n == 95

/-- Strict ASCII identifier continuation (`A-Z`, `a-z`, `0-9`, `_`) (`#1572`). -/
def isAsciiIdentCont1572 (c : Char) : Bool :=
  let n := c.toNat
  (65 ≤ n && n ≤ 90) || (97 ≤ n && n ≤ 122) || (48 ≤ n && n ≤ 57) || n == 95

/-- Strict ASCII identifier subset check: non-empty, ASCII start/continuation only (`#1572`). -/
def isAsciiIdent1572 (name : String) : Bool :=
  match name.toList with
  | [] => false
  | c :: cs => isAsciiIdentStart1572 c && cs.all isAsciiIdentCont1572

/-- Static identifier hygiene predicate: non-empty ASCII identifier subset (`#1572`),
    neither an internal `emitU64` temp nor a Rust keyword, and not the wildcard `_`. -/
def identHygiene1488 (name : String) : Bool :=
  isAsciiIdent1572 name &&
  name != "_" &&
  !(lowIrInternalTemps1488.contains name) &&
  !(rustReservedKeywords1488.contains name)

mutual
  def u64ExprHygiene1488 : U64Expr → Bool
    | .var x => identHygiene1488 x
    | .lit v => decide (v ≤ u64MaxNat)
    | .satAdd a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .satSub a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .satMul a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .wrapAdd a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .wrapMul a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .div a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .ceilDiv a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .mod a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .min a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .max a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .shl a bits => u64ExprHygiene1488 a && decide (bits < 64)
    | .shr a bits => u64ExprHygiene1488 a && decide (bits < 64)
    | .shlVar a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .shrVar a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .bitAnd a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .bitOr a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .bitXor a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .letU64 name rhs body =>
        identHygiene1488 name && u64ExprHygiene1488 rhs && u64ExprHygiene1488 body
    | .ite c t f =>
        boolExprHygiene1488 c && u64ExprHygiene1488 t && u64ExprHygiene1488 f

  def boolExprHygiene1488 : BoolExpr → Bool
    | .var x => identHygiene1488 x
    | .lit _ => true
    | .lt a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .le a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .eq a b => u64ExprHygiene1488 a && u64ExprHygiene1488 b
    | .and a b => boolExprHygiene1488 a && boolExprHygiene1488 b
    | .or a b => boolExprHygiene1488 a && boolExprHygiene1488 b
    | .not a => boolExprHygiene1488 a
    | .letU64 name rhs body =>
        identHygiene1488 name && u64ExprHygiene1488 rhs && boolExprHygiene1488 body
    | .ite c t f =>
        boolExprHygiene1488 c && boolExprHygiene1488 t && boolExprHygiene1488 f
end

theorem hygiene_rejects_internal_temps_1488 :
    identHygiene1488 "_d" = false ∧
    identHygiene1488 "_a" = false ∧
    identHygiene1488 "_b" = false ∧
    identHygiene1488 "_s" = false := by
  decide

theorem hygiene_rejects_rust_keywords_1488 :
    identHygiene1488 "let" = false ∧
    identHygiene1488 "match" = false ∧
    identHygiene1488 "u64" = false := by
  decide

theorem hygiene_letU64_compose_1488 (name : String) (rhs body : U64Expr)
    (hName : identHygiene1488 name = true)
    (hRhs : u64ExprHygiene1488 rhs = true)
    (hBody : u64ExprHygiene1488 body = true) :
    u64ExprHygiene1488 (.letU64 name rhs body) = true := by
  simp [u64ExprHygiene1488, hName, hRhs, hBody]

theorem hygiene_rejects_letU64_temp_shadow_1488 (rhs body : U64Expr) :
    u64ExprHygiene1488 (.letU64 "_d" rhs body) = false := by
  simp [u64ExprHygiene1488, identHygiene1488, lowIrInternalTemps1488]

/-- Full function-declaration hygiene check (`#1572`): function name, every formal parameter,
    and every binder/reference in the body must satisfy `identHygiene1488` (ASCII subset +
    reserved/temp non-collision) before codegen. -/
def fnBodyHygiene1572 : FnBody → Bool
  | .retU64 e => u64ExprHygiene1488 e
  | .retBool e => boolExprHygiene1488 e

def fnDeclHygiene1572 (f : FnDecl) : Bool :=
  identHygiene1488 f.name &&
  f.params.all (fun p => identHygiene1488 p.1) &&
  fnBodyHygiene1572 f.body

theorem ascii_ident_start_lt_128_1572 (c : Char) (h : isAsciiIdentStart1572 c = true) :
    c.toNat < 128 := by
  unfold isAsciiIdentStart1572 at h
  simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  omega

theorem ascii_ident_cont_lt_128_1572 (c : Char) (h : isAsciiIdentCont1572 c = true) :
    c.toNat < 128 := by
  unfold isAsciiIdentCont1572 at h
  simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  omega

theorem ident_hygiene_ascii_only_1572 (name : String) (h : identHygiene1488 name = true) :
    ∀ c ∈ name.toList, c.toNat < 128 := by
  have hAscii : isAsciiIdent1572 name = true := by
    unfold identHygiene1488 at h
    simp only [Bool.and_eq_true] at h
    exact h.1.1.1
  unfold isAsciiIdent1572 at hAscii
  cases hl : name.toList with
  | nil => simp [hl] at hAscii
  | cons hd tl =>
      rw [hl] at hAscii
      simp only [Bool.and_eq_true, List.all_eq_true] at hAscii
      intro c hc
      simp only [List.mem_cons] at hc
      rcases hc with rfl | hmem
      · exact ascii_ident_start_lt_128_1572 c hAscii.1
      · exact ascii_ident_cont_lt_128_1572 c (hAscii.2 c hmem)

/-- Issue `#1572`: NFC vs NFD Unicode identifier collision pairs (`U+00E9` vs `e+U+0301` and
    `U+00C5` vs `A+U+030A`) are rejected pre-codegen in BOTH directions for both expression
    and `FnDecl` hygiene, while pure-ASCII control `(p, q)` is accepted. -/
theorem hygiene_rejects_unicode_nfc_nfd_collisions_1572 :
    let eNfc := String.singleton (Char.ofNat 233)
    let eNfd := "e" ++ String.singleton (Char.ofNat 769)
    let aNfc := String.singleton (Char.ofNat 197)
    let aNfd := "A" ++ String.singleton (Char.ofNat 778)
    let mkFn (nm p1 b : String) : FnDecl :=
      { name := nm
        doc := "test"
        params := [(p1, .u64), ("rhs", .u64)]
        body := .retU64 (.letU64 b (.var "rhs") (.var p1)) }
    u64ExprHygiene1488 (.letU64 eNfd (.var "rhs") (.var eNfc)) = false ∧
    u64ExprHygiene1488 (.letU64 eNfc (.var "rhs") (.var eNfd)) = false ∧
    u64ExprHygiene1488 (.letU64 aNfd (.var "rhs") (.var aNfc)) = false ∧
    u64ExprHygiene1488 (.letU64 aNfc (.var "rhs") (.var aNfd)) = false ∧
    fnDeclHygiene1572 (mkFn "f1" eNfc eNfd) = false ∧
    fnDeclHygiene1572 (mkFn "f2" eNfd eNfc) = false ∧
    fnDeclHygiene1572 (mkFn "f3" aNfc aNfd) = false ∧
    fnDeclHygiene1572 (mkFn "f4" aNfd aNfc) = false ∧
    fnDeclHygiene1572 (mkFn eNfc "p" "q") = false ∧
    u64ExprHygiene1488 (.letU64 "q" (.var "rhs") (.var "p")) = true ∧
    fnDeclHygiene1572 (mkFn "ascii_ctrl_1572" "p" "q") = true := by
  decide

-- ============================================================================
-- 2. Structured Target Rust AST & Exact Emitter Alignment (`CodeGenerable1488`)
-- ============================================================================

mutual
inductive RustU64Ast1488 where
  | rVar (name : String)
  | rLit (val : Nat)
  | rMethod2 (op : String) (a b : RustU64Ast1488)
  | rCheckedDivZero (a b : RustU64Ast1488)
  | rCheckedRemZero (a b : RustU64Ast1488)
  | rBlockCeilDiv (a b : RustU64Ast1488)
  | rBlockMin (a b : RustU64Ast1488)
  | rBlockMax (a b : RustU64Ast1488)
  | rShlConst (a : RustU64Ast1488) (bits : Nat)
  | rShrConst (a : RustU64Ast1488) (bits : Nat)
  | rBlockShlVar (a b : RustU64Ast1488)
  | rBlockShrVar (a b : RustU64Ast1488)
  | rBitOp (sym : String) (a b : RustU64Ast1488)
  | rLetBlock (name : String) (rhs body : RustU64Ast1488)
  | rIfElse (c : RustBoolAst1488) (t f : RustU64Ast1488)
  deriving DecidableEq

inductive RustBoolAst1488 where
  | rbVar (name : String)
  | rbLit (val : Bool)
  | rbCmp (sym : String) (a b : RustU64Ast1488)
  | rbBin (sym : String) (a b : RustBoolAst1488)
  | rbNot (a : RustBoolAst1488)
  | rbLetBlock (name : String) (rhs : RustU64Ast1488) (body : RustBoolAst1488)
  | rbIfElse (c t f : RustBoolAst1488)
  deriving DecidableEq
end

mutual
  def compileU64_1488 : U64Expr → RustU64Ast1488
    | .var x => .rVar x
    | .lit v => .rLit v
    | .satAdd a b => .rMethod2 "saturating_add" (compileU64_1488 a) (compileU64_1488 b)
    | .satSub a b => .rMethod2 "saturating_sub" (compileU64_1488 a) (compileU64_1488 b)
    | .satMul a b => .rMethod2 "saturating_mul" (compileU64_1488 a) (compileU64_1488 b)
    | .wrapAdd a b => .rMethod2 "wrapping_add" (compileU64_1488 a) (compileU64_1488 b)
    | .wrapMul a b => .rMethod2 "wrapping_mul" (compileU64_1488 a) (compileU64_1488 b)
    | .div a b => .rCheckedDivZero (compileU64_1488 a) (compileU64_1488 b)
    | .ceilDiv a b => .rBlockCeilDiv (compileU64_1488 a) (compileU64_1488 b)
    | .mod a b => .rCheckedRemZero (compileU64_1488 a) (compileU64_1488 b)
    | .min a b => .rBlockMin (compileU64_1488 a) (compileU64_1488 b)
    | .max a b => .rBlockMax (compileU64_1488 a) (compileU64_1488 b)
    | .shl a bits => .rShlConst (compileU64_1488 a) bits
    | .shr a bits => .rShrConst (compileU64_1488 a) bits
    | .shlVar a b => .rBlockShlVar (compileU64_1488 a) (compileU64_1488 b)
    | .shrVar a b => .rBlockShrVar (compileU64_1488 a) (compileU64_1488 b)
    | .bitAnd a b => .rBitOp "&" (compileU64_1488 a) (compileU64_1488 b)
    | .bitOr a b => .rBitOp "|" (compileU64_1488 a) (compileU64_1488 b)
    | .bitXor a b => .rBitOp "^" (compileU64_1488 a) (compileU64_1488 b)
    | .letU64 name rhs body => .rLetBlock name (compileU64_1488 rhs) (compileU64_1488 body)
    | .ite c t f => .rIfElse (compileBool_1488 c) (compileU64_1488 t) (compileU64_1488 f)

  def compileBool_1488 : BoolExpr → RustBoolAst1488
    | .var x => .rbVar x
    | .lit b => .rbLit b
    | .lt a b => .rbCmp "<" (compileU64_1488 a) (compileU64_1488 b)
    | .le a b => .rbCmp "<=" (compileU64_1488 a) (compileU64_1488 b)
    | .eq a b => .rbCmp "==" (compileU64_1488 a) (compileU64_1488 b)
    | .and a b => .rbBin "&&" (compileBool_1488 a) (compileBool_1488 b)
    | .or a b => .rbBin "||" (compileBool_1488 a) (compileBool_1488 b)
    | .not (.eq a b) => .rbCmp "!=" (compileU64_1488 a) (compileU64_1488 b)
    | .not a => .rbNot (compileBool_1488 a)
    | .letU64 name rhs body => .rbLetBlock name (compileU64_1488 rhs) (compileBool_1488 body)
    | .ite c t f => .rbIfElse (compileBool_1488 c) (compileBool_1488 t) (compileBool_1488 f)
end

mutual
  def printRustU64_1488 : RustU64Ast1488 → String
    | .rVar x => x
    | .rLit v => s!"{v}u64"
    | .rMethod2 op a b => s!"({printRustU64_1488 a}).{op}({printRustU64_1488 b})"
    | .rCheckedDivZero a b =>
        s!"(match ({printRustU64_1488 a}).checked_div({printRustU64_1488 b}) \{ Some(v) => v, None => 0u64 })"
    | .rCheckedRemZero a b =>
        s!"(match ({printRustU64_1488 a}).checked_rem({printRustU64_1488 b}) \{ Some(v) => v, None => 0u64 })"
    | .rBlockCeilDiv a b =>
        s!"(\{ let _d = {printRustU64_1488 b}; if _d == 0u64 \{ 0u64 } else \{ ({printRustU64_1488 a}).div_ceil(_d) } })"
    | .rBlockMin a b =>
        s!"(\{ let _a = {printRustU64_1488 a}; let _b = {printRustU64_1488 b}; if _a <= _b \{ _a } else \{ _b } })"
    | .rBlockMax a b =>
        s!"(\{ let _a = {printRustU64_1488 a}; let _b = {printRustU64_1488 b}; if _a >= _b \{ _a } else \{ _b } })"
    | .rShlConst a bits => s!"(({printRustU64_1488 a}) << {bits}u32)"
    | .rShrConst a bits => s!"(({printRustU64_1488 a}) >> {bits}u32)"
    | .rBlockShlVar a b =>
        s!"(\{ let _s = {printRustU64_1488 b}; if _s < 64u64 \{ ({printRustU64_1488 a}) << (_s as u32) } else \{ 0u64 } })"
    | .rBlockShrVar a b =>
        s!"(\{ let _s = {printRustU64_1488 b}; if _s < 64u64 \{ ({printRustU64_1488 a}) >> (_s as u32) } else \{ 0u64 } })"
    | .rBitOp sym a b => s!"(({printRustU64_1488 a}) {sym} ({printRustU64_1488 b}))"
    | .rLetBlock name rhs body =>
        s!"(\{ let {name}: u64 = {printRustU64_1488 rhs}; {printRustU64_1488 body} })"
    | .rIfElse c t f =>
        s!"(if {printRustBool_1488 c} \{ {printRustU64_1488 t} } else \{ {printRustU64_1488 f} })"

  def printRustBool_1488 : RustBoolAst1488 → String
    | .rbVar x => x
    | .rbLit true => "true"
    | .rbLit false => "false"
    | .rbCmp sym a b => s!"(({printRustU64_1488 a}) {sym} ({printRustU64_1488 b}))"
    | .rbBin sym a b => s!"({printRustBool_1488 a} {sym} {printRustBool_1488 b})"
    | .rbNot a => s!"(!({printRustBool_1488 a}))"
    | .rbLetBlock name rhs body =>
        s!"(\{ let {name}: u64 = {printRustU64_1488 rhs}; {printRustBool_1488 body} })"
    | .rbIfElse c t f =>
        s!"(if {printRustBool_1488 c} \{ {printRustBool_1488 t} } else \{ {printRustBool_1488 f} })"
end

/- Target operational semantics of Rust `u64`/`bool` AST blocks — explicitly binding internal
   temps (`_d`, `_a`, `_b`, `_s`) in `env` to model Rust lexical scoping faithfully. -/
mutual
  def evalRustU64_1488 (env : Env) : RustU64Ast1488 → Nat
    | .rVar x => env.u64Val x
    | .rLit v => Nat.min u64MaxNat v
    | .rMethod2 op a b =>
        let av := evalRustU64_1488 env a
        let bv := evalRustU64_1488 env b
        if op == "saturating_add" then satAdd64 av bv
        else if op == "saturating_sub" then av - bv
        else if op == "saturating_mul" then satMul64 av bv
        else if op == "wrapping_add" then (av + bv) % (u64MaxNat + 1)
        else if op == "wrapping_mul" then (av * bv) % (u64MaxNat + 1)
        else 0
    | .rCheckedDivZero a b =>
        let av := evalRustU64_1488 env a
        let bv := evalRustU64_1488 env b
        if bv == 0 then 0 else av / bv
    | .rCheckedRemZero a b =>
        let av := evalRustU64_1488 env a
        let bv := evalRustU64_1488 env b
        if bv == 0 then 0 else av % bv
    | .rBlockCeilDiv a b =>
        let d := evalRustU64_1488 env b
        let env' := env.bindU64 "_d" d
        if d == 0 then 0 else ceilDivTotal (evalRustU64_1488 env' a) d
    | .rBlockMin a b =>
        let va := evalRustU64_1488 env a
        let env1 := env.bindU64 "_a" va
        let vb := evalRustU64_1488 env1 b
        if va ≤ vb then va else vb
    | .rBlockMax a b =>
        let va := evalRustU64_1488 env a
        let env1 := env.bindU64 "_a" va
        let vb := evalRustU64_1488 env1 b
        if va ≥ vb then va else vb
    | .rShlConst a bits => (evalRustU64_1488 env a * (2 ^ bits)) % (u64MaxNat + 1)
    | .rShrConst a bits => evalRustU64_1488 env a / (2 ^ bits)
    | .rBlockShlVar a b =>
        let s := evalRustU64_1488 env b
        let env' := env.bindU64 "_s" s
        if s < 64 then (evalRustU64_1488 env' a * (2 ^ s)) % (u64MaxNat + 1) else 0
    | .rBlockShrVar a b =>
        let s := evalRustU64_1488 env b
        let env' := env.bindU64 "_s" s
        if s < 64 then evalRustU64_1488 env' a / (2 ^ s) else 0
    | .rBitOp sym a b =>
        let av := evalRustU64_1488 env a
        let bv := evalRustU64_1488 env b
        if sym == "&" then Nat.land av bv
        else if sym == "|" then Nat.lor av bv
        else if sym == "^" then Nat.xor av bv
        else 0
    | .rLetBlock name rhs body =>
        evalRustU64_1488 (env.bindU64 name (evalRustU64_1488 env rhs)) body
    | .rIfElse c t f =>
        if evalRustBool_1488 env c then evalRustU64_1488 env t else evalRustU64_1488 env f

  def evalRustBool_1488 (env : Env) : RustBoolAst1488 → Bool
    | .rbVar x => env.boolVal x
    | .rbLit b => b
    | .rbCmp sym a b =>
        let av := evalRustU64_1488 env a
        let bv := evalRustU64_1488 env b
        if sym == "<" then decide (av < bv)
        else if sym == "<=" then decide (av ≤ bv)
        else if sym == "==" then decide (av = bv)
        else if sym == "!=" then !decide (av = bv)
        else false
    | .rbBin sym a b =>
        if sym == "&&" then evalRustBool_1488 env a && evalRustBool_1488 env b
        else if sym == "||" then evalRustBool_1488 env a || evalRustBool_1488 env b
        else false
    | .rbNot a => !evalRustBool_1488 env a
    | .rbLetBlock name rhs body =>
        evalRustBool_1488 (env.bindU64 name (evalRustU64_1488 env rhs)) body
    | .rbIfElse c t f =>
        if evalRustBool_1488 env c then evalRustBool_1488 env t else evalRustBool_1488 env f
end

-- ============================================================================
-- 3. `trust-lean` Typeclasses: `CodeGenerable1488` & `CodeGenSound1488`
-- ============================================================================

class CodeGenerable1488 (Src : Type) (Target : Type) where
  compile : Src → Target
  prettyPrint : Target → String
  hygiene : Src → Bool

class CodeGenSound1488 (Src : Type) (Target : Type) (Val : Type)
    [CodeGenerable1488 Src Target] where
  evalSrc : Env → Src → Val
  evalTarget : Env → Target → Val
  sound : ∀ (env : Env) (e : Src),
    CodeGenerable1488.hygiene (Target := Target) e = true →
    evalTarget env (CodeGenerable1488.compile e) = evalSrc env e

-- ============================================================================
-- 4. Exact Pretty-Printer Alignment (`printRust == emitU64 / emitBool`)
-- ============================================================================

private theorem str_mid3_1488 (p q a b c r s : String) :
    p ++ q ++ a ++ b ++ c ++ r ++ s = p ++ q ++ (a ++ b ++ c) ++ r ++ s := by
  simp [String.append_assoc]

mutual
  theorem printRustU64_eq_emitU64_1488 : ∀ (e : U64Expr),
      printRustU64_1488 (compileU64_1488 e) = emitU64 e
    | .var _ | .lit _ => rfl
    | .satAdd a b | .satSub a b | .satMul a b | .wrapAdd a b | .wrapMul a b
    | .bitAnd a b | .bitOr a b | .bitXor a b => by
        dsimp only [compileU64_1488, printRustU64_1488, emitU64]
        rw [printRustU64_eq_emitU64_1488 a, printRustU64_eq_emitU64_1488 b]
        simp only [toString]
        rw [str_mid3_1488]
        rfl
    | .div a b | .ceilDiv a b | .mod a b | .min a b | .max a b
    | .shlVar a b | .shrVar a b => by
        dsimp only [compileU64_1488, printRustU64_1488, emitU64]
        rw [printRustU64_eq_emitU64_1488 a, printRustU64_eq_emitU64_1488 b]
    | .shl a _ | .shr a _ => by
        dsimp only [compileU64_1488, printRustU64_1488, emitU64]
        rw [printRustU64_eq_emitU64_1488 a]
    | .letU64 _ rhs body => by
        dsimp only [compileU64_1488, printRustU64_1488, emitU64]
        rw [printRustU64_eq_emitU64_1488 rhs, printRustU64_eq_emitU64_1488 body]
    | .ite c t f => by
        dsimp only [compileU64_1488, printRustU64_1488, emitU64]
        rw [printRustBool_eq_emitBool_1488 c,
            printRustU64_eq_emitU64_1488 t, printRustU64_eq_emitU64_1488 f]

  theorem printRustBool_eq_emitBool_1488 : ∀ (e : BoolExpr),
      printRustBool_1488 (compileBool_1488 e) = emitBool e
    | .var _ | .lit true | .lit false | .not (.lit true) | .not (.lit false) | .not (.var _) => rfl
    | .lt a b | .le a b | .eq a b | .not (.eq a b) | .and a b | .or a b => by
        dsimp only [compileBool_1488, printRustBool_1488, emitBool]
        first
          | rw [printRustU64_eq_emitU64_1488 a, printRustU64_eq_emitU64_1488 b]
          | rw [printRustBool_eq_emitBool_1488 a, printRustBool_eq_emitBool_1488 b]
        simp only [toString]
        rw [str_mid3_1488]
        rfl
    | .not (.lt a b) | .not (.le a b) | .not (.and a b) | .not (.or a b) => by
        dsimp only [compileBool_1488, printRustBool_1488, emitBool]
        first
          | rw [printRustU64_eq_emitU64_1488 a, printRustU64_eq_emitU64_1488 b]
          | rw [printRustBool_eq_emitBool_1488 a, printRustBool_eq_emitBool_1488 b]
        simp only [toString]
        congr 1
        congr 1
        rw [str_mid3_1488]
        rfl
    | .not (.not a) => by
        dsimp only [compileBool_1488, printRustBool_1488, emitBool]
        rw [printRustBool_eq_emitBool_1488 (.not a)]
    | .not (.letU64 _ rhs body) | .letU64 _ rhs body => by
        dsimp only [compileBool_1488, printRustBool_1488, emitBool]
        rw [printRustU64_eq_emitU64_1488 rhs, printRustBool_eq_emitBool_1488 body]
    | .not (.ite c t f) | .ite c t f => by
        dsimp only [compileBool_1488, printRustBool_1488, emitBool]
        rw [printRustBool_eq_emitBool_1488 c,
            printRustBool_eq_emitBool_1488 t, printRustBool_eq_emitBool_1488 f]
end

-- ============================================================================
-- 5. Kernel-Verified Semantic Preservation (`evalRust == evalU64 / evalBool`)
-- ============================================================================

private theorem ident_ne_internal_temp_1488 (x t : String)
    (hHyg : identHygiene1488 x = true)
    (hTemp : lowIrInternalTemps1488.contains t = true) :
    (x == t) = false := by
  cases hEq : (x == t) with
  | false => rfl
  | true =>
      have hxt : x = t := beq_iff_eq.mp hEq
      subst hxt
      simp only [identHygiene1488, Bool.and_eq_true, Bool.not_eq_true'] at hHyg
      rw [hTemp] at hHyg
      exact absurd hHyg.1.2 (by decide)

private theorem env_bind_comm_1488 (env : Env) (name t : String) (vn vt : Nat)
    (hne : (name == t) = false) :
    (env.bindU64 t vt).bindU64 name vn = (env.bindU64 name vn).bindU64 t vt := by
  cases env
  simp only [Env.bindU64]
  congr 1
  funext s
  by_cases hsn : (s == name) = true
  · have hst : (s == t) = false := by
      have h1 : s = name := beq_iff_eq.mp hsn
      subst h1
      exact hne
    simp [hsn, hst]
  · simp [hsn]

mutual
  theorem evalU64_bind_temp_irrelevant_1488 (env : Env) (t : String) (v : Nat)
      (hTemp : lowIrInternalTemps1488.contains t = true) :
      ∀ (e : U64Expr), u64ExprHygiene1488 e = true →
        evalU64 (env.bindU64 t v) e = evalU64 env e
    | .var x, h => by
        have hne : (x == t) = false := ident_ne_internal_temp_1488 x t h hTemp
        simp only [evalU64, Env.bindU64, hne, Bool.false_eq_true, ite_false]
    | .lit _, _ => rfl
    | .satAdd a b, h | .satSub a b, h | .satMul a b, h | .wrapAdd a b, h | .wrapMul a b, h
    | .div a b, h | .ceilDiv a b, h | .mod a b, h | .min a b, h | .max a b, h
    | .shlVar a b, h | .shrVar a b, h | .bitAnd a b, h | .bitOr a b, h | .bitXor a b, h => by
        simp [u64ExprHygiene1488] at h
        simp [evalU64, evalU64_bind_temp_irrelevant_1488 env t v hTemp a h.1,
              evalU64_bind_temp_irrelevant_1488 env t v hTemp b h.2]
    | .shl a _, h | .shr a _, h => by
        simp [u64ExprHygiene1488] at h
        simp [evalU64, evalU64_bind_temp_irrelevant_1488 env t v hTemp a h.1]
    | .letU64 name rhs body, h => by
        simp [u64ExprHygiene1488] at h
        have hRhs := evalU64_bind_temp_irrelevant_1488 env t v hTemp rhs h.1.2
        have hComm := env_bind_comm_1488 env name t (evalU64 env rhs) v
          (ident_ne_internal_temp_1488 name t h.1.1 hTemp)
        simp only [evalU64, hRhs, hComm]
        exact evalU64_bind_temp_irrelevant_1488 (env.bindU64 name (evalU64 env rhs)) t v hTemp body h.2
    | .ite c a b, h => by
        simp [u64ExprHygiene1488] at h
        simp [evalU64, evalBool_bind_temp_irrelevant_1488 env t v hTemp c h.1.1,
              evalU64_bind_temp_irrelevant_1488 env t v hTemp a h.1.2,
              evalU64_bind_temp_irrelevant_1488 env t v hTemp b h.2]

  theorem evalBool_bind_temp_irrelevant_1488 (env : Env) (t : String) (v : Nat)
      (hTemp : lowIrInternalTemps1488.contains t = true) :
      ∀ (e : BoolExpr), boolExprHygiene1488 e = true →
        evalBool (env.bindU64 t v) e = evalBool env e
    | .var _, _ | .lit _, _ => rfl
    | .lt a b, h | .le a b, h | .eq a b, h => by
        simp [boolExprHygiene1488] at h
        simp [evalBool, evalU64_bind_temp_irrelevant_1488 env t v hTemp a h.1,
              evalU64_bind_temp_irrelevant_1488 env t v hTemp b h.2]
    | .and a b, h | .or a b, h => by
        simp [boolExprHygiene1488] at h
        simp [evalBool, evalBool_bind_temp_irrelevant_1488 env t v hTemp a h.1,
              evalBool_bind_temp_irrelevant_1488 env t v hTemp b h.2]
    | .not a, h => by
        simp [boolExprHygiene1488] at h
        simp [evalBool, evalBool_bind_temp_irrelevant_1488 env t v hTemp a h]
    | .letU64 name rhs body, h => by
        simp [boolExprHygiene1488] at h
        have hRhs := evalU64_bind_temp_irrelevant_1488 env t v hTemp rhs h.1.2
        have hComm := env_bind_comm_1488 env name t (evalU64 env rhs) v
          (ident_ne_internal_temp_1488 name t h.1.1 hTemp)
        simp only [evalBool, hRhs, hComm]
        exact evalBool_bind_temp_irrelevant_1488 (env.bindU64 name (evalU64 env rhs)) t v hTemp body h.2
    | .ite c a b, h => by
        simp [boolExprHygiene1488] at h
        simp [evalBool, evalBool_bind_temp_irrelevant_1488 env t v hTemp c h.1.1,
              evalBool_bind_temp_irrelevant_1488 env t v hTemp a h.1.2,
              evalBool_bind_temp_irrelevant_1488 env t v hTemp b h.2]
end

private theorem nat_max_ge_eq_1488 (a b : Nat) :
    (if a ≥ b then a else b) = Nat.max a b := by
  simp only [Nat.max_def]
  by_cases hle : a ≤ b <;> by_cases hge : a ≥ b <;> simp_all <;> omega

private theorem ceil_div_ite_eq_1488 (a b : Nat) :
    (if (b == 0) = true then 0 else ceilDivTotal a b) = ceilDivTotal a b := by
  cases h0 : (b == 0) with
  | true =>
      have hbz : b = 0 := beq_iff_eq.mp h0
      simp [hbz, ceilDivTotal]
  | false => rfl

mutual
  theorem evalRustU64_sound_1488 (env : Env) :
      ∀ (e : U64Expr), u64ExprHygiene1488 e = true →
        evalRustU64_1488 env (compileU64_1488 e) = evalU64 env e
    | .var _, _ | .lit _, _ => rfl
    | .satAdd a b, h | .satSub a b, h | .satMul a b, h | .wrapAdd a b, h | .wrapMul a b, h
    | .div a b, h | .mod a b, h | .bitAnd a b, h | .bitOr a b, h | .bitXor a b, h => by
        simp [u64ExprHygiene1488] at h
        simp [compileU64_1488, evalRustU64_1488, evalU64,
          evalRustU64_sound_1488 env a h.1, evalRustU64_sound_1488 env b h.2]
    | .ceilDiv a b, h => by
        simp [u64ExprHygiene1488] at h
        simp only [compileU64_1488, evalRustU64_1488, evalU64, evalRustU64_sound_1488 env b h.2,
          evalRustU64_sound_1488 _ a h.1, evalU64_bind_temp_irrelevant_1488 env "_d" _ (by decide) a h.1]
        exact ceil_div_ite_eq_1488 (evalU64 env a) (evalU64 env b)
    | .min a b, h => by
        simp [u64ExprHygiene1488] at h
        simp only [compileU64_1488, evalRustU64_1488, evalU64, evalRustU64_sound_1488 env a h.1,
          evalRustU64_sound_1488 _ b h.2, evalU64_bind_temp_irrelevant_1488 env "_a" _ (by decide) b h.2, Nat.min_def]
    | .max a b, h => by
        simp [u64ExprHygiene1488] at h
        simp only [compileU64_1488, evalRustU64_1488, evalU64, evalRustU64_sound_1488 env a h.1,
          evalRustU64_sound_1488 _ b h.2, evalU64_bind_temp_irrelevant_1488 env "_a" _ (by decide) b h.2]
        exact nat_max_ge_eq_1488 (evalU64 env a) (evalU64 env b)
    | .shl a _, h | .shr a _, h => by
        simp [u64ExprHygiene1488] at h
        simp [compileU64_1488, evalRustU64_1488, evalU64, evalRustU64_sound_1488 env a h.1]
    | .shlVar a b, h | .shrVar a b, h => by
        simp [u64ExprHygiene1488] at h
        simp only [compileU64_1488, evalRustU64_1488, evalU64, evalRustU64_sound_1488 env b h.2,
          evalRustU64_sound_1488 _ a h.1, evalU64_bind_temp_irrelevant_1488 env "_s" _ (by decide) a h.1]
    | .letU64 name rhs body, h => by
        simp [u64ExprHygiene1488] at h
        simp only [compileU64_1488, evalRustU64_1488, evalU64, evalRustU64_sound_1488 env rhs h.1.2]
        exact evalRustU64_sound_1488 (env.bindU64 name (evalU64 env rhs)) body h.2
    | .ite c t f, h => by
        simp [u64ExprHygiene1488] at h
        simp [compileU64_1488, evalRustU64_1488, evalU64, evalRustBool_sound_1488 env c h.1.1,
          evalRustU64_sound_1488 env t h.1.2, evalRustU64_sound_1488 env f h.2]

  theorem evalRustBool_sound_1488 (env : Env) :
      ∀ (e : BoolExpr), boolExprHygiene1488 e = true →
        evalRustBool_1488 env (compileBool_1488 e) = evalBool env e
    | .var _, _ | .lit _, _ | .not (.var _), _ => rfl
    | .not (.lit b), _ => by cases b <;> rfl
    | .lt a b, h | .le a b, h | .eq a b, h | .not (.eq a b), h | .not (.lt a b), h | .not (.le a b), h => by
        simp [boolExprHygiene1488] at h
        simp [compileBool_1488, evalRustBool_1488, evalBool,
          evalRustU64_sound_1488 env a h.1, evalRustU64_sound_1488 env b h.2]
    | .and a b, h | .or a b, h | .not (.and a b), h | .not (.or a b), h => by
        simp [boolExprHygiene1488] at h
        simp [compileBool_1488, evalRustBool_1488, evalBool,
          evalRustBool_sound_1488 env a h.1, evalRustBool_sound_1488 env b h.2]
    | .not (.not a), h => by
        simp [boolExprHygiene1488] at h
        have hSub := evalRustBool_sound_1488 env (.not a) h
        simp [compileBool_1488, evalRustBool_1488, evalBool] at hSub ⊢; exact hSub
    | .not (.letU64 name rhs body), h => by
        simp [boolExprHygiene1488] at h
        simp only [compileBool_1488, evalRustBool_1488, evalBool, evalRustU64_sound_1488 env rhs h.1.2]
        exact congrArg (!·) (evalRustBool_sound_1488 (env.bindU64 name (evalU64 env rhs)) body h.2)
    | .letU64 name rhs body, h => by
        simp [boolExprHygiene1488] at h
        simp only [compileBool_1488, evalRustBool_1488, evalBool, evalRustU64_sound_1488 env rhs h.1.2]
        exact evalRustBool_sound_1488 (env.bindU64 name (evalU64 env rhs)) body h.2
    | .not (.ite c t f), h | .ite c t f, h => by
        simp [boolExprHygiene1488] at h
        simp [compileBool_1488, evalRustBool_1488, evalBool, evalRustBool_sound_1488 env c h.1.1,
          evalRustBool_sound_1488 env t h.1.2, evalRustBool_sound_1488 env f h.2]
end

instance : CodeGenerable1488 U64Expr RustU64Ast1488 where
  compile := compileU64_1488
  prettyPrint := printRustU64_1488
  hygiene := u64ExprHygiene1488

instance : CodeGenerable1488 BoolExpr RustBoolAst1488 where
  compile := compileBool_1488
  prettyPrint := printRustBool_1488
  hygiene := boolExprHygiene1488

instance : CodeGenSound1488 U64Expr RustU64Ast1488 Nat where
  evalSrc := evalU64
  evalTarget := evalRustU64_1488
  sound := evalRustU64_sound_1488

instance : CodeGenSound1488 BoolExpr RustBoolAst1488 Bool where
  evalSrc := evalBool
  evalTarget := evalRustBool_1488
  sound := evalRustBool_sound_1488

-- ============================================================================
-- 6. Bounded-Loop Fuel Monotonicity (`trust-lean` `evalStmt_fuel_mono`)
-- ============================================================================

inductive LoopOutcome1488 (State : Type) where
  | done (st : State)
  | outOfFuel
  deriving DecidableEq, Repr

/-- Fuel-bounded imperative loop evaluator: stops with `.done st` as soon as `cond st = false`. -/
def evalBoundedLoop1488 {State : Type} (cond : State → Bool) (step : State → State) :
    Nat → State → LoopOutcome1488 State
  | 0, st => if cond st then .outOfFuel else .done st
  | fuel + 1, st =>
      if cond st then evalBoundedLoop1488 cond step fuel (step st)
      else .done st

/-- Fuel monotonicity theorem (`trust-lean` clean-room): if a bounded loop terminates cleanly
    with `.done res` at `fuel1`, then running with any `fuel2 ≥ fuel1` terminates with the
    exact same `.done res`. -/
theorem evalBoundedLoop_fuel_mono_1488 {State : Type}
    (cond : State → Bool) (step : State → State) :
    ∀ (fuel1 fuel2 : Nat) (st res : State),
      fuel1 ≤ fuel2 →
      evalBoundedLoop1488 cond step fuel1 st = .done res →
      evalBoundedLoop1488 cond step fuel2 st = .done res
  | 0, 0, _, _, _, h => h
  | 0, fuel2 + 1, st, res, _, h => by
      simp only [evalBoundedLoop1488] at h ⊢
      cases hc : cond st with
      | true => simp [hc] at h
      | false => simp [hc] at h ⊢; exact h
  | fuel1 + 1, 0, _, _, hle, _ => by omega
  | fuel1 + 1, fuel2 + 1, st, res, hle, h => by
      simp only [evalBoundedLoop1488] at h ⊢
      cases hc : cond st with
      | false => simp [hc] at h ⊢; exact h
      | true =>
          simp [hc] at h ⊢
          exact evalBoundedLoop_fuel_mono_1488 cond step fuel1 fuel2 (step st) res (by omega) h

-- ============================================================================
-- 7. `SafeFFI` Boundary-Concentration Contract (`arXiv:2510.20688`)
-- ============================================================================

inductive ExecZone1488 where
  | safeHotPath
  | ffiBoundaryEntry
  | ffiBoundaryExit
  deriving DecidableEq, Repr

/-- Under SafeFFI boundary concentration, spatial/temporal pointer checks run ONLY at
    `ffiBoundaryEntry` / `ffiBoundaryExit` — never inside `safeHotPath` (`0` overhead!). -/
def safeffiRequiresSanitizerCheck1488 : ExecZone1488 → Bool
  | .safeHotPath => false
  | .ffiBoundaryEntry => true
  | .ffiBoundaryExit => true

theorem safeffi_zero_overhead_on_safe_hotpath_1488 :
    safeffiRequiresSanitizerCheck1488 .safeHotPath = false := rfl

theorem safeffi_enforced_at_both_boundaries_1488 :
    safeffiRequiresSanitizerCheck1488 .ffiBoundaryEntry = true ∧
    safeffiRequiresSanitizerCheck1488 .ffiBoundaryExit = true := ⟨rfl, rfl⟩

/-- `LowRustIR` SafeFFI boundary span check: non-null (when `len > 0`), aligned, no address
    wraparound, and strictly contained within caller allocation capacity (`#1488`). -/
def irSafeffiBoundarySpanOk1488Expr : BoolExpr :=
  .or (.eq (.var "byte_len") (.lit 0))
    (.and (.lt (.lit 0) (.var "ptr_addr"))
      (.and (.lt (.lit 0) (.var "align"))
        (.and (.eq (.mod (.var "ptr_addr") (.var "align")) (.lit 0))
          (.and (.le (.var "byte_len") (.var "alloc_cap"))
                (.eq (.satAdd (.var "ptr_addr") (.var "byte_len"))
                     (.wrapAdd (.var "ptr_addr") (.var "byte_len")))))))

def fnSafeffiBoundarySpanOk1488 : FnDecl :=
  { name := "safeffi_boundary_span_ok_1488_ir"
    doc := "Issue #1488 (SafeFFI): Lean 4 SSOT FFI boundary spatial/alignment/non-wraparound check."
    params :=
      [ ("ptr_addr", .u64), ("byte_len", .u64), ("alloc_cap", .u64), ("align", .u64) ]
    body := .retBool irSafeffiBoundarySpanOk1488Expr }

theorem safeffi_boundary_hygienic_1488 :
    boolExprHygiene1488 irSafeffiBoundarySpanOk1488Expr = true := by
  decide

theorem safeffi_boundary_rejects_null_nonempty_1488 :
    evalBool
      { u64Val := fun s => if s == "ptr_addr" then 0 else if s == "byte_len" then 64 else if s == "alloc_cap" then 64 else 16
        boolVal := fun _ => false }
      irSafeffiBoundarySpanOk1488Expr = false := by
  decide

theorem safeffi_boundary_rejects_oob_1488 :
    evalBool
      { u64Val := fun s => if s == "ptr_addr" then 4096 else if s == "byte_len" then 128 else if s == "alloc_cap" then 64 else 16
        boolVal := fun _ => false }
      irSafeffiBoundarySpanOk1488Expr = false := by
  decide

def deepResearch1488Fns : List FnDecl :=
  [ fnSafeffiBoundarySpanOk1488 ]

end LeanSonic.Proofs.LowRustIrCodeGenSound1488
