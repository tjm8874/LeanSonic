/-
  LeanSonic v3.0.0 — Layer 2 Typed Low-Level Rust IR (`Core/LowRustIR.lean`)
  ==========================================================================
  Tiny, total, formally evaluated AST for physical-adjacent Rust functions:
  - Zero recursion -> trivially terminating, 100% pure `#[inline] pub const fn`.
  - Explicit `letU64` bindings eliminate expression duplication (e.g. `carveout`, `grid_x`).
  - Explicit 64-bit unsigned overflow semantics (`satAdd`, `satSub`, `satMul`, `ceilDiv`,
    checked `div`/`mod` -> Rust `checked_div`/`checked_rem`, zero Clippy warnings on Rust 1.96+).
  - Theorems are proved directly over `evalU64` / `evalBool` in Lean 4 (`0 sorry`, `0 custom axiom`),
    then `emitRustModule` prints 1-to-1 Rust into `crates/leansonic-core/src/generated_low_ir.rs`.
-/

import LeanSonic.Core.HardwareAxioms

namespace LeanSonic.Core.LowRustIR

open LeanSonic.Core.HardwareAxioms

inductive Ty where
  | u64
  | bool
  deriving Repr, DecidableEq

mutual
/-- Typed arithmetic expression yielding `u64` (modeled as `Nat ≤ u64MaxNat`). -/
inductive U64Expr where
  | var (name : String)
  | lit (val : Nat)
  | satAdd (a b : U64Expr)
  | satSub (a b : U64Expr)
  | satMul (a b : U64Expr)
  | wrapAdd (a b : U64Expr)
  | wrapMul (a b : U64Expr)
  | div (a b : U64Expr)
  | ceilDiv (a b : U64Expr)
  | mod (a b : U64Expr)
  | min (a b : U64Expr)
  | max (a b : U64Expr)
  | shl (a : U64Expr) (bits : Nat)
  | shr (a : U64Expr) (bits : Nat)
  | shlVar (a b : U64Expr)
  | shrVar (a b : U64Expr)
  | bitAnd (a b : U64Expr)
  | bitOr (a b : U64Expr)
  | bitXor (a b : U64Expr)
  | letU64 (name : String) (rhs body : U64Expr)
  | ite (cond : BoolExpr) (t f : U64Expr)
  deriving DecidableEq

/-- Typed boolean expression yielding `bool`. -/
inductive BoolExpr where
  | var (name : String)
  | lit (val : Bool)
  | lt (a b : U64Expr)
  | le (a b : U64Expr)
  | eq (a b : U64Expr)
  | and (a b : BoolExpr)
  | or (a b : BoolExpr)
  | not (a : BoolExpr)
  | letU64 (name : String) (rhs : U64Expr) (body : BoolExpr)
  | ite (cond t f : BoolExpr)
  deriving DecidableEq
end

/-- Variable environment for formal evaluation. -/
structure Env where
  u64Val : String → Nat
  boolVal : String → Bool

def Env.bindU64 (env : Env) (name : String) (v : Nat) : Env :=
  { env with u64Val := fun s => if s == name then v else env.u64Val s }

mutual
  def evalU64 (env : Env) : U64Expr → Nat
    | .var x => env.u64Val x
    | .lit v => Nat.min u64MaxNat v
    | .satAdd a b => satAdd64 (evalU64 env a) (evalU64 env b)
    | .satSub a b => evalU64 env a - evalU64 env b
    | .satMul a b => satMul64 (evalU64 env a) (evalU64 env b)
    | .wrapAdd a b => (evalU64 env a + evalU64 env b) % (u64MaxNat + 1)
    | .wrapMul a b => (evalU64 env a * evalU64 env b) % (u64MaxNat + 1)
    | .div a b =>
        let bv := evalU64 env b
        if bv == 0 then 0 else evalU64 env a / bv
    | .ceilDiv a b => ceilDivTotal (evalU64 env a) (evalU64 env b)
    | .mod a b =>
        let bv := evalU64 env b
        if bv == 0 then 0 else evalU64 env a % bv
    | .min a b => Nat.min (evalU64 env a) (evalU64 env b)
    | .max a b => Nat.max (evalU64 env a) (evalU64 env b)
    | .shl a bits => (evalU64 env a * (2 ^ bits)) % (u64MaxNat + 1)
    | .shr a bits => evalU64 env a / (2 ^ bits)
    | .shlVar a b =>
        let sv := evalU64 env b
        if sv < 64 then (evalU64 env a * (2 ^ sv)) % (u64MaxNat + 1) else 0
    | .shrVar a b =>
        let sv := evalU64 env b
        if sv < 64 then evalU64 env a / (2 ^ sv) else 0
    | .bitAnd a b => Nat.land (evalU64 env a) (evalU64 env b)
    | .bitOr a b => Nat.lor (evalU64 env a) (evalU64 env b)
    | .bitXor a b => Nat.xor (evalU64 env a) (evalU64 env b)
    | .letU64 name rhs body => evalU64 (env.bindU64 name (evalU64 env rhs)) body
    | .ite c t f => if evalBool env c then evalU64 env t else evalU64 env f

  def evalBool (env : Env) : BoolExpr → Bool
    | .var x => env.boolVal x
    | .lit b => b
    | .lt a b => decide (evalU64 env a < evalU64 env b)
    | .le a b => decide (evalU64 env a ≤ evalU64 env b)
    | .eq a b => decide (evalU64 env a = evalU64 env b)
    | .and a b => evalBool env a && evalBool env b
    | .or a b => evalBool env a || evalBool env b
    | .not a => !evalBool env a
    | .letU64 name rhs body => evalBool (env.bindU64 name (evalU64 env rhs)) body
    | .ite c t f => if evalBool env c then evalBool env t else evalBool env f
end

inductive FnBody where
  | retU64 (e : U64Expr)
  | retBool (e : BoolExpr)
  deriving DecidableEq

structure FnDecl where
  name : String
  doc : String
  params : List (String × Ty)
  body : FnBody
  deriving DecidableEq

/-! ## Deterministic 1-to-1 Rust Pretty-Printer (Minimal TCB) -/

def emitTy : Ty → String
  | .u64 => "u64"
  | .bool => "bool"

mutual
  def emitU64 : U64Expr → String
    | .var x => x
    | .lit v => s!"{v}u64"
    | .satAdd a b => s!"({emitU64 a}).saturating_add({emitU64 b})"
    | .satSub a b => s!"({emitU64 a}).saturating_sub({emitU64 b})"
    | .satMul a b => s!"({emitU64 a}).saturating_mul({emitU64 b})"
    | .wrapAdd a b => s!"({emitU64 a}).wrapping_add({emitU64 b})"
    | .wrapMul a b => s!"({emitU64 a}).wrapping_mul({emitU64 b})"
    | .div a b => s!"(match ({emitU64 a}).checked_div({emitU64 b}) \{ Some(v) => v, None => 0u64 })"
    | .ceilDiv a b => s!"(\{ let _d = {emitU64 b}; if _d == 0u64 \{ 0u64 } else \{ ({emitU64 a}).div_ceil(_d) } })"
    | .mod a b => s!"(match ({emitU64 a}).checked_rem({emitU64 b}) \{ Some(v) => v, None => 0u64 })"
    | .min a b => s!"(\{ let _a = {emitU64 a}; let _b = {emitU64 b}; if _a <= _b \{ _a } else \{ _b } })"
    | .max a b => s!"(\{ let _a = {emitU64 a}; let _b = {emitU64 b}; if _a >= _b \{ _a } else \{ _b } })"
    | .shl a bits => s!"(({emitU64 a}) << {bits}u32)"
    | .shr a bits => s!"(({emitU64 a}) >> {bits}u32)"
    | .shlVar a b => s!"(\{ let _s = {emitU64 b}; if _s < 64u64 \{ ({emitU64 a}) << (_s as u32) } else \{ 0u64 } })"
    | .shrVar a b => s!"(\{ let _s = {emitU64 b}; if _s < 64u64 \{ ({emitU64 a}) >> (_s as u32) } else \{ 0u64 } })"
    | .bitAnd a b => s!"(({emitU64 a}) & ({emitU64 b}))"
    | .bitOr a b => s!"(({emitU64 a}) | ({emitU64 b}))"
    | .bitXor a b => s!"(({emitU64 a}) ^ ({emitU64 b}))"
    | .letU64 name rhs body => s!"(\{ let {name}: u64 = {emitU64 rhs}; {emitU64 body} })"
    | .ite c t f => s!"(if {emitBool c} \{ {emitU64 t} } else \{ {emitU64 f} })"

  def emitBool : BoolExpr → String
    | .var x => x
    | .lit true => "true"
    | .lit false => "false"
    | .lt a b => s!"(({emitU64 a}) < ({emitU64 b}))"
    | .le a b => s!"(({emitU64 a}) <= ({emitU64 b}))"
    | .eq a b => s!"(({emitU64 a}) == ({emitU64 b}))"
    | .and a b => s!"({emitBool a} && {emitBool b})"
    | .or a b => s!"({emitBool a} || {emitBool b})"
    | .not (.eq a b) => s!"(({emitU64 a}) != ({emitU64 b}))"
    | .not a => s!"(!({emitBool a}))"
    | .letU64 name rhs body => s!"(\{ let {name}: u64 = {emitU64 rhs}; {emitBool body} })"
    | .ite c t f => s!"(if {emitBool c} \{ {emitBool t} } else \{ {emitBool f} })"
end

def emitFn (f : FnDecl) : String :=
  let paramStr := String.intercalate ", " (f.params.map fun (n, t) => s!"{n}: {emitTy t}")
  let (retTy, bodyStr) := match f.body with
    | .retU64 e => ("u64", emitU64 e)
    | .retBool e => ("bool", emitBool e)
  String.intercalate "\n"
    [ s!"/// {f.doc}"
    , "#[inline]"
    , "#[rustfmt::skip]"
    , "#[allow(clippy::too_many_arguments, clippy::collapsible_else_if, clippy::double_parens, unused_parens)]"
    , s!"pub const fn {f.name}({paramStr}) -> {retTy} \{"
    , s!"    {bodyStr}"
    , "}"
    ]

def emitRustModule (fns : List FnDecl) : String :=
  let header := String.intercalate "\n"
    [ "// @generated by `lake exe leansonic-gen` from `spec/LeanSonic/Core/LowRustIR.lean` and `V3Foundation.lean`."
    , "// DO NOT EDIT MANUALLY — CI Gate 1 enforces `git diff --exit-code` against Lean 4 proofs."
    ]
  header ++ "\n\n" ++ String.intercalate "\n\n" (fns.map emitFn) ++ "\n"

end LeanSonic.Core.LowRustIR
