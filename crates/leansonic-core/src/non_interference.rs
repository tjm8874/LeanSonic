//! Lean 4-Backed Cross-Model Non-Interference & Sound Regression Test Selector (`Issue #499`).
//!
//! Enforces zero soundness gap between `spec/LeanSonic/Proofs/ChangeImpactAndNonInterference.lean`
//! (emitted to `generated_non_interference.rs` by `Emit.lean`) and the physical Rust, CUDA, and
//! Lean 4 source tree:
//!   1. Every source file under `spec/`, `kernels/`, and `crates/` must match a `REPO_PATH_RULES`
//!      entry (`0` unclassified files).
//!   2. Every `crate::` / `leansonic_core::` / `mod` / `include_str!` / `Cargo.toml` dependency in
//!      Rust, `#include "..."` in CUDA, and `import LeanSonic...` in Lean 4 must stay inside
//!      `ComponentSpec::allowed_uses` (`0` cross-model edges between `inkling2`, `qwen38`, `qwen4`).
//!   3. `select_tests_for_paths` mirrors `LeanSonic.selectTests` (`sound_test_selection_complete`),
//!      selecting minimal model-scoped obligations on single-model diffs and falling back to
//!      `ALL_TEST_OBLIGATIONS` whenever `ModelDomain::Common` is touched.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component as FsComp, Path, PathBuf};

use crate::generated_non_interference::{
    ComponentId, ComponentSpec, KernelFamilySpec, ModelDomain, PathMatchKind, TestObligation,
    ALL_TEST_OBLIGATIONS, COMPONENT_TABLE, KERNEL_FAMILY_CATALOG, REPO_PATH_RULES,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependencyViolation {
    pub from_file: String,
    pub from_component: ComponentId,
    pub from_domain: ModelDomain,
    pub raw_ref: String,
    pub resolved_target: String,
    pub to_component: ComponentId,
    pub to_domain: ModelDomain,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceAuditReport {
    pub scanned_files: usize,
    pub verified_edges: usize,
    pub unclassified_files: Vec<String>,
    pub unresolved_includes: Vec<(String, String)>,
    pub violations: Vec<DependencyViolation>,
}

impl WorkspaceAuditReport {
    pub fn is_clean(&self) -> bool {
        self.unclassified_files.is_empty()
            && self.unresolved_includes.is_empty()
            && self.violations.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImpactPlan {
    pub changed_components: Vec<ComponentId>,
    pub impacted_components: Vec<ComponentId>,
    pub touched_domains: Vec<ModelDomain>,
    pub non_interfering_models: Vec<ModelDomain>,
    pub selected_obligations: Vec<TestObligation>,
    pub fallback_all_models: bool,
}

pub fn component_spec(id: ComponentId) -> &'static ComponentSpec {
    COMPONENT_TABLE
        .iter()
        .find(|c| c.id == id)
        .expect("every ComponentId exists in Lean-emitted COMPONENT_TABLE")
}

pub fn normalize_rel_path(raw: &str) -> String {
    let unified = raw.replace('\\', "/");
    let mut parts: Vec<&str> = Vec::new();
    for seg in unified.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

/// Maps a normalized repository-relative path to its Lean-verified `ComponentId`.
pub fn classify_repo_path(rel_path: &str) -> Option<ComponentId> {
    let norm = normalize_rel_path(rel_path);
    for rule in REPO_PATH_RULES {
        match rule.kind {
            PathMatchKind::Exact if norm == rule.pattern => return Some(rule.component),
            PathMatchKind::Prefix if norm.starts_with(rule.pattern) => return Some(rule.component),
            _ => {}
        }
    }
    None
}

/// Computes `impactReachable` & `selectTests` identically to `ChangeImpactAndNonInterference.lean`.
pub fn select_tests_for_components(delta: &[ComponentId]) -> ImpactPlan {
    let mut delta_set = BTreeSet::new();
    for &c in delta {
        delta_set.insert(c);
    }
    let changed_components: Vec<ComponentId> = COMPONENT_TABLE
        .iter()
        .map(|s| s.id)
        .filter(|id| delta_set.contains(id))
        .collect();

    let mut touched_domains_set = BTreeSet::new();
    let mut has_common = false;
    for &c in &changed_components {
        let dom = component_spec(c).domain;
        touched_domains_set.insert(dom);
        if dom == ModelDomain::Common {
            has_common = true;
        }
    }
    let touched_domains: Vec<ModelDomain> = touched_domains_set.into_iter().collect();

    // `impactReachable`: every `dst` whose `uses_closure` intersects `delta`
    let mut impacted_components = Vec::new();
    for spec in COMPONENT_TABLE {
        if changed_components
            .iter()
            .any(|src| spec.uses_closure.contains(src))
        {
            impacted_components.push(spec.id);
        }
    }

    // Check `uses_closure` disjointness for each concrete model engine (`domain_non_interference`)
    let model_engines = [
        (ModelDomain::Inkling2, ComponentId::Inkling2Engine),
        (ModelDomain::Qwen38, ComponentId::Qwen38Engine),
        (ModelDomain::Qwen4, ComponentId::Qwen4Engine),
    ];
    let mut non_interfering_models = Vec::new();
    for (m_dom, eng_id) in model_engines {
        let closure = component_spec(eng_id).uses_closure;
        if changed_components.iter().all(|c| !closure.contains(c)) {
            non_interfering_models.push(m_dom);
        }
    }

    let selected_obligations: Vec<TestObligation> = if changed_components.is_empty() {
        Vec::new()
    } else if has_common {
        ALL_TEST_OBLIGATIONS.to_vec()
    } else {
        ALL_TEST_OBLIGATIONS
            .iter()
            .copied()
            .filter(|ob| {
                impacted_components
                    .iter()
                    .any(|&c| component_spec(c).obligations.contains(ob))
            })
            .collect()
    };

    ImpactPlan {
        changed_components,
        impacted_components,
        touched_domains,
        non_interfering_models,
        selected_obligations,
        fallback_all_models: has_common,
    }
}

/// Computes `ImpactPlan` from repository-relative file paths (`git diff --name-only`).
/// Pure documentation/markdown paths (`*.md`, `LICENSE`) outside `spec/kernels/crates` contribute
/// no code components; any unclassified non-doc path fails closed to `CommonSpec` (`ALL_TEST_OBLIGATIONS`).
pub fn select_tests_for_paths<S: AsRef<str>>(paths: &[S]) -> ImpactPlan {
    let mut comps = Vec::new();
    for raw in paths {
        let norm = normalize_rel_path(raw.as_ref());
        if norm.is_empty() {
            continue;
        }
        if let Some(cid) = classify_repo_path(&norm) {
            comps.push(cid);
        } else if norm.ends_with(".md")
            || norm == "LICENSE"
            || norm == ".gitignore"
            || norm.starts_with("docs/")
        {
            // Pure documentation / prose report change
        } else {
            // Fail-closed: `ci/*`, `.github/*`, `benches/*`, or unknown path -> `Common` full suite!
            comps.push(ComponentId::CommonSpec);
        }
    }
    select_tests_for_components(&comps)
}

fn is_audited_source_file(rel_path: &str) -> bool {
    let p = Path::new(rel_path);
    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if fname == "Cargo.toml" {
        return true;
    }
    matches!(
        p.extension().and_then(|s| s.to_str()),
        Some("rs" | "cu" | "cuh" | "cpp" | "lean")
    )
}

fn collect_repo_source_files(repo_root: &Path) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    if repo_root.join("Cargo.toml").is_file() {
        out.push("Cargo.toml".to_string());
    }
    for sub in ["spec", "kernels", "crates"] {
        let base = repo_root.join(sub);
        if base.is_dir() {
            walk_dir(repo_root, &base, &mut out)?;
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

fn walk_dir(repo_root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if matches!(
                name_str.as_ref(),
                ".lake" | "target" | "build" | ".git" | "data" | "profiles"
            ) {
                continue;
            }
            walk_dir(repo_root, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(repo_root)
                .map_err(|e| e.to_string())?
                .components()
                .filter_map(|c| match c {
                    FsComp::Normal(s) => Some(s.to_string_lossy().into_owned()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("/");
            if is_audited_source_file(&rel) {
                out.push(rel);
            }
        }
    }
    Ok(())
}

/// Strips `//` and `/* ... */` comments AND string/char literals for token-safe Rust/C scanning,
/// preserving newlines and non-comment/non-string characters.
fn strip_c_like_comments_and_strings(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'/' {
            i += 2;
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                if b[i] == b'\n' {
                    out.push(b'\n');
                }
                i += 1;
            }
            i = (i + 2).min(b.len());
            out.push(b' ');
            continue;
        }
        // Raw Rust string `r#"..."#` / `r"..."`
        if b[i] == b'r' && i + 1 < b.len() && (b[i + 1] == b'"' || b[i + 1] == b'#') {
            let mut hashes = 0usize;
            let mut j = i + 1;
            while j < b.len() && b[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < b.len() && b[j] == b'"' {
                i = j + 1;
                while i < b.len() {
                    if b[i] == b'"'
                        && i + hashes < b.len()
                        && b[i + 1..=i + hashes].iter().all(|&c| c == b'#')
                    {
                        i += hashes + 1;
                        break;
                    }
                    if b[i] == b'\n' {
                        out.push(b'\n');
                    }
                    i += 1;
                }
                out.extend_from_slice(b"\"\"");
                continue;
            }
        }
        if b[i] == b'"' {
            i += 1;
            while i < b.len() {
                if b[i] == b'\\' {
                    i = (i + 2).min(b.len());
                    continue;
                }
                if b[i] == b'"' {
                    i += 1;
                    break;
                }
                if b[i] == b'\n' {
                    out.push(b'\n');
                }
                i += 1;
            }
            out.extend_from_slice(b"\"\"");
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Strips `//` and `/* ... */` comments only (retaining `#include "..."` string literals for CUDA/C++).
fn strip_c_comments_keep_strings(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'/' {
            i += 2;
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                if b[i] == b'\n' {
                    out.push(b'\n');
                }
                i += 1;
            }
            i = (i + 2).min(b.len());
            out.push(b' ');
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Strips `--` line comments and nested `/- ... -/` block comments from Lean 4 sources.
fn strip_lean_comments(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < b.len() {
        if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'-' {
            depth += 1;
            i += 2;
            continue;
        }
        if depth > 0 {
            if i + 1 < b.len() && b[i] == b'-' && b[i + 1] == b'/' {
                depth -= 1;
                i += 2;
                out.push(b' ');
                continue;
            }
            if b[i] == b'\n' {
                out.push(b'\n');
            }
            i += 1;
            continue;
        }
        if i + 1 < b.len() && b[i] == b'-' && b[i + 1] == b'-' {
            i += 2;
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn extract_include_macro_paths(comment_stripped: &str) -> Vec<String> {
    let mut out = Vec::new();
    for macro_kw in ["include_str!", "include_bytes!"] {
        let mut rest = comment_stripped;
        while let Some(pos) = rest.find(macro_kw) {
            let after = &rest[pos + macro_kw.len()..];
            let trimmed = after.trim_start();
            if let Some(inner) = trimmed.strip_prefix('(') {
                let inner_t = inner.trim_start();
                if let Some(after_q) = inner_t.strip_prefix('"') {
                    if let Some(end_q) = after_q.find('"') {
                        out.push(after_q[..end_q].to_string());
                    }
                }
            }
            rest = after;
        }
    }
    out
}

fn extract_prefixed_rust_idents(cleaned: &str, prefix: &str) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let pb = prefix.as_bytes();
    let b = cleaned.as_bytes();
    let mut i = 0usize;
    while i + pb.len() <= b.len() {
        if &b[i..i + pb.len()] == pb && (i == 0 || !is_ident_byte(b[i - 1])) {
            let start = i + pb.len();
            // Handle grouped imports `use crate::{foo, bar::baz};` AND single `crate::foo`
            let mut j = start;
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < b.len() && b[j] == b'{' {
                let mut k = j + 1;
                let mut depth = 1usize;
                while k < b.len() && depth > 0 {
                    if b[k] == b'{' {
                        depth += 1;
                    } else if b[k] == b'}' {
                        depth -= 1;
                    }
                    k += 1;
                }
                let group = &cleaned[j + 1..k.saturating_sub(1)];
                for item in group.split(',') {
                    let seg = item.trim().split("::").next().unwrap_or("").trim();
                    let ident: String = seg
                        .bytes()
                        .take_while(|&c| is_ident_byte(c))
                        .map(|c| c as char)
                        .collect();
                    if !ident.is_empty() && ident != "self" && ident != "super" {
                        found.insert(ident);
                    }
                }
                i = k;
                continue;
            }
            let mut end = j;
            while end < b.len() && is_ident_byte(b[end]) {
                end += 1;
            }
            if end > j {
                let ident = &cleaned[j..end];
                if ident != "self" && ident != "super" {
                    found.insert(ident.to_string());
                }
            }
            i = end;
            continue;
        }
        i += 1;
    }
    found
}

fn resolve_core_module_rel_path(repo_root: &Path, ident: &str) -> Option<String> {
    let p1 = format!("crates/leansonic-core/src/{ident}.rs");
    if repo_root.join(&p1).is_file() {
        return Some(p1);
    }
    let p2 = format!("crates/leansonic-core/src/{ident}/mod.rs");
    if repo_root.join(&p2).is_file() {
        return Some(p2);
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SingleFileAuditResult {
    pub component: Option<ComponentId>,
    pub verified_edges: usize,
    pub unresolved_includes: Vec<(String, String)>,
    pub violations: Vec<DependencyViolation>,
}

/// Audits a single `(rel_path, content)` file against `REPO_PATH_RULES` and `COMPONENT_TABLE`.
/// Exposed publicly so unit/integration tests can also inject counterfactual cross-model violations!
pub fn audit_single_file_content(
    repo_root: &Path,
    rel_path: &str,
    content: &str,
) -> SingleFileAuditResult {
    let norm = normalize_rel_path(rel_path);
    let Some(src_comp) = classify_repo_path(&norm) else {
        return SingleFileAuditResult {
            component: None,
            verified_edges: 0,
            unresolved_includes: Vec::new(),
            violations: Vec::new(),
        };
    };
    let src_spec = component_spec(src_comp);
    let parent_dir = Path::new(&norm)
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mut edges: Vec<(String, String)> = Vec::new(); // (raw_ref, resolved_rel_path)
    let mut unresolved: Vec<(String, String)> = Vec::new();

    if norm.ends_with("/Cargo.toml") || norm == "Cargo.toml" {
        for (dep_crate, rep_target) in [
            (
                "leansonic-core",
                "crates/leansonic-core/src/generated_spec.rs",
            ),
            ("leansonic-tuner", "crates/leansonic-tuner/src/lib.rs"),
        ] {
            if content.contains(dep_crate) && !norm.contains(dep_crate) {
                edges.push((dep_crate.to_string(), rep_target.to_string()));
            }
        }
    } else if norm.ends_with(".rs") {
        let no_comments = strip_c_comments_keep_strings(content);
        for inc_rel in extract_include_macro_paths(&no_comments) {
            let joined = if parent_dir.is_empty() {
                normalize_rel_path(&inc_rel)
            } else {
                normalize_rel_path(&format!("{parent_dir}/{inc_rel}"))
            };
            if classify_repo_path(&joined).is_some() {
                edges.push((format!("include!({inc_rel})"), joined));
            }
        }

        let cleaned = strip_c_like_comments_and_strings(content);
        let in_core = norm.starts_with("crates/leansonic-core/");
        if in_core {
            for ident in extract_prefixed_rust_idents(&cleaned, "crate::") {
                if let Some(target) = resolve_core_module_rel_path(repo_root, &ident) {
                    edges.push((format!("crate::{ident}"), target));
                }
            }
        }
        for ident in extract_prefixed_rust_idents(&cleaned, "leansonic_core::") {
            if let Some(target) = resolve_core_module_rel_path(repo_root, &ident) {
                edges.push((format!("leansonic_core::{ident}"), target));
            }
        }
        if !extract_prefixed_rust_idents(&cleaned, "leansonic_tuner::").is_empty() {
            edges.push((
                "leansonic_tuner".to_string(),
                "crates/leansonic-tuner/src/lib.rs".to_string(),
            ));
        }
    } else if norm.ends_with(".cu") || norm.ends_with(".cuh") || norm.ends_with(".cpp") {
        let no_comments = strip_c_comments_keep_strings(content);
        for line in no_comments.lines() {
            let t = line.trim_start();
            if let Some(rest) = t.strip_prefix("#include") {
                let r = rest.trim_start();
                if let Some(after_q) = r.strip_prefix('"') {
                    if let Some(end_q) = after_q.find('"') {
                        let inc = &after_q[..end_q];
                        let cand1 = normalize_rel_path(&format!("{parent_dir}/{inc}"));
                        let cand2 = normalize_rel_path(&format!("kernels/{inc}"));
                        let cand3 = normalize_rel_path(&format!("kernels/include/{inc}"));
                        let resolved = [cand1, cand2, cand3].into_iter().find(|c| {
                            repo_root.join(c).is_file() || classify_repo_path(c).is_some()
                        });
                        if let Some(target) = resolved {
                            edges.push((format!("#include \"{inc}\""), target));
                        } else {
                            unresolved.push((norm.clone(), inc.to_string()));
                        }
                    }
                }
            }
        }
    } else if norm.ends_with(".lean") {
        let no_comments = strip_lean_comments(content);
        for line in no_comments.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("import ") {
                for mod_tok in rest.split_whitespace() {
                    if mod_tok == "LeanSonic" || mod_tok.starts_with("LeanSonic.") {
                        let target = format!("spec/{}.lean", mod_tok.replace('.', "/"));
                        edges.push((format!("import {mod_tok}"), target));
                    }
                }
            }
        }
    }

    let mut violations = Vec::new();
    let mut verified_cnt = 0usize;
    for (raw_ref, target_path) in edges {
        let Some(dst_comp) = classify_repo_path(&target_path) else {
            unresolved.push((norm.clone(), target_path));
            continue;
        };
        verified_cnt += 1;
        let dst_spec = component_spec(dst_comp);
        let allowed = src_spec.allowed_uses.contains(&dst_comp);
        let cross_model = src_spec.domain != ModelDomain::Common
            && dst_spec.domain != ModelDomain::Common
            && src_spec.domain != dst_spec.domain;
        if !allowed || cross_model {
            violations.push(DependencyViolation {
                from_file: norm.clone(),
                from_component: src_comp,
                from_domain: src_spec.domain,
                raw_ref,
                resolved_target: target_path,
                to_component: dst_comp,
                to_domain: dst_spec.domain,
            });
        }
    }

    SingleFileAuditResult {
        component: Some(src_comp),
        verified_edges: verified_cnt,
        unresolved_includes: unresolved,
        violations,
    }
}

/// Scans the entire workspace (`Cargo.toml`, `spec/`, `kernels/`, `crates/`) and verifies:
///   - `0` unclassified source files
///   - `0` unresolved local `#include "..."` directives
///   - `0` undeclared or cross-model dependency edges
pub fn audit_workspace_non_interference(repo_root: &Path) -> Result<WorkspaceAuditReport, String> {
    let files = collect_repo_source_files(repo_root)?;
    let mut unclassified_files = Vec::new();
    let mut unresolved_includes = Vec::new();
    let mut violations = Vec::new();
    let mut verified_edges = 0usize;

    for rel in &files {
        let full: PathBuf = repo_root.join(rel);
        let content =
            fs::read_to_string(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
        let mut res = audit_single_file_content(repo_root, rel, &content);
        if res.component.is_none() {
            unclassified_files.push(rel.clone());
        }
        verified_edges += res.verified_edges;
        unresolved_includes.append(&mut res.unresolved_includes);
        violations.append(&mut res.violations);
    }

    Ok(WorkspaceAuditReport {
        scanned_files: files.len(),
        verified_edges,
        unclassified_files,
        unresolved_includes,
        violations,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaKernelDef {
    pub name: String,
    pub cuda_file: String,
    pub cuda_line: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelTraceEntry {
    pub kernel_name: String,
    pub cuda_file: String,
    pub cuda_line: usize,
    pub matched_prefix: &'static str,
    pub component: ComponentId,
    pub domain: ModelDomain,
    pub non_interfering_models: Vec<ModelDomain>,
    pub stage: &'static str,
    pub cuda_unit: &'static str,
    pub rust_callers_ssot: &'static str,
    pub rust_loader_sites: Vec<String>,
    pub rust_call_sites: Vec<String>,
    pub lean_theorems: &'static [&'static str],
    pub selected_obligations: Vec<TestObligation>,
    pub min_test_cmd: &'static str,
    pub min_bench_cmd: &'static str,
}

/// Resolves a CUDA `__global__` kernel name against Lean 4 SSOT `KERNEL_FAMILY_CATALOG` (`first-match-wins`).
pub fn match_kernel_family(kernel_name: &str) -> Option<&'static KernelFamilySpec> {
    KERNEL_FAMILY_CATALOG
        .iter()
        .find(|spec| kernel_name.starts_with(spec.prefix_pattern))
}

fn blank_launch_bounds_keep_lines(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let needle = b"__launch_bounds__";
    let mut i = 0usize;
    while i < b.len() {
        if i + needle.len() <= b.len()
            && &b[i..i + needle.len()] == needle
            && (i == 0 || !is_ident_byte(b[i - 1]))
            && (i + needle.len() == b.len() || !is_ident_byte(b[i + needle.len()]))
        {
            i += needle.len();
            while i < b.len() && b[i].is_ascii_whitespace() {
                if b[i] == b'\n' {
                    out.push(b'\n');
                } else {
                    out.push(b' ');
                }
                i += 1;
            }
            if i < b.len() && b[i] == b'(' {
                let mut depth = 1usize;
                out.push(b' ');
                i += 1;
                while i < b.len() && depth > 0 {
                    if b[i] == b'(' {
                        depth += 1;
                        out.push(b' ');
                    } else if b[i] == b')' {
                        depth -= 1;
                        out.push(b' ');
                    } else if b[i] == b'\n' {
                        out.push(b'\n');
                    } else {
                        out.push(b' ');
                    }
                    i += 1;
                }
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Discovers every `__global__ ... void <name>(` definition across `kernels/**/*.{cu,cuh}`.
pub fn discover_cuda_global_kernels(repo_root: &Path) -> Result<Vec<CudaKernelDef>, String> {
    let files = collect_repo_source_files(repo_root)?;
    let mut defs = Vec::new();
    let global_tok = b"__global__";
    let void_tok = b"void";

    for rel in files {
        if !rel.starts_with("kernels/") || !(rel.ends_with(".cu") || rel.ends_with(".cuh")) {
            continue;
        }
        let full = repo_root.join(&rel);
        let raw = fs::read_to_string(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
        let cleaned = blank_launch_bounds_keep_lines(&strip_c_comments_keep_strings(&raw));
        let b = cleaned.as_bytes();
        let mut i = 0usize;
        while i + global_tok.len() <= b.len() {
            if &b[i..i + global_tok.len()] == global_tok
                && (i == 0 || !is_ident_byte(b[i - 1]))
                && (i + global_tok.len() == b.len() || !is_ident_byte(b[i + global_tok.len()]))
            {
                let window_end = (i + 160).min(b.len());
                let mut j = i + global_tok.len();
                let mut found_void = None;
                while j + void_tok.len() <= window_end {
                    if &b[j..j + void_tok.len()] == void_tok
                        && !is_ident_byte(b[j - 1])
                        && (j + void_tok.len() == b.len() || !is_ident_byte(b[j + void_tok.len()]))
                    {
                        found_void = Some(j + void_tok.len());
                        break;
                    }
                    if b[j] == b';' || b[j] == b'{' {
                        break;
                    }
                    j += 1;
                }
                if let Some(mut k) = found_void {
                    while k < b.len() && b[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    let ident_start = k;
                    while k < b.len() && is_ident_byte(b[k]) {
                        k += 1;
                    }
                    if k > ident_start {
                        let name = String::from_utf8_lossy(&b[ident_start..k]).into_owned();
                        while k < b.len() && b[k].is_ascii_whitespace() {
                            k += 1;
                        }
                        if k < b.len() && b[k] == b'<' {
                            let mut depth = 1usize;
                            k += 1;
                            while k < b.len() && depth > 0 {
                                if b[k] == b'<' {
                                    depth += 1;
                                } else if b[k] == b'>' {
                                    depth -= 1;
                                }
                                k += 1;
                            }
                            while k < b.len() && b[k].is_ascii_whitespace() {
                                k += 1;
                            }
                        }
                        if k < b.len() && b[k] == b'(' {
                            let cuda_line =
                                b[..ident_start].iter().filter(|&&c| c == b'\n').count() + 1;
                            defs.push(CudaKernelDef {
                                name,
                                cuda_file: rel.clone(),
                                cuda_line,
                            });
                            i = k;
                            continue;
                        }
                    }
                }
            }
            i += 1;
        }
    }
    Ok(defs)
}

fn extract_field_before_colon(line: &str) -> Option<String> {
    let trimmed = line.trim();
    let colon_pos = trimmed.find(':')?;
    if trimmed[colon_pos..].starts_with("::") {
        return None;
    }
    let lhs = trimmed[..colon_pos].trim();
    if !lhs.is_empty() && lhs.bytes().all(is_ident_byte) {
        Some(lhs.to_string())
    } else {
        None
    }
}

fn line_has_dot_field(line: &str, field: &str) -> bool {
    let pat = format!(".{field}");
    let b = line.as_bytes();
    let pb = pat.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = line[start..].find(&pat) {
        let idx = start + rel;
        let after = idx + pb.len();
        if after == b.len() || !is_ident_byte(b[after]) {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn classify_rust_site_mode(rel_path: &str, lines: &[String], idx: usize) -> &'static str {
    let lower_path = rel_path.to_ascii_lowercase();
    if lower_path.contains("/tests/") || lower_path.ends_with("tests.rs") {
        return "Test";
    }
    let lo = idx.saturating_sub(25);
    let hi = (idx + 10).min(lines.len());
    let window = lines[lo..hi].join("\n");
    if window.contains(".dev_ptr()") || window.contains("TierBuf") {
        "Resident+Spilled (TierBuf)"
    } else if lower_path.contains("spilled")
        || window.to_ascii_lowercase().contains("spill")
        || window.contains("host_stage")
    {
        "Spilled"
    } else {
        "Resident"
    }
}

/// Reverse-traces a kernel name or substring (`nsys` hotspot -> CUDA file:line + Rust Resident/Spilled
/// callers + Lean 4 SSOT theorems + non-interference obligations + minimal test/bench commands).
pub fn trace_kernel(repo_root: &Path, query: &str) -> Result<Vec<KernelTraceEntry>, String> {
    let q = query.trim();
    if q.is_empty() {
        return Err("empty --trace-kernel query".to_string());
    }
    let all_defs = discover_cuda_global_kernels(repo_root)?;
    let exact: Vec<CudaKernelDef> = all_defs.iter().filter(|d| d.name == q).cloned().collect();
    let matched_defs: Vec<CudaKernelDef> = if !exact.is_empty() {
        exact
    } else {
        all_defs
            .into_iter()
            .filter(|d| d.name.contains(q))
            .collect()
    };
    if matched_defs.is_empty() {
        return Err(format!(
            "no `__global__` CUDA kernel matching `{q}` found under `kernels/`"
        ));
    }

    // Preload Rust source files once so multi-match queries remain sub-50ms.
    let files = collect_repo_source_files(repo_root)?;
    let mut rust_files: Vec<(String, Vec<String>)> = Vec::new();
    for rel in files {
        if rel.starts_with("crates/") && rel.ends_with(".rs") && !rel.contains("generated_") {
            let full = repo_root.join(&rel);
            let txt =
                fs::read_to_string(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
            let lines = txt.lines().map(ToOwned::to_owned).collect();
            rust_files.push((rel, lines));
        }
    }

    let mut out = Vec::with_capacity(matched_defs.len());
    for def in matched_defs {
        let fam = match_kernel_family(&def.name).ok_or_else(|| {
            format!(
                "kernel `{}` ({}:{}) has no entry in Lean SSOT KERNEL_FAMILY_CATALOG",
                def.name, def.cuda_file, def.cuda_line
            )
        })?;
        let comp = component_spec(fam.component);
        let plan = select_tests_for_components(&[fam.component]);

        let quoted = format!("\"{}\"", def.name);
        let mut loader_sites = Vec::new();
        let mut mapped_fields = BTreeSet::new();
        for (rel, lines) in &rust_files {
            for (idx, line) in lines.iter().enumerate() {
                if line.contains(&quoted) {
                    loader_sites.push(format!("{rel}:{}", idx + 1));
                    if let Some(fld) = extract_field_before_colon(line) {
                        mapped_fields.insert(fld);
                    } else if idx > 0 {
                        if let Some(fld) = extract_field_before_colon(&lines[idx - 1]) {
                            mapped_fields.insert(fld);
                        }
                    }
                }
            }
        }

        let mut call_sites = Vec::new();
        if !mapped_fields.is_empty() {
            for (rel, lines) in &rust_files {
                for (idx, line) in lines.iter().enumerate() {
                    if mapped_fields
                        .iter()
                        .any(|fld| line_has_dot_field(line, fld))
                    {
                        let mode = classify_rust_site_mode(rel, lines, idx);
                        call_sites.push(format!("{rel}:{} [{mode}]", idx + 1));
                    }
                }
            }
        }

        out.push(KernelTraceEntry {
            kernel_name: def.name,
            cuda_file: def.cuda_file,
            cuda_line: def.cuda_line,
            matched_prefix: fam.prefix_pattern,
            component: fam.component,
            domain: comp.domain,
            non_interfering_models: plan.non_interfering_models,
            stage: fam.stage,
            cuda_unit: fam.cuda_unit,
            rust_callers_ssot: fam.rust_callers,
            rust_loader_sites: loader_sites,
            rust_call_sites: call_sites,
            lean_theorems: fam.lean_theorems,
            selected_obligations: plan.selected_obligations,
            min_test_cmd: fam.min_test_cmd,
            min_bench_cmd: fam.min_bench_cmd,
        });
    }
    Ok(out)
}
