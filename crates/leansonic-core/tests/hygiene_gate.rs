//! Public-repository hygiene, Lean SSOT sync, README budget & link integrity CI gate (`#511`, `#515`).
//!
//! Because `ci/` and `.github/` belong to the Immutable Trust Core (`Gate 0`), this integration
//! test suite wires all repository hygiene and SSOT synchronization checks directly into
//! `cargo test --workspace` (which executes on every PR in `.github/workflows/ci_gates.yml` right
//! after `lake exe leansonic-gen ..`):
//! 1. `tools/check_hygiene.py` (`--self-test` including `> 500 KiB` bloat guard + `--all` scan).
//! 2. `tools/render_release_notes.py --self-test` (relative image/doc URL rewriter for Releases).
//! 3. `SKILL.md <= 3.5 KiB` (`3,584 B`) context-rot ceiling (`#511`).
//! 4. `README.md <= 30 KiB` (`30,720 B`) and `README.ja.md <= 30 KiB` ceilings + zero broken
//!    relative file/image links across `README.md`, `README.ja.md`, `docs/releases/INDEX.md`,
//!    and `docs/releases/INDEX.ja.md` (`#515`).
//! 5. Zero Lean 4 `@generated` drift across all 12 generated SSOT artifacts when running in CI
//!    after `lake exe leansonic-gen ..`, plus explicit `06_dense_hc_quant.cuh` & `dense_quant.rs`
//!    coverage in `docs/ARCHITECTURE_AND_KERNEL_MAP.md` (`#515`, `#1408`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const SKILL_MD_MAX_BYTES: usize = 3584; // 3.5 KiB hard ceiling (#511 Gate 3)
const README_MAX_BYTES: usize = 30 * 1024; // 30 KiB hard ceiling (#515 Gate 3)

const LEAN_GENERATED_FILES: &[&str] = &[
    "crates/leansonic-core/src/generated_spec.rs",
    "crates/leansonic-core/src/generated_config_schema.rs",
    "crates/leansonic-core/src/generated_feature_contracts.rs",
    "crates/leansonic-core/src/generated_sku_portability.rs",
    "crates/leansonic-core/src/generated_non_interference.rs",
    "crates/leansonic-core/src/generated_opt_strategy.rs",
    "crates/leansonic-core/src/generated_low_ir.rs",
    "crates/leansonic-tuner/perf_laws.ssot.json",
    "kernels/include/leansonic_verified.cuh",
    "docs/CONFIG_REFERENCE.md",
    "docs/ARCHITECTURE_AND_KERNEL_MAP.md",
    "spec/LeanSonic/Generated/EmitKernel.lean",
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn hygiene_checker_and_release_renderer_pass_self_tests_and_full_scan() {
    let root = repo_root();
    let hygiene = root.join("tools/check_hygiene.py");
    assert!(hygiene.is_file(), "missing {}", hygiene.display());

    let self_test = Command::new("python3")
        .arg(&hygiene)
        .arg("--self-test")
        .current_dir(&root)
        .output()
        .expect("spawn python3 tools/check_hygiene.py --self-test");
    assert!(
        self_test.status.success(),
        "check_hygiene.py --self-test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&self_test.stdout),
        String::from_utf8_lossy(&self_test.stderr),
    );

    let full_scan = Command::new("python3")
        .arg(&hygiene)
        .arg("--all")
        .current_dir(&root)
        .output()
        .expect("spawn python3 tools/check_hygiene.py --all");
    assert!(
        full_scan.status.success(),
        "check_hygiene.py --all failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&full_scan.stdout),
        String::from_utf8_lossy(&full_scan.stderr),
    );

    let renderer = root.join("tools/render_release_notes.py");
    assert!(renderer.is_file(), "missing {}", renderer.display());
    let ren_test = Command::new("python3")
        .arg(&renderer)
        .arg("--self-test")
        .current_dir(&root)
        .output()
        .expect("spawn python3 tools/render_release_notes.py --self-test");
    assert!(
        ren_test.status.success(),
        "render_release_notes.py --self-test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&ren_test.stdout),
        String::from_utf8_lossy(&ren_test.stderr),
    );
}

#[test]
fn agent_skill_md_stays_within_context_budget() {
    let root = repo_root();
    let skill_path = root.join(".agents/skills/leansonic_contribute/SKILL.md");
    let raw = fs::read(&skill_path).expect("read .agents/skills/leansonic_contribute/SKILL.md");
    assert!(
        raw.len() <= SKILL_MD_MAX_BYTES,
        "SKILL.md ({} B) exceeds 3.5 KiB ({} B) context budget (#511): convert rules to CI/Lean/tests instead of adding prose",
        raw.len(),
        SKILL_MD_MAX_BYTES,
    );
    let gates_sh = root.join("tools/check_all_gates.sh");
    assert!(gates_sh.is_file(), "missing {}", gates_sh.display());
}

fn verify_markdown_relative_links(root: &Path, md_rel_path: &str) {
    let md_path = root.join(md_rel_path);
    let content =
        fs::read_to_string(&md_path).unwrap_or_else(|e| panic!("read {md_rel_path}: {e}"));
    let base_dir = md_path.parent().expect("markdown parent dir");
    let mut in_fence = false;

    for (lineno, line) in content.lines().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        // Scan `](...)` outside inline backticks.
        let bytes = line.as_bytes();
        let mut i = 0usize;
        let mut in_code = false;
        while i < bytes.len() {
            if bytes[i] == b'`' {
                in_code = !in_code;
                i += 1;
                continue;
            }
            if !in_code && i + 1 < bytes.len() && bytes[i] == b']' && bytes[i + 1] == b'(' {
                let start = i + 2;
                if let Some(rel_end) = line[start..].find(')') {
                    let raw_target = line[start..start + rel_end].trim();
                    let target = raw_target.split('#').next().unwrap_or("").trim();
                    if !target.is_empty()
                        && !target.starts_with("http://")
                        && !target.starts_with("https://")
                        && !target.starts_with("mailto:")
                    {
                        let resolved = base_dir.join(target);
                        assert!(
                            resolved.exists(),
                            "{}:{}: broken relative link `{}` (resolved to `{}`)",
                            md_rel_path,
                            lineno + 1,
                            raw_target,
                            resolved.display()
                        );
                    }
                    i = start + rel_end + 1;
                    continue;
                }
            }
            i += 1;
        }
    }
}

#[test]
fn readmes_fit_30kib_budget_and_all_relative_links_resolve() {
    let root = repo_root();
    for rel in ["README.md", "README.ja.md"] {
        let raw = fs::read(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        assert!(
            raw.len() <= README_MAX_BYTES,
            "{rel} ({} B) exceeds 30 KiB ({} B) ceiling (#515): archive older release rows in docs/releases/INDEX*.md",
            raw.len(),
            README_MAX_BYTES,
        );
    }
    for doc in [
        "README.md",
        "README.ja.md",
        "docs/releases/INDEX.md",
        "docs/releases/INDEX.ja.md",
    ] {
        verify_markdown_relative_links(&root, doc);
    }
}

#[test]
fn lean_ssot_generated_files_synced_in_ci_and_cover_dense_quant() {
    let root = repo_root();
    let arch_doc = fs::read_to_string(root.join("docs/ARCHITECTURE_AND_KERNEL_MAP.md"))
        .expect("read docs/ARCHITECTURE_AND_KERNEL_MAP.md");
    assert!(
        arch_doc.contains("06_dense_hc_quant.cuh") && arch_doc.contains("dense_quant.rs"),
        "docs/ARCHITECTURE_AND_KERNEL_MAP.md must include 06_dense_hc_quant.cuh & dense_quant.rs (#515)"
    );

    if std::env::var_os("CI").is_some() && root.join(".git").exists() {
        let diff = Command::new("git")
            .arg("diff")
            .arg("--exit-code")
            .arg("--")
            .args(LEAN_GENERATED_FILES)
            .current_dir(&root)
            .output()
            .expect("git diff --exit-code on Lean generated files");
        assert!(
            diff.status.success(),
            "Lean SSOT generated files drifted after `lake exe leansonic-gen ..` (#515):\n{}",
            String::from_utf8_lossy(&diff.stdout),
        );
    }
}

fn extract_emit_lean_paths(emit_src: &str) -> Vec<String> {
    let main_idx = emit_src
        .rfind("def main (args : List String)")
        .expect("def main in spec/LeanSonic/Emit.lean");
    let main_body = &emit_src[main_idx..];
    let needle = "repoRoot ++ \"/";
    let mut out = Vec::new();
    let mut rest = main_body;
    while let Some(pos) = rest.find(needle) {
        let after = &rest[pos + needle.len()..];
        let end = after.find('"').expect("closing quote in Emit.lean path");
        out.push(after[..end].to_string());
        rest = &after[end + 1..];
    }
    out.sort();
    out.dedup();
    out
}

fn extract_gate1_diff_block(script: &str) -> String {
    let start = script
        .find("git diff --exit-code")
        .expect("git diff --exit-code block in Gate 1 script/workflow");
    let mut block = String::new();
    for line in script[start..].lines() {
        block.push_str(line);
        block.push('\n');
        if !line.trim_end().ends_with('\\') {
            break;
        }
    }
    block
}

#[test]
fn emit_lean_generated_files_synced_across_ci_local_and_hygiene_1408() {
    let root = repo_root();
    let emit_src = fs::read_to_string(root.join("spec/LeanSonic/Emit.lean"))
        .expect("read spec/LeanSonic/Emit.lean");
    let emitted = extract_emit_lean_paths(&emit_src);
    assert!(
        emitted.len() >= 12,
        "expected >= 12 emitted files in Emit.lean, got {:?}",
        emitted
    );

    let ci_gates = fs::read_to_string(root.join(".github/workflows/ci_gates.yml"))
        .expect("read .github/workflows/ci_gates.yml");
    let ci_block = extract_gate1_diff_block(&ci_gates);
    let local_gates = fs::read_to_string(root.join("tools/check_all_gates.sh"))
        .expect("read tools/check_all_gates.sh");
    let local_block = extract_gate1_diff_block(&local_gates);

    let missing_ci: Vec<&str> = emitted
        .iter()
        .map(String::as_str)
        .filter(|p| !ci_block.contains(p))
        .collect();
    assert!(
        missing_ci.is_empty(),
        "#1408 drift: .github/workflows/ci_gates.yml Gate 1 `git diff --exit-code` is missing Emit.lean output(s): {:?}",
        missing_ci
    );

    let missing_local: Vec<&str> = emitted
        .iter()
        .map(String::as_str)
        .filter(|p| !local_block.contains(p))
        .collect();
    assert!(
        missing_local.is_empty(),
        "#1408 drift: tools/check_all_gates.sh Gate 1 `git diff --exit-code` is missing Emit.lean output(s): {:?}",
        missing_local
    );

    let missing_hygiene: Vec<&str> = emitted
        .iter()
        .map(String::as_str)
        .filter(|p| !LEAN_GENERATED_FILES.contains(p))
        .collect();
    assert!(
        missing_hygiene.is_empty(),
        "#1408 drift: hygiene_gate.rs LEAN_GENERATED_FILES is missing Emit.lean output(s): {:?}",
        missing_hygiene
    );
}
