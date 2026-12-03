//! Mechanical documentation coverage gate for Issue #410 (v2.0.0).
//!
//! Guarantees zero undocumented `LEANSONIC_*` environment variables and zero drift
//! between Lean 4's `ConfigSchema.lean` (`CONFIG_SCHEMA`), `docs/CONFIG_REFERENCE.md`,
//! `docs/MIGRATION_v2.md`, and `README.md` / `README.ja.md`.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use leansonic_core::generated_config_schema::CONFIG_SCHEMA;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_rs_files(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

fn extract_leansonic_env_literals(src: &str, out: &mut BTreeSet<String>) {
    let bytes = src.as_bytes();
    let needle = b"\"LEANSONIC_";
    let mut i = 0usize;
    while i + needle.len() < bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let start = i + 1;
            let mut j = start + "LEANSONIC_".len();
            while j < bytes.len()
                && (bytes[j].is_ascii_uppercase() || bytes[j].is_ascii_digit() || bytes[j] == b'_')
            {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' && j > start + "LEANSONIC_".len() {
                if let Ok(name) = std::str::from_utf8(&bytes[start..j]) {
                    out.insert(name.to_string());
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
}

#[test]
fn all_config_schema_params_and_leansonic_env_vars_are_documented() {
    let root = repo_root();
    let config_ref = fs::read_to_string(root.join("docs/CONFIG_REFERENCE.md"))
        .expect("docs/CONFIG_REFERENCE.md");
    let migration_en =
        fs::read_to_string(root.join("docs/MIGRATION_v2.md")).expect("docs/MIGRATION_v2.md");
    let migration_ja =
        fs::read_to_string(root.join("docs/MIGRATION_v2.ja.md")).expect("docs/MIGRATION_v2.ja.md");
    let readme_en = fs::read_to_string(root.join("README.md")).expect("README.md");
    let readme_ja = fs::read_to_string(root.join("README.ja.md")).expect("README.ja.md");

    // 1. Every Lean-verified CONFIG_SCHEMA parameter must appear in CONFIG_REFERENCE.md & MIGRATION_v2.md
    for meta in CONFIG_SCHEMA {
        let key = format!("`{}.{}`", meta.group, meta.name);
        assert!(
            config_ref.contains(&key),
            "parameter {key} missing from docs/CONFIG_REFERENCE.md"
        );
        assert!(
            migration_en.contains(&key),
            "parameter {key} missing from docs/MIGRATION_v2.md"
        );
        assert!(
            migration_ja.contains(&key),
            "parameter {key} missing from docs/MIGRATION_v2.ja.md"
        );
    }

    // 2. Every `LEANSONIC_*` env var literal in `crates/` must be documented (zero hidden flags!)
    let mut rs_files = Vec::new();
    collect_rs_files(&root.join("crates"), &mut rs_files);
    let mut envs = BTreeSet::new();
    for p in rs_files {
        if p.file_name().and_then(|s| s.to_str()) == Some("config_docs_coverage.rs") {
            continue;
        }
        if let Ok(txt) = fs::read_to_string(&p) {
            extract_leansonic_env_literals(&txt, &mut envs);
        }
    }
    assert!(
        !envs.is_empty(),
        "expected to discover LEANSONIC_* env vars"
    );

    let mut missing = Vec::new();
    for env_var in &envs {
        let needle = format!("`{env_var}`");
        if !config_ref.contains(&needle) && !migration_en.contains(&needle) {
            missing.push(env_var.clone());
        }
    }
    assert!(
        missing.is_empty(),
        "undocumented LEANSONIC_* env vars found in crates/: {missing:?}"
    );

    // 3. README.md and README.ja.md must document v2.0.0 config.json & link to both docs
    for (name, text) in [("README.md", &readme_en), ("README.ja.md", &readme_ja)] {
        for req in [
            "init-config",
            "dump-config",
            "CONFIG_REFERENCE.md",
            "MIGRATION_v2",
        ] {
            assert!(
                text.contains(req),
                "{name} missing required v2.0.0 reference `{req}`"
            );
        }
    }
}
