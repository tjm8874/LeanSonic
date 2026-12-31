use std::sync::Mutex;

/// Process-wide lock serializing CLI tests that read or mutate `LEANSONIC_*` environment
/// variables (`Issue #1052`), preventing parallel `--test-threads > 1` interference between
/// `LEANSONIC_TOP_K`, `LEANSONIC_CERT_HEAD_TOPK`, and `LEANSONIC_PROMPT_PARK_DISK_GIB`.
static CLI_ENV_LOCK: Mutex<()> = Mutex::new(());

struct CliEnvGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    saved: Vec<(&'static str, Option<String>)>,
}

impl CliEnvGuard {
    fn acquire(keys: &[&'static str]) -> Self {
        let lock = CLI_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut saved = Vec::with_capacity(keys.len());
        for &k in keys {
            saved.push((k, std::env::var(k).ok()));
            std::env::remove_var(k);
        }
        Self { _lock: lock, saved }
    }
}

impl Drop for CliEnvGuard {
    fn drop(&mut self) {
        for (k, prev) in self.saved.drain(..) {
            match prev {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
    }
}

#[test]
fn cli_engram_ssd_source_validation_rejects_empty_and_preserves_valid_850() {
    use leansonic_core::engram_ssd::validate_engram_ssd_source_value;
    use std::path::PathBuf;

    // Both `--engram-ssd-source=` and `--engram-ssd-source ""` pass `""` -> MUST fail closed!
    assert!(validate_engram_ssd_source_value("").is_err());
    assert_eq!(
        validate_engram_ssd_source_value("sample").unwrap(),
        PathBuf::from("sample")
    );
    assert_eq!(
        validate_engram_ssd_source_value(" ").unwrap(),
        PathBuf::from(" ")
    );
}

#[test]
fn serve_prompt_park_mode_and_disk_dir_fail_closed_846() {
    let _env_guard = CliEnvGuard::acquire(&[
        "LEANSONIC_PROMPT_PARK_DISK_GIB",
        "LEANSONIC_TOP_K",
        "LEANSONIC_CERT_HEAD_TOPK",
    ]);
    let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };
    // Invalid --prompt-park-mode fails closed immediately
    let err = super::cmd_serve(&s(&["--prompt-park-mode", "bogus"])).unwrap_err();
    assert!(err.contains("invalid --prompt-park-mode"));
    // Empty --prompt-park-disk-dir fails closed immediately
    let err = super::cmd_serve(&s(&["--prompt-park-disk-dir", ""])).unwrap_err();
    assert!(err.contains("non-empty"));
    // Invalid --prompt-park-disk-gib fails closed immediately
    let err = super::cmd_serve(&s(&["--prompt-park-disk-gib", "abc"])).unwrap_err();
    assert!(err.contains("invalid --prompt-park-disk-gib"));

    // #864: ConfigSchema SSOT parity (`memory.prompt_park_disk_gib`: NatRange(0, 1024), default 32)
    {
        use leansonic_core::generated_config_schema::{ConfigDefault, ConfigDomain, CONFIG_SCHEMA};
        use leansonic_core::sticky_slot::{
            parse_prompt_park_disk_gib, resolve_prompt_park_disk_gib, PROMPT_PARK_DISK_GIB_DEFAULT,
            PROMPT_PARK_DISK_GIB_MAX, PROMPT_PARK_DISK_GIB_MIN,
        };
        let meta = CONFIG_SCHEMA
            .iter()
            .find(|p| p.group == "memory" && p.name == "prompt_park_disk_gib")
            .expect("memory.prompt_park_disk_gib must exist in CONFIG_SCHEMA");
        assert_eq!(meta.cli_flag, "--prompt-park-disk-gib");
        assert_eq!(meta.legacy_env_var, "LEANSONIC_PROMPT_PARK_DISK_GIB");
        assert_eq!(
            meta.domain,
            ConfigDomain::NatRange(
                PROMPT_PARK_DISK_GIB_MIN as u64,
                PROMPT_PARK_DISK_GIB_MAX as u64
            )
        );
        assert_eq!(
            meta.default_val,
            ConfigDefault::Nat(PROMPT_PARK_DISK_GIB_DEFAULT as u64)
        );

        // Both CLI and env accept 0 and 1024, unset defaults to 32, CLI overrides env
        assert_eq!(parse_prompt_park_disk_gib("0").unwrap(), 0);
        assert_eq!(parse_prompt_park_disk_gib("1024").unwrap(), 1024);
        assert_eq!(resolve_prompt_park_disk_gib(None, None).unwrap(), 32);
        assert_eq!(resolve_prompt_park_disk_gib(None, Some("0")).unwrap(), 0);
        assert_eq!(
            resolve_prompt_park_disk_gib(None, Some("1024")).unwrap(),
            1024
        );
        assert_eq!(
            resolve_prompt_park_disk_gib(Some(64), Some("1025")).unwrap(),
            64
        );
        assert_eq!(
            resolve_prompt_park_disk_gib(Some(0), Some("bad")).unwrap(),
            0
        );

        // Both CLI and env reject 1025, huge values, negative, empty, non-numeric
        for bad in [
            "1025",
            "18446744073709551615",
            "99999999999999999999",
            "-1",
            "bad",
            "",
        ] {
            assert!(
                parse_prompt_park_disk_gib(bad).is_err(),
                "parse must reject `{bad}`"
            );
            assert!(
                resolve_prompt_park_disk_gib(None, Some(bad)).is_err(),
                "env resolve must reject `{bad}`"
            );
            let cli_err = super::cmd_serve(&s(&["--prompt-park-disk-gib", bad])).unwrap_err();
            assert!(
                cli_err.contains("--prompt-park-disk-gib"),
                "cmd_serve CLI must reject `{bad}`, got: {cli_err}"
            );
        }

        // Live env path in cmd_serve rejects out-of-range & non-numeric before opening dir
        let prev_env = std::env::var("LEANSONIC_PROMPT_PARK_DISK_GIB").ok();
        let probe_dir = std::env::temp_dir().join(format!(
            "leansonic_864_should_not_exist_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&probe_dir);
        for bad in ["1025", "18446744073709551615", "bad", ""] {
            std::env::set_var("LEANSONIC_PROMPT_PARK_DISK_GIB", bad);
            let env_err =
                super::cmd_serve(&s(&["--prompt-park-disk-dir", probe_dir.to_str().unwrap()]))
                    .unwrap_err();
            assert!(
                env_err.contains("LEANSONIC_PROMPT_PARK_DISK_GIB"),
                "cmd_serve env must reject `{bad}`, got: {env_err}"
            );
            assert!(
                !probe_dir.exists(),
                "cmd_serve must reject `{bad}` BEFORE opening disk dir"
            );
        }
        // Valid CLI overrides invalid env and reaches weights check
        std::env::set_var("LEANSONIC_PROMPT_PARK_DISK_GIB", "bad");
        let ok_override = super::cmd_serve(&s(&[
            "--prompt-park-disk-gib=1024",
            "-w",
            "/nonexistent_weights_864",
        ]))
        .unwrap_err();
        assert!(
            !ok_override.contains("prompt-park-disk-gib") && !ok_override.contains("unrecognized"),
            "valid CLI 1024 should override env and reach weights check, got: {ok_override}"
        );
        match prev_env {
            Some(v) => std::env::set_var("LEANSONIC_PROMPT_PARK_DISK_GIB", v),
            None => std::env::remove_var("LEANSONIC_PROMPT_PARK_DISK_GIB"),
        }
    }
    // On Linux with /dev/shm as tmpfs, `--prompt-park-disk-dir /dev/shm/...` fails closed BEFORE dir creation
    #[cfg(target_os = "linux")]
    {
        let probe = format!("/dev/shm/leansonic_serve_tmpfs_846_{}", std::process::id());
        let err = super::cmd_serve(&s(&[
            "--prompt-park-mode",
            "auto",
            "--prompt-park-disk-dir",
            &probe,
        ]))
        .unwrap_err();
        assert!(err.contains("tmpfs") || err.contains("ramfs") || err.contains("weights"));
        assert!(!std::path::Path::new(&probe).exists());
    }
}

#[test]
fn cli_and_env_top_k_matches_config_schema_837() {
    use leansonic_core::certified_head::{
        parse_sampling_top_k, resolve_sampling_top_k_value, SAMPLING_TOP_K_DEFAULT,
        SAMPLING_TOP_K_MAX, SAMPLING_TOP_K_MIN,
    };
    use leansonic_core::generated_config_schema::{ConfigDefault, ConfigDomain, CONFIG_SCHEMA};

    // 1. Verify exact parity with Lean 4 SSOT CONFIG_SCHEMA (`speculative.sampling_top_k`)
    let meta = CONFIG_SCHEMA
        .iter()
        .find(|p| p.group == "speculative" && p.name == "sampling_top_k")
        .expect("speculative.sampling_top_k must exist in CONFIG_SCHEMA");
    assert_eq!(meta.cli_flag, "--top-k");
    assert_eq!(meta.legacy_env_var, "LEANSONIC_TOP_K");
    assert_eq!(
        meta.domain,
        ConfigDomain::NatRange(SAMPLING_TOP_K_MIN as u64, SAMPLING_TOP_K_MAX as u64)
    );
    assert_eq!(
        meta.default_val,
        ConfigDefault::Nat(SAMPLING_TOP_K_DEFAULT as u64)
    );

    // 2. Unit parser & env validator boundaries
    assert_eq!(parse_sampling_top_k("1").unwrap(), 1);
    assert_eq!(parse_sampling_top_k("16").unwrap(), 16);
    assert_eq!(parse_sampling_top_k("64").unwrap(), 64);
    assert!(parse_sampling_top_k("0").is_err());
    assert!(parse_sampling_top_k("65").is_err());
    assert!(parse_sampling_top_k("-1").is_err());
    assert!(parse_sampling_top_k("abc").is_err());
    assert!(parse_sampling_top_k("").is_err());
    assert_eq!(resolve_sampling_top_k_value(None).unwrap(), 64);
    assert_eq!(resolve_sampling_top_k_value(Some("")).unwrap(), 64);
    assert_eq!(resolve_sampling_top_k_value(Some("20")).unwrap(), 20);
    assert!(resolve_sampling_top_k_value(Some("0")).is_err());
    assert!(resolve_sampling_top_k_value(Some("65")).is_err());

    // 3. Direct subcommand CLI parsing (`cmd_prompt`, `cmd_bench`, `cmd_serve`)
    let _env_guard = CliEnvGuard::acquire(&[
        "LEANSONIC_TOP_K",
        "LEANSONIC_CERT_HEAD_TOPK",
        "LEANSONIC_PROMPT_PARK_DISK_GIB",
    ]);

    let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };
    // Out-of-range --top-k fails closed with range error (NOT unrecognized flag!)
    for bad in ["0", "65", "nope"] {
        let e_p = super::cmd_prompt(&s(&["--top-k", bad, "-p", "hi"])).unwrap_err();
        assert!(
            e_p.contains("--top-k"),
            "cmd_prompt must validate --top-k={bad}, got: {e_p}"
        );
        assert!(!e_p.contains("unrecognized"), "got: {e_p}");

        let e_b = super::cmd_bench(&s(&["--top-k", bad])).unwrap_err();
        assert!(
            e_b.contains("--top-k"),
            "cmd_bench must validate --top-k={bad}, got: {e_b}"
        );
        assert!(!e_b.contains("unrecognized"), "got: {e_b}");

        let e_s = super::cmd_serve(&s(&["--top-k", bad])).unwrap_err();
        assert!(
            e_s.contains("--top-k"),
            "cmd_serve must validate --top-k={bad}, got: {e_s}"
        );
        assert!(!e_s.contains("unrecognized"), "got: {e_s}");
    }
    // Out-of-range LEANSONIC_TOP_K env fails closed before weights load
    std::env::set_var("LEANSONIC_TOP_K", "0");
    let env_err =
        super::cmd_prompt(&s(&["-w", "/nonexistent_weights_dir_837", "-p", "test"])).unwrap_err();
    assert!(
        env_err.contains("out-of-range --top-k / LEANSONIC_TOP_K"),
        "invalid LEANSONIC_TOP_K env must fail closed, got: {env_err}"
    );
    std::env::remove_var("LEANSONIC_TOP_K");

    // Valid --top-k=16 / --top-k 16 reaches weights check (never unrecognized flag!)
    let ok_p = super::cmd_prompt(&s(&[
        "--cert-head-topk",
        "--top-k",
        "16",
        "-w",
        "/nonexistent_weights_dir_837",
        "-p",
        "test",
    ]))
    .unwrap_err();
    assert!(
        !ok_p.contains("unrecognized") && !ok_p.contains("--top-k"),
        "cmd_prompt should accept --top-k 16 and reach weights check, got: {ok_p}"
    );
    let ok_b = super::cmd_bench(&s(&[
        "--cert-head-topk",
        "--top-k=16",
        "-w",
        "/nonexistent_weights_dir_837",
    ]))
    .unwrap_err();
    assert!(
        !ok_b.contains("unrecognized") && !ok_b.contains("--top-k"),
        "cmd_bench should accept --top-k=16 and reach tokens/weights check, got: {ok_b}"
    );
    let ok_s = super::cmd_serve(&s(&[
        "--cert-head-topk",
        "--top-k=16",
        "-w",
        "/nonexistent_weights_dir_837",
    ]))
    .unwrap_err();
    assert!(
        !ok_s.contains("unrecognized") && !ok_s.contains("--top-k"),
        "cmd_serve should accept --top-k=16 and reach weights check, got: {ok_s}"
    );
}
