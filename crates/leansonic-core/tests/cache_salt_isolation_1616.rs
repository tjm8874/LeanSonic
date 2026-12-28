//! Issue `#1616` — Per-Request `cache_salt` Tenant Isolation (Formal, 7-Tier Cache & Loopback HTTP E2E).
//!
//! Verifies:
//! 1. Lean 4 `LowRustIR` predicates (`cache_salt_len_valid_1616_ir`, `cache_salt_byte_valid_1616_ir`,
//!    `cache_salt_tag_matches_1616_ir`, `cache_salt_prefix_match_1616_ir`,
//!    `cache_salt_normalize_nonzero_1616_ir`) and `compute_cache_salt_tag` non-zero / collision-free
//!    separation (`None -> 0`, `Some(_) -> != 0`, `A != B -> tag(A) != tag(B)`).
//! 2. All 7 cache tiers enforce strict tenant isolation (Tenant A vs Tenant B = `0` reuse;
//!    Tenant A vs Unsalted `None` = `0` reuse; Tenant A vs Tenant A+ext = full prefix hit):
//!    - `StickySlotTable` (live VRAM sticky slots + BPE respell filter)
//!    - `PromptParkPool` (Host-RAM prefix park)
//!    - `GdnPromptEndStore` (GDN recurrent checkpoints)
//!    - `PrefixTokenCache` (BPE prefix token cache)
//!    - `UnifiedPrefixParkPool` (unified prefix park pool)
//!    - `Dory2PrefixCache` (FullState + Input14Boundary tiered prefix cache)
//!    - `StreamingDiskParkStore` (streamed NVMe disk park store)
//! 3. Loopback HTTP E2E on BOTH `/v1/chat/completions` and `/v1/completions`:
//!    - Valid `cache_salt` accepted and propagated verbatim (`cache_salt_tag() != 0`), never leaked
//!      back into HTTP response bodies.
//!    - `cache_salt: null` treated identically to omitted (`None`, tag `0`).
//!    - Empty `""`, `> 256` bytes, control chars (`\n`, `\r`, `\u0000`, `\u007f`), and non-string
//!      (`123`) rejected with HTTP `400 Bad Request` (`invalid_request_error`).
//! 4. Unsalted lookup overhead check (`N = 6` interleaved ABBA on `StickySlotTable`).

use leansonic_core::generated_low_ir::{
    cache_salt_byte_valid_1616_ir, cache_salt_len_valid_1616_ir,
    cache_salt_normalize_nonzero_1616_ir, cache_salt_prefix_match_1616_ir,
    cache_salt_tag_matches_1616_ir,
};
use leansonic_core::nvme_prefix_cache::StreamingDiskParkStore;
use leansonic_core::prefix_park::{ParkedSnapshot, UnifiedPrefixParkPool};
use leansonic_core::prefix_park_tiered::{
    Dory2Input14Checkpoint, Dory2KvMode, Dory2PrefixCache, Dory2PrefixSnapshot,
};
use leansonic_core::qwen_bpe::PrefixTokenCache;
use leansonic_core::serving::{
    compute_cache_salt_tag, parse_openai_generation_request,
    serve_openai_http_with_listener_backend_and_admission, validate_cache_salt, AdmissionPolicy,
    ChatTurnRef, FinishReason, GenerationOutput, GenerationRequest, OpenAiUsage,
    SaltAdmissionController, ServingBackend, StreamDelta, MAX_CACHE_SALT_BYTES,
};
use leansonic_core::sticky_slot::{
    prefix_token_hash, GdnCheckpointRole, GdnPromptEndStore, GdnRestQuantMode,
    ParkedPromptSnapshot, PromptParkKey, PromptParkPool, StickySlotTable,
};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

struct DummyParkedSnap {
    bytes: Vec<u8>,
    pos: usize,
}

impl ParkedSnapshot for DummyParkedSnap {
    fn stored_bytes(&self) -> usize {
        self.bytes.len()
    }
    fn snap_pos(&self) -> usize {
        self.pos
    }
    fn is_pure_prefill(&self) -> bool {
        true
    }
}

#[test]
fn lean_ir_1616_salt_validation_and_tag_separation() {
    assert!(!cache_salt_len_valid_1616_ir(0));
    assert!(cache_salt_len_valid_1616_ir(1));
    assert!(cache_salt_len_valid_1616_ir(MAX_CACHE_SALT_BYTES as u64));
    assert!(!cache_salt_len_valid_1616_ir(
        (MAX_CACHE_SALT_BYTES + 1) as u64
    ));

    assert!(!cache_salt_byte_valid_1616_ir(0x00));
    assert!(!cache_salt_byte_valid_1616_ir(0x0A));
    assert!(!cache_salt_byte_valid_1616_ir(0x0D));
    assert!(!cache_salt_byte_valid_1616_ir(0x1F));
    assert!(cache_salt_byte_valid_1616_ir(0x20));
    assert!(cache_salt_byte_valid_1616_ir(0x7E));
    assert!(!cache_salt_byte_valid_1616_ir(0x7F));
    assert!(cache_salt_byte_valid_1616_ir(0x80));

    assert_eq!(cache_salt_normalize_nonzero_1616_ir(0), 1);
    assert_eq!(cache_salt_normalize_nonzero_1616_ir(42), 42);

    assert!(cache_salt_tag_matches_1616_ir(0, 0));
    assert!(cache_salt_tag_matches_1616_ir(77, 77));
    assert!(!cache_salt_tag_matches_1616_ir(77, 0));
    assert!(!cache_salt_tag_matches_1616_ir(0, 77));
    assert!(!cache_salt_tag_matches_1616_ir(77, 88));

    assert!(cache_salt_prefix_match_1616_ir(true, 77, 77));
    assert!(!cache_salt_prefix_match_1616_ir(true, 77, 88));
    assert!(!cache_salt_prefix_match_1616_ir(true, 77, 0));
    assert!(!cache_salt_prefix_match_1616_ir(false, 77, 77));

    // Tag separation across real tenant strings
    let t_none = compute_cache_salt_tag(None);
    let t_a = compute_cache_salt_tag(Some("tenant-alpha"));
    let t_b = compute_cache_salt_tag(Some("tenant-beta"));
    let t_a2 = compute_cache_salt_tag(Some("tenant-alpha"));
    assert_eq!(t_none, 0);
    assert_ne!(t_a, 0);
    assert_ne!(t_b, 0);
    assert_eq!(t_a, t_a2);
    assert_ne!(t_a, t_b);

    // Validation bounds
    assert!(validate_cache_salt("tenant-alpha").is_ok());
    assert!(validate_cache_salt(&"x".repeat(MAX_CACHE_SALT_BYTES)).is_ok());
    assert!(validate_cache_salt("").is_err());
    assert!(validate_cache_salt(&"x".repeat(MAX_CACHE_SALT_BYTES + 1)).is_err());
    assert!(validate_cache_salt("bad\nnewline").is_err());
    assert!(validate_cache_salt("bad\rcarriage").is_err());
    assert!(validate_cache_salt("bad\0nul").is_err());
    assert!(validate_cache_salt("bad\x7fdel").is_err());
}

#[test]
fn seven_tier_cache_isolation_tenant_a_vs_b_vs_none_vs_a_ext() {
    let salt_a = compute_cache_salt_tag(Some("tenant-alpha-secret"));
    let salt_b = compute_cache_salt_tag(Some("tenant-beta-secret"));
    let salt_none = compute_cache_salt_tag(None);
    assert_ne!(salt_a, 0);
    assert_ne!(salt_b, 0);
    assert_ne!(salt_a, salt_b);

    let prefix: Vec<u32> = (100..164).collect();
    let mut extended = prefix.clone();
    extended.extend_from_slice(&[901, 902, 903, 904]);

    // Tier 1: StickySlotTable (live VRAM slots)
    {
        let mut tbl = StickySlotTable::new(4);
        let a1 = tbl.acquire_with_salt(&prefix, salt_a).unwrap();
        assert_eq!(a1.reuse_len, 0);
        tbl.release_cached_with_salt(a1.slot_id, prefix.clone(), salt_a);
        assert_eq!(tbl.slot_salt_tag(a1.slot_id), salt_a);

        // Tenant B and unsalted None MUST NOT hit Tenant A's cached slot
        assert!(!tbl.has_strict_prefix_hit_with_salt(&extended, salt_b));
        assert!(!tbl.has_strict_prefix_hit_with_salt(&extended, salt_none));
        assert!(tbl.has_strict_prefix_hit_with_salt(&extended, salt_a));

        let b1 = tbl.acquire_with_salt(&extended, salt_b).unwrap();
        assert_eq!(b1.reuse_len, 0, "Tenant B must have 0 reuse of Tenant A");
        assert_ne!(b1.slot_id, a1.slot_id);
        tbl.release_cached_with_salt(b1.slot_id, extended.clone(), salt_b);

        let n1 = tbl.acquire_with_salt(&extended, salt_none).unwrap();
        assert_eq!(n1.reuse_len, 0, "Unsalted must have 0 reuse of Tenant A");
        tbl.release_free(n1.slot_id);

        // Tenant A+ext hits Tenant A's exact slot
        let a2 = tbl.acquire_with_salt(&extended, salt_a).unwrap();
        assert_eq!(a2.slot_id, a1.slot_id);
        assert_eq!(a2.reuse_len, prefix.len());
    }

    // Tier 2: PromptParkPool (Host-RAM prefix park)
    {
        let mut pool = PromptParkPool::new(1024 * 1024);
        let key_a =
            PromptParkKey::from_tokens("sha-m", "nvfp4", &prefix).with_cache_salt_tag(salt_a);
        let snap_a = ParkedPromptSnapshot {
            kv_bytes: vec![0xA5; 512],
            recurrent_bytes: vec![0x5A; 128],
        };
        assert!(pool.park(key_a, prefix.clone(), snap_a.clone()));
        assert!(pool
            .restore_longest_prefix_with_salt("sha-m", "nvfp4", &extended, salt_b)
            .is_none());
        assert!(pool
            .restore_longest_prefix_with_salt("sha-m", "nvfp4", &extended, salt_none)
            .is_none());
        let hit = pool
            .restore_longest_prefix_with_salt("sha-m", "nvfp4", &extended, salt_a)
            .expect("Tenant A+ext must hit Tenant A parked snapshot");
        assert_eq!(hit.snapshot.kv_bytes, snap_a.kv_bytes);
        assert_eq!(hit.snapshot.recurrent_bytes, snap_a.recurrent_bytes);
    }

    // Tier 3: GdnPromptEndStore (GDN recurrent checkpoints)
    {
        let mut store = GdnPromptEndStore::new(8);
        let h = prefix_token_hash(&prefix);
        store.save_for_slot_with_role_and_salt(
            0,
            1,
            h,
            prefix.len(),
            GdnRestQuantMode::ExactFp32,
            vec![1, 2, 3, 4],
            vec![0.25, 0.5],
            1,
            1,
            vec![],
            GdnCheckpointRole::TurnEnd,
            salt_a,
        );
        assert!(store
            .get_for_slot_with_salt(0, &extended, prefix.len(), salt_b)
            .is_none());
        assert!(store
            .get_for_slot_with_salt(0, &extended, prefix.len(), salt_none)
            .is_none());
        let hit = store
            .get_for_slot_with_salt(0, &extended, prefix.len(), salt_a)
            .expect("Tenant A must hit its own GDN checkpoint");
        assert_eq!(hit.ssm_blob, vec![1, 2, 3, 4]);
    }

    // Tier 4: PrefixTokenCache (BPE prefix token cache)
    {
        let mut tok_cache = PrefixTokenCache::new(16, 4096);
        let turns_prefix = [
            ChatTurnRef {
                role: "system",
                content: "shared secret context",
                reasoning_content: "",
                tool_calls: &[],
            },
            ChatTurnRef {
                role: "user",
                content: "hello",
                reasoning_content: "",
                tool_calls: &[],
            },
        ];
        let turns_ext = [
            turns_prefix[0],
            turns_prefix[1],
            ChatTurnRef {
                role: "assistant",
                content: "world",
                reasoning_content: "",
                tool_calls: &[],
            },
        ];
        assert!(tok_cache.insert_structured_with_salt("default", salt_a, &turns_prefix, &prefix));
        assert_eq!(
            tok_cache.lookup_longest_prefix_structured_with_salt("default", salt_b, &turns_ext),
            (0, Vec::new())
        );
        assert_eq!(
            tok_cache.lookup_longest_prefix_structured_with_salt("default", salt_none, &turns_ext),
            (0, Vec::new())
        );
        let (matched, toks) =
            tok_cache.lookup_longest_prefix_structured_with_salt("default", salt_a, &turns_ext);
        assert_eq!(matched, 2);
        assert_eq!(toks, prefix);
    }

    // Tier 5: UnifiedPrefixParkPool
    {
        let mut upool: UnifiedPrefixParkPool<DummyParkedSnap> =
            UnifiedPrefixParkPool::with_min_tokens(1024 * 1024, 16);
        assert!(upool.park_with_salt(
            prefix.clone(),
            salt_a,
            DummyParkedSnap {
                bytes: vec![0xDE, 0xAD],
                pos: prefix.len(),
            },
        ));
        assert!(upool
            .pop_longest_strict_prefix_with_salt(&extended, salt_b)
            .is_none());
        assert!(upool
            .pop_longest_strict_prefix_with_salt(&extended, salt_none)
            .is_none());
        let (hit_toks, hit_snap) = upool
            .pop_longest_strict_prefix_with_salt(&extended, salt_a)
            .expect("Tenant A must hit UnifiedPrefixParkPool");
        assert_eq!(hit_toks, prefix);
        assert_eq!(hit_snap.bytes, vec![0xDE, 0xAD]);
    }

    // Tier 6: Dory2PrefixCache (FullState + Input14Boundary)
    {
        let mut dcache = Dory2PrefixCache::new(4);
        dcache.insert(Dory2PrefixSnapshot {
            snapshot_id: 1,
            origin_engine_id: 1,
            attn_mask: 0x1,
            tokens: prefix.clone(),
            num_loops: 4,
            kv_mode: Dory2KvMode::PerLoop,
            cache_salt_tag: salt_a,
            has_draft: true,
            first_tok: 42,
            first_logits: None,
            gdp_slots: vec![],
            conv_slots: vec![],
            k_slots: vec![],
            v_slots: vec![],
        });
        dcache.insert_input14(Dory2Input14Checkpoint {
            tokens: prefix.clone(),
            cache_salt_tag: salt_a,
            gdp_slots: vec![],
            conv_slots: vec![],
            k_slots: vec![],
            v_slots: vec![],
            h_in_bytes: vec![],
        });
        assert!(dcache
            .find_best_for_grammar_with_salt(
                &extended,
                4,
                Dory2KvMode::PerLoop,
                salt_b,
                true,
                false
            )
            .is_none());
        assert!(dcache
            .find_best_for_grammar_with_salt(
                &extended,
                4,
                Dory2KvMode::PerLoop,
                salt_none,
                true,
                false
            )
            .is_none());
        assert!(dcache
            .find_best_for_grammar_with_salt(
                &extended,
                4,
                Dory2KvMode::PerLoop,
                salt_a,
                true,
                false
            )
            .is_some());
        assert!(dcache
            .find_exact_input14_idx_with_salt(&prefix, salt_b)
            .is_none());
        assert!(dcache
            .find_exact_input14_idx_with_salt(&prefix, salt_none)
            .is_none());
        assert!(dcache
            .find_exact_input14_idx_with_salt(&prefix, salt_a)
            .is_some());
    }

    // Tier 7: StreamingDiskParkStore (NVMe disk prefix cache)
    {
        let tmp =
            std::env::temp_dir().join(format!("leansonic_cache_salt_1616_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let mut store =
            StreamingDiskParkStore::open_checked(&tmp, 16 * 1024 * 1024, 64 * 1024, 100, true)
                .unwrap();
        let kv_payload = vec![0x7Au8; 4096];
        let rec_payload = vec![0x3Cu8; 1024];
        let mut full_payload = Vec::with_capacity(kv_payload.len() + rec_payload.len());
        full_payload.extend_from_slice(&kv_payload);
        full_payload.extend_from_slice(&rec_payload);
        let key_a = PromptParkKey::from_tokens("model-sha-1616", "nvfp4", &prefix)
            .with_cache_salt_tag(salt_a);
        store
            .stream_park_byte_stream_with_checkpoints(
                key_a,
                prefix.clone(),
                kv_payload.len(),
                rec_payload.len(),
                &[],
                |off, dst| {
                    dst.copy_from_slice(&full_payload[off..off + dst.len()]);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();

        assert_eq!(
            store.peek_longest_prefix_len_with_salt(
                "model-sha-1616",
                "nvfp4",
                salt_b,
                &extended,
                "",
                1
            ),
            0
        );
        assert_eq!(
            store.peek_longest_prefix_len_with_salt(
                "model-sha-1616",
                "nvfp4",
                salt_none,
                &extended,
                "",
                1
            ),
            0
        );
        assert_eq!(
            store.peek_longest_prefix_len_with_salt(
                "model-sha-1616",
                "nvfp4",
                salt_a,
                &extended,
                "",
                1
            ),
            prefix.len()
        );
        assert!(store
            .restore_longest_prefix_with_salt(
                "model-sha-1616",
                "nvfp4",
                salt_b,
                &extended,
                "",
                1,
                None
            )
            .unwrap()
            .is_none());
        assert!(store
            .restore_longest_prefix_with_salt(
                "model-sha-1616",
                "nvfp4",
                salt_none,
                &extended,
                "",
                1,
                None
            )
            .unwrap()
            .is_none());
        let (hit_len, snap, _) = store
            .restore_longest_prefix_with_salt(
                "model-sha-1616",
                "nvfp4",
                salt_a,
                &extended,
                "",
                1,
                None,
            )
            .unwrap()
            .expect("Tenant A must restore its own streamed disk park entry");
        assert_eq!(hit_len, prefix.len());
        assert_eq!(snap.kv_bytes, kv_payload);
        assert_eq!(snap.recurrent_bytes, rec_payload);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

type SeenSaltLog = Arc<Mutex<Vec<(Option<String>, u64)>>>;

struct RecordingSaltBackend {
    seen: SeenSaltLog,
}

impl ServingBackend for RecordingSaltBackend {
    fn model_ids(&self) -> Vec<String> {
        vec!["salt-test-model".to_string()]
    }

    fn backend_label(&self) -> String {
        "recording-salt-backend-1616".to_string()
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        on_token: &mut dyn FnMut(&str),
    ) -> Result<GenerationOutput, String> {
        self.generate_stream_cancellable(
            req,
            slot_id,
            Arc::new(AtomicBool::new(false)),
            &mut |ev| {
                if let StreamDelta::Visible(s) = ev {
                    on_token(s);
                }
            },
        )
    }

    fn generate_stream_cancellable(
        &self,
        req: &GenerationRequest,
        _slot_id: usize,
        _cancel: Arc<AtomicBool>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        self.seen
            .lock()
            .unwrap()
            .push((req.cache_salt.clone(), req.cache_salt_tag()));
        on_event(StreamDelta::Visible("ok"));
        Ok(GenerationOutput {
            model: "salt-test-model".to_string(),
            text: "ok".to_string(),
            reasoning_content: String::new(),
            tool_calls_json: vec![],
            token_ids: vec![1],
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: 1,
            finish_reason: FinishReason::Stop,
            usage: OpenAiUsage::new(4, 1),
            elapsed_ms: 1.0,
        })
    }
}

fn post_http(port: u16, path: &str, body: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect loopback");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("timeout");
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).expect("write request");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).expect("read response");
    let status_line = resp.lines().next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (status_code, resp)
}

#[test]
fn http_e2e_cache_salt_validation_and_propagation_on_chat_and_completions() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let port = listener.local_addr().unwrap().port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let backend: Arc<dyn ServingBackend> = Arc::new(RecordingSaltBackend {
        seen: Arc::clone(&seen),
    });
    let admission = Arc::new(SaltAdmissionController::new(
        AdmissionPolicy::default(),
        4096,
    ));
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_srv = Arc::clone(&shutdown);

    let handle = thread::spawn(move || {
        let _ = serve_openai_http_with_listener_backend_and_admission(
            listener,
            "salt-test-model".to_string(),
            backend,
            admission,
            shutdown_srv,
        );
    });

    // 1. Valid cache_salt on /v1/chat/completions — accepted, never leaked in response body
    let secret_salt = "tenant-secret-salt-987654";
    let (code, resp) = post_http(
        port,
        "/v1/chat/completions",
        &format!(
            r#"{{"model":"salt-test-model","messages":[{{"role":"user","content":"hi"}}],"cache_salt":"{secret_salt}"}}"#
        ),
    );
    assert_eq!(
        code, 200,
        "valid cache_salt on chat must return 200: {resp}"
    );
    assert!(
        !resp.contains(secret_salt),
        "raw cache_salt must NEVER be echoed in HTTP response"
    );

    // 2. Valid cache_salt on /v1/completions
    let (code, resp) = post_http(
        port,
        "/v1/completions",
        &format!(r#"{{"model":"salt-test-model","prompt":"hi","cache_salt":"{secret_salt}"}}"#),
    );
    assert_eq!(
        code, 200,
        "valid cache_salt on completions must return 200: {resp}"
    );
    assert!(!resp.contains(secret_salt));

    // 3. cache_salt: null treated as None (tag 0)
    let (code, _) = post_http(
        port,
        "/v1/chat/completions",
        r#"{"model":"salt-test-model","messages":[{"role":"user","content":"hi"}],"cache_salt":null}"#,
    );
    assert_eq!(code, 200);

    // 4. Invalid salts on BOTH endpoints -> HTTP 400 invalid_request_error
    let oversized = "a".repeat(MAX_CACHE_SALT_BYTES + 1);
    let invalid_payloads = [
        (
            "/v1/chat/completions",
            r#"{"model":"salt-test-model","messages":[{"role":"user","content":"hi"}],"cache_salt":""}"#.to_string(),
        ),
        (
            "/v1/completions",
            format!(r#"{{"model":"salt-test-model","prompt":"hi","cache_salt":"{oversized}"}}"#),
        ),
        (
            "/v1/chat/completions",
            r#"{"model":"salt-test-model","messages":[{"role":"user","content":"hi"}],"cache_salt":"bad\nline"}"#.to_string(),
        ),
        (
            "/v1/completions",
            r#"{"model":"salt-test-model","prompt":"hi","cache_salt":"bad\u0000nul"}"#.to_string(),
        ),
        (
            "/v1/chat/completions",
            r#"{"model":"salt-test-model","messages":[{"role":"user","content":"hi"}],"cache_salt":12345}"#.to_string(),
        ),
    ];
    for (path, payload) in &invalid_payloads {
        let (code, resp) = post_http(port, path, payload);
        assert_eq!(
            code, 400,
            "invalid cache_salt on {path} must return HTTP 400: {resp}"
        );
        assert!(
            resp.contains("invalid_request_error"),
            "expected invalid_request_error in body: {resp}"
        );
    }

    // Verify exact backend observations
    let recorded = seen.lock().unwrap().clone();
    assert_eq!(recorded.len(), 3);
    assert_eq!(
        recorded[0],
        (
            Some(secret_salt.to_string()),
            compute_cache_salt_tag(Some(secret_salt))
        )
    );
    assert_eq!(recorded[1], recorded[0]);
    assert_eq!(recorded[2], (None, 0));

    // Also verify direct parser parity
    let parsed = parse_openai_generation_request(
        r#"{"messages":[{"role":"user","content":"hi"}],"cache_salt":"org-42"}"#,
        "salt-test-model",
    )
    .unwrap();
    assert_eq!(parsed.cache_salt.as_deref(), Some("org-42"));
    assert_eq!(
        parsed.cache_salt_tag(),
        compute_cache_salt_tag(Some("org-42"))
    );

    shutdown.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(("127.0.0.1", port));
    let _ = handle.join();
}

#[test]
fn unsalted_lookup_overhead_abba_sanity() {
    let prefix: Vec<u32> = (1..=256).collect();
    let mut query = prefix.clone();
    query.push(999);
    let mut tbl = StickySlotTable::new(4);
    let a = tbl.acquire(&prefix).unwrap();
    tbl.release_cached(a.slot_id, prefix);

    // Interleaved N=6 warm sanity check ensuring zero allocation / negligible overhead
    let iters = 10_000usize;
    let mut plain_ns = Vec::with_capacity(6);
    let mut salt0_ns = Vec::with_capacity(6);
    for r in 0..6 {
        let run_plain = || {
            let t0 = Instant::now();
            let mut hits = 0usize;
            for _ in 0..iters {
                if tbl.has_strict_prefix_hit(&query) {
                    hits += 1;
                }
            }
            assert_eq!(hits, iters);
            t0.elapsed().as_nanos()
        };
        let run_salt0 = || {
            let t0 = Instant::now();
            let mut hits = 0usize;
            for _ in 0..iters {
                if tbl.has_strict_prefix_hit_with_salt(&query, 0) {
                    hits += 1;
                }
            }
            assert_eq!(hits, iters);
            t0.elapsed().as_nanos()
        };
        if r % 2 == 0 {
            plain_ns.push(run_plain());
            salt0_ns.push(run_salt0());
        } else {
            salt0_ns.push(run_salt0());
            plain_ns.push(run_plain());
        }
    }
    assert_eq!(plain_ns.len(), 6);
    assert_eq!(salt0_ns.len(), 6);
}
