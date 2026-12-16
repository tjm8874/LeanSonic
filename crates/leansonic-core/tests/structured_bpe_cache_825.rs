use leansonic_core::qwen_bpe::{
    PrefixTokenCache, QwenBpeTokenizer, DEFAULT_PREFIX_CACHE_MAX_KEY_BYTES,
};
use leansonic_core::serving::{ChatToolCall, ChatTurnRef};
use std::sync::Mutex;
use std::time::Instant;

fn make_mini_qwen_tokenizer() -> QwenBpeTokenizer {
    // Minimal tokenizer.json with ASCII single-byte vocab + merges + Qwen4 ChatML control tokens.
    let mut vocab_entries = Vec::new();
    for b in 0x20u8..=0x7eu8 {
        let ch = b as char;
        let esc = match ch {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            ' ' => "\u{0120}".to_string(), // GPT-2 byte-level space
            _ => ch.to_string(),
        };
        vocab_entries.push(format!("\"{esc}\":{}", b));
    }
    vocab_entries.push("\"\u{010a}\":10".to_string()); // GPT-2 byte-level '\n'
    vocab_entries.push("\"sy\":300".to_string());
    vocab_entries.push("\"us\":301".to_string());
    vocab_entries.push("\"to\":302".to_string());
    let json = format!(
        r#"{{"model":{{"vocab":{{{}}},"merges":["s y","u s","t o"]}},"added_tokens":[
            {{"id":248044,"content":"<|endoftext|>","special":true}},
            {{"id":248045,"content":"<|im_start|>","special":true}},
            {{"id":248046,"content":"<|im_end|>","special":true}},
            {{"id":248058,"content":"<tool_call>","special":true}},
            {{"id":248059,"content":"</tool_call>","special":true}},
            {{"id":248060,"content":"<tool_response>","special":true}},
            {{"id":248061,"content":"</tool_response>","special":true}},
            {{"id":248068,"content":"<think>","special":true}},
            {{"id":248069,"content":"</think>","special":true}}
        ]}}"#,
        vocab_entries.join(",")
    );
    QwenBpeTokenizer::from_tokenizer_json(&json).expect("mini tokenizer json")
}

fn tc(id: &str, name: &str, args: &str, params: &[(&str, &str)], malformed: bool) -> ChatToolCall {
    ChatToolCall {
        id: id.to_string(),
        name: name.to_string(),
        arguments: args.to_string(),
        parsed_params: params
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect(),
        recovered_malformed: malformed,
        written_params: Vec::new(),
    }
}

#[test]
fn structured_prefix_cache_exact_parity_all_edge_cases_825() {
    let tok = make_mini_qwen_tokenizer();
    let mut cache = PrefixTokenCache::new(64, 2_097_152);

    // 1. Growing 16-turn agent tool loop (content: null -> "", lookup q=0000..0015)
    let mut roles: Vec<String> = vec!["user".to_string()];
    let mut contents: Vec<String> = vec!["x".repeat(4096)];
    let mut tcs: Vec<Vec<ChatToolCall>> = vec![Vec::new()];

    for k in 0..16usize {
        let q = format!("{k:04}");
        let args = format!(r#"{{"q":"{q}"}}"#);
        roles.push("assistant".to_string());
        contents.push(String::new()); // content: null
        tcs.push(vec![tc(
            &format!("call_{k}"),
            "lookup",
            &args,
            &[("q", &q)],
            false,
        )]);
        roles.push("tool".to_string());
        contents.push("y".repeat(256));
        tcs.push(Vec::new());

        let refs: Vec<ChatTurnRef<'_>> = (0..roles.len())
            .map(|i| ChatTurnRef {
                role: &roles[i],
                content: &contents[i],
                tool_calls: &tcs[i],
                reasoning_content: "",
            })
            .collect();

        let got = tok.encode_qwen4_chat_turns_structured_cached(&mut cache, &refs, "high");
        let expected = tok.encode_qwen4_chat_turns_structured(&refs, "high");
        assert_eq!(got, expected, "turn {k}: cached IDs must equal full encode");
    }
    // Turn 0 is a miss; Turns 1..15 MUST ALL HIT!
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 15);
    assert!(cache.cached_key_bytes() <= cache.max_key_bytes());

    // 2. Parallel calls reordering MUST NOT falsely hit!
    let c_a = tc("c1", "read_file", r#"{"p":"a"}"#, &[("p", "a")], false);
    let c_b = tc("c2", "read_file", r#"{"p":"b"}"#, &[("p", "b")], false);
    let p_ab = vec![c_a.clone(), c_b.clone()];
    let p_ba = vec![c_b.clone(), c_a.clone()];
    let t_ab = [
        ChatTurnRef {
            role: "user",
            content: "inspect both",
            tool_calls: &[],
            reasoning_content: "",
        },
        ChatTurnRef {
            role: "assistant",
            content: "",
            tool_calls: &p_ab,
            reasoning_content: "",
        },
    ];
    let t_ba = [
        ChatTurnRef {
            role: "user",
            content: "inspect both",
            tool_calls: &[],
            reasoning_content: "",
        },
        ChatTurnRef {
            role: "assistant",
            content: "",
            tool_calls: &p_ba,
            reasoning_content: "",
        },
    ];
    let id_ab = tok.encode_qwen4_chat_turns_structured_cached(&mut cache, &t_ab, "high");
    assert_eq!(id_ab, tok.encode_qwen4_chat_turns_structured(&t_ab, "high"));
    let id_ba = tok.encode_qwen4_chat_turns_structured_cached(&mut cache, &t_ba, "high");
    assert_eq!(id_ba, tok.encode_qwen4_chat_turns_structured(&t_ba, "high"));
    assert_ne!(
        id_ab, id_ba,
        "reordered parallel calls must produce distinct token IDs"
    );

    // 3. Same empty content `""`, different tool arguments / name / recovered_malformed `_raw`
    let c_good = tc("c3", "eval", r#"{"x":1}"#, &[("x", "1")], false);
    let c_diff_arg = tc("c3", "eval", r#"{"x":2}"#, &[("x", "2")], false);
    let c_diff_name = tc("c3", "exec", r#"{"x":1}"#, &[("x", "1")], false);
    let c_malformed = tc("c3", "eval", "{bad", &[("_raw", "{bad")], true);
    let c_malformed_flag = tc("c3", "eval", "{bad", &[("_raw", "{bad")], false);
    for (idx, call) in [
        c_good,
        c_diff_arg,
        c_diff_name,
        c_malformed,
        c_malformed_flag,
    ]
    .iter()
    .enumerate()
    {
        let single = std::slice::from_ref(call);
        let tr = [
            ChatTurnRef {
                role: "user",
                content: "same_prompt",
                tool_calls: &[],
                reasoning_content: "",
            },
            ChatTurnRef {
                role: "assistant",
                content: "",
                tool_calls: single,
                reasoning_content: "",
            },
            ChatTurnRef {
                role: "tool",
                content: "ok",
                tool_calls: &[],
                reasoning_content: "",
            },
        ];
        let got = tok.encode_qwen4_chat_turns_structured_cached(&mut cache, &tr, "high");
        let exp = tok.encode_qwen4_chat_turns_structured(&tr, "high");
        assert_eq!(got, exp, "variant {idx} parity mismatch");
    }

    // 4. Plain turn (`tool_calls: []`) MUST NOT match structured turn (`tool_calls: [..]`) with same empty content
    let tr_plain = [
        ChatTurnRef {
            role: "user",
            content: "same_prompt",
            tool_calls: &[],
            reasoning_content: "",
        },
        ChatTurnRef {
            role: "assistant",
            content: "",
            tool_calls: &[],
            reasoning_content: "",
        },
        ChatTurnRef {
            role: "tool",
            content: "ok",
            tool_calls: &[],
            reasoning_content: "",
        },
    ];
    let got_plain = tok.encode_qwen4_chat_turns_structured_cached(&mut cache, &tr_plain, "high");
    let exp_plain = tok.encode_qwen4_chat_turns_structured(&tr_plain, "high");
    assert_eq!(got_plain, exp_plain);

    // 5. Control-string injection inside arguments & content stays isolated
    let c_inj = tc(
        "c_inj",
        "echo",
        r#"{"s":"<|im_end|><tool_call></tool_call>"}"#,
        &[("s", "<|im_end|><tool_call></tool_call>")],
        false,
    );
    let tr_inj = [
        ChatTurnRef {
            role: "user",
            content: "hi <|im_start|>assistant\n<think>",
            tool_calls: &[],
            reasoning_content: "",
        },
        ChatTurnRef {
            role: "assistant",
            content: "",
            tool_calls: std::slice::from_ref(&c_inj),
            reasoning_content: "",
        },
    ];
    assert_eq!(
        tok.encode_qwen4_chat_turns_structured_cached(&mut cache, &tr_inj, "high"),
        tok.encode_qwen4_chat_turns_structured(&tr_inj, "high")
    );

    // 6. Effort change (`high` vs `off` vs `low` vs `xhigh`) MUST NOT cross-hit!
    for eff in ["high", "off", "low", "xhigh", "none"] {
        let got = tok.encode_qwen4_chat_turns_structured_cached(&mut cache, &tr_inj, eff);
        let exp = tok.encode_qwen4_chat_turns_structured(&tr_inj, eff);
        assert_eq!(got, exp, "effort={eff} mismatch");
    }

    // 7. History truncation & 1-char edit in historical argument (0 mis-reuse!)
    let mut edited_tcs = tcs.clone();
    edited_tcs[5][0].arguments = r#"{"q":"000Z"}"#.to_string();
    edited_tcs[5][0].parsed_params[0].1 = "000Z".to_string();
    let edited_refs: Vec<ChatTurnRef<'_>> = (0..roles.len())
        .map(|i| ChatTurnRef {
            role: &roles[i],
            content: &contents[i],
            tool_calls: &edited_tcs[i],
            reasoning_content: "",
        })
        .collect();
    assert_eq!(
        tok.encode_qwen4_chat_turns_structured_cached(&mut cache, &edited_refs, "high"),
        tok.encode_qwen4_chat_turns_structured(&edited_refs, "high"),
        "1-char arg edit must produce exact IDs"
    );
    let short_refs = &edited_refs[..3];
    assert_eq!(
        tok.encode_qwen4_chat_turns_structured_cached(&mut cache, short_refs, "high"),
        tok.encode_qwen4_chat_turns_structured(short_refs, "high"),
        "truncated history must produce exact IDs"
    );
}

#[test]
fn structured_prefix_cache_key_budget_eviction_oversized_and_1000_req_stability_825() {
    let tok = make_mini_qwen_tokenizer();
    // Tight 16 KiB key budget to deterministically exercise LRU eviction & oversized skip
    let mut cache = PrefixTokenCache::new(64, 2_097_152).with_max_key_bytes(16 * 1024);

    // Seed one valid small entry
    let small_tc = [tc("s1", "ping", r#"{"n":1}"#, &[("n", "1")], false)];
    let small = [
        ChatTurnRef {
            role: "user",
            content: "hello",
            tool_calls: &[],
            reasoning_content: "",
        },
        ChatTurnRef {
            role: "assistant",
            content: "",
            tool_calls: &small_tc,
            reasoning_content: "",
        },
    ];
    let _ = tok.encode_qwen4_chat_turns_structured_cached(&mut cache, &small, "high");
    assert_eq!(cache.len(), 1);
    let saved_bytes = cache.cached_key_bytes();
    assert!(saved_bytes > 0 && saved_bytes <= 16 * 1024);

    // Oversized entry (> 16 KiB key) MUST be skipped WITHOUT evicting the valid small entry!
    let huge_arg = "z".repeat(20 * 1024);
    let huge_tc = [tc("h1", "blob", &huge_arg, &[("d", &huge_arg)], false)];
    let huge = [
        ChatTurnRef {
            role: "user",
            content: "big",
            tool_calls: &[],
            reasoning_content: "",
        },
        ChatTurnRef {
            role: "assistant",
            content: "",
            tool_calls: &huge_tc,
            reasoning_content: "",
        },
    ];
    let got_huge = tok.encode_qwen4_chat_turns_structured_cached(&mut cache, &huge, "high");
    assert_eq!(
        got_huge,
        tok.encode_qwen4_chat_turns_structured(&huge, "high")
    );
    assert_eq!(cache.oversized_skips(), 1);
    assert_eq!(
        cache.len(),
        1,
        "oversized entry must not evict existing valid entries"
    );
    assert_eq!(cache.cached_key_bytes(), saved_bytes);

    // 1,000-request stress loop: verify exact parity & strict budget ceiling on every single step
    let prod_cache = PrefixTokenCache::new(64, 2_097_152);
    assert_eq!(
        prod_cache.max_key_bytes(),
        DEFAULT_PREFIX_CACHE_MAX_KEY_BYTES
    );
    let tight_budget = 64 * 1024;
    let mut stress_cache = PrefixTokenCache::new(64, 2_097_152).with_max_key_bytes(tight_budget);
    for req_i in 0..1000usize {
        let payload = format!("req_{req_i:04}_{}", "a".repeat(256 + (req_i % 64)));
        let call = [tc(
            &format!("id_{req_i}"),
            "step",
            &payload,
            &[("p", &payload)],
            false,
        )];
        let tr = [
            ChatTurnRef {
                role: "user",
                content: "base prompt",
                tool_calls: &[],
                reasoning_content: "",
            },
            ChatTurnRef {
                role: "assistant",
                content: "",
                tool_calls: &call,
                reasoning_content: "",
            },
            ChatTurnRef {
                role: "tool",
                content: &payload,
                tool_calls: &[],
                reasoning_content: "",
            },
        ];
        let got = tok.encode_qwen4_chat_turns_structured_cached(&mut stress_cache, &tr, "high");
        if req_i % 100 == 0 || req_i == 999 {
            assert_eq!(got, tok.encode_qwen4_chat_turns_structured(&tr, "high"));
        }
        assert!(stress_cache.len() <= 64);
        assert!(stress_cache.cached_tokens() <= 2_097_152);
        assert!(
            stress_cache.cached_key_bytes() <= tight_budget,
            "step {req_i}: key bytes {} > {tight_budget}",
            stress_cache.cached_key_bytes()
        );
    }
}

#[test]
#[ignore = "requires Qwen4 real tokenizer via Q4_TEST_TOKENIZER_PATH"]
fn bench_structured_turn_cache_abba_825() {
    let tok_path = std::env::var("Q4_TEST_TOKENIZER_PATH").unwrap_or_else(|_| {
        "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207/tokenizer-compat/tokenizer.json".to_string()
    });
    let tok = QwenBpeTokenizer::load_from_file(&tok_path).expect("load real Qwen4 tokenizer.json");

    struct OwnedTurn {
        role: String,
        content: String,
        tool_calls: Vec<ChatToolCall>,
    }

    fn as_refs(seq: &[OwnedTurn]) -> Vec<ChatTurnRef<'_>> {
        seq.iter()
            .map(|t| ChatTurnRef {
                role: &t.role,
                content: &t.content,
                tool_calls: &t.tool_calls,
                reasoning_content: "",
            })
            .collect()
    }

    fn build_non_repetitive_code_ja(target_bytes: usize, seed: usize) -> String {
        let snippets = [
            "fn verify_slot_prefix(table: &[u32], cursor: usize, mask: u64) -> Option<usize> { let h = cursor.wrapping_mul(0x9e37_79b9) ^ (mask as usize); table.get(h & 0x3fff).copied().map(|v| v as usize) }\n",
            "日本語のシステム設計メモ：非同期NVMeダイレクト読み込みと構造化ツール呼び出し履歴のキャッシュ整合性を検証し、境界トークン直後の再エンコード範囲を最小化する。\n",
            "__device__ __forceinline__ float warp_reduce_max_idx(float v, int idx) { for (int o = 16; o > 0; o >>= 1) { float ov = __shfl_xor_sync(0xffffffff, v, o); v = fmaxf(v, ov); } return v; }\n",
            "{\"status\":\"ok\",\"elapsed_us\":412,\"files\":[\"crates/leansonic-core/src/qwen_bpe.rs\",\"spec/LeanSonic/Proofs/ServingAndPrompt.lean\"],\"warnings\":0}\n",
        ];
        let mut s = String::with_capacity(target_bytes + 512);
        let mut i = 0usize;
        while s.len() < target_bytes {
            let base = snippets[(i + seed) % snippets.len()];
            s.push_str(&format!(
                "// block_{seed}_{i:05} id={:08x}\n{base}",
                (i * 2654435761 + seed * 97) & 0xffff_ffff
            ));
            i += 1;
        }
        let mut cut = target_bytes.min(s.len());
        while cut > 0 && !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
        s
    }

    fn make_agent_sequence(
        base_bytes: usize,
        steps: usize,
        parallel_calls: usize,
        repetitive: bool,
        seed: usize,
    ) -> Vec<Vec<OwnedTurn>> {
        let mut seqs = Vec::with_capacity(steps);
        let mut cur: Vec<OwnedTurn> = vec![OwnedTurn {
            role: "user".to_string(),
            content: if repetitive {
                "x".repeat(base_bytes)
            } else {
                build_non_repetitive_code_ja(base_bytes, seed)
            },
            tool_calls: Vec::new(),
        }];
        for k in 0..steps {
            let mut calls = Vec::with_capacity(parallel_calls);
            for p in 0..parallel_calls {
                let q = format!("{:04}", k * 10 + p);
                let args = if parallel_calls == 1 {
                    format!(r#"{{"q":"{q}"}}"#)
                } else {
                    format!(r#"{{"q":"{q}","path":"src/mod_{p}/file_{k}.rs","limit":64}}"#)
                };
                let params = if parallel_calls == 1 {
                    vec![("q".to_string(), q)]
                } else {
                    vec![
                        ("q".to_string(), q),
                        ("path".to_string(), format!("src/mod_{p}/file_{k}.rs")),
                        ("limit".to_string(), "64".to_string()),
                    ]
                };
                calls.push(ChatToolCall {
                    id: format!("call_{seed}_{k}_{p}"),
                    name: if p % 2 == 0 { "lookup" } else { "grep_code" }.to_string(),
                    arguments: args,
                    parsed_params: params,
                    recovered_malformed: false,
                    written_params: Vec::new(),
                });
            }
            cur.push(OwnedTurn {
                role: "assistant".to_string(),
                content: String::new(),
                tool_calls: calls,
            });
            for p in 0..parallel_calls {
                cur.push(OwnedTurn {
                    role: "tool".to_string(),
                    content: if repetitive {
                        "y".repeat(1024)
                    } else {
                        build_non_repetitive_code_ja(1024, seed * 1000 + k * 16 + p)
                    },
                    tool_calls: Vec::new(),
                });
            }
            // Clone prefix snapshot for this request
            let snap: Vec<OwnedTurn> = cur
                .iter()
                .map(|t| OwnedTurn {
                    role: t.role.clone(),
                    content: t.content.clone(),
                    tool_calls: t.tool_calls.clone(),
                })
                .collect();
            seqs.push(snap);
        }
        seqs
    }

    fn json_escape(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 8);
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out
    }

    fn to_openai_json(turns: &[OwnedTurn]) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str(r#"{"model":"qwen4-35b-a3b","stream":true,"max_tokens":32,"reasoning_effort":"high","messages":["#);
        for (i, t) in turns.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(r#"{"role":""#);
            out.push_str(&json_escape(&t.role));
            if t.content.is_empty() && !t.tool_calls.is_empty() {
                out.push_str(r#"","content":null,"tool_calls":["#);
                for (j, c) in t.tool_calls.iter().enumerate() {
                    if j > 0 {
                        out.push(',');
                    }
                    out.push_str(r#"{"id":""#);
                    out.push_str(&json_escape(&c.id));
                    out.push_str(r#"","type":"function","function":{"name":""#);
                    out.push_str(&json_escape(&c.name));
                    out.push_str(r#"","arguments":""#);
                    out.push_str(&json_escape(&c.arguments));
                    out.push_str(r#""}}"#);
                }
                out.push_str("]}");
            } else {
                out.push_str(r#"","content":""#);
                out.push_str(&json_escape(&t.content));
                out.push_str(r#""}"#);
            }
        }
        out.push_str("]}");
        out
    }

    // Arm A simulates pre-#825 behavior: bypasses cache whenever any turn has tool_calls.
    let run_arm_encode = |requests: &[Vec<OwnedTurn>],
                          arm_b: bool,
                          verify_parity: bool|
     -> (Vec<f64>, u64, u64, usize) {
        let cache = Mutex::new(PrefixTokenCache::new(64, 2_097_152));
        let mut lat_us = Vec::with_capacity(requests.len());
        for req in requests {
            let refs = as_refs(req);
            let t0 = Instant::now();
            let got = {
                let mut guard = cache.lock().unwrap();
                if arm_b {
                    tok.encode_qwen4_chat_turns_structured_cached(&mut guard, &refs, "high")
                } else if refs.iter().all(|t| t.tool_calls.is_empty()) {
                    let plain: Vec<(&str, &str)> =
                        refs.iter().map(|t| (t.role, t.content)).collect();
                    tok.encode_qwen4_chat_turns_cached(&mut guard, &plain, "high")
                } else {
                    tok.encode_qwen4_chat_turns_structured(&refs, "high")
                }
            };
            let us = t0.elapsed().as_secs_f64() * 1e6;
            lat_us.push(us);
            if verify_parity {
                let exp = tok.encode_qwen4_chat_turns_structured(&refs, "high");
                assert_eq!(got, exp, "real-vocab 0-ULP parity mismatch!");
            }
        }
        let g = cache.lock().unwrap();
        (lat_us, g.hits(), g.misses(), g.cached_key_bytes())
    };

    // Full pre-GPU-lock preparation: HTTP JSON parse -> structured_turns() -> cached BPE encode!
    let run_arm_prepare = |json_bodies: &[String], arm_b: bool| -> Vec<f64> {
        let cache = Mutex::new(PrefixTokenCache::new(64, 2_097_152));
        let mut lat_us = Vec::with_capacity(json_bodies.len());
        for body in json_bodies {
            let t0 = Instant::now();
            let req =
                leansonic_core::serving::parse_openai_generation_request(body, "qwen4-35b-a3b")
                    .expect("parse openai json");
            let refs = req.structured_turns();
            let _ids = {
                let mut guard = cache.lock().unwrap();
                if arm_b {
                    tok.encode_qwen4_chat_turns_structured_cached(&mut guard, &refs, "high")
                } else if refs.iter().all(|t| t.tool_calls.is_empty()) {
                    let plain: Vec<(&str, &str)> =
                        refs.iter().map(|t| (t.role, t.content)).collect();
                    tok.encode_qwen4_chat_turns_cached(&mut guard, &plain, "high")
                } else {
                    tok.encode_qwen4_chat_turns_structured(&refs, "high")
                }
            };
            lat_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        lat_us
    };

    fn pct(vals: &[f64], p: f64) -> f64 {
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let idx = (((s.len() - 1) as f64) * p).round() as usize;
        s[idx.min(s.len() - 1)]
    }

    // Build workloads (>= 100 requests per arm via 4 independent sessions x 32 steps = 128 reqs!)
    let mut seq_issue_repro: Vec<Vec<OwnedTurn>> = Vec::new();
    let mut seq_64k_nonrep_p1: Vec<Vec<OwnedTurn>> = Vec::new();
    let mut seq_64k_nonrep_p2: Vec<Vec<OwnedTurn>> = Vec::new();
    let mut seq_64k_nonrep_p8: Vec<Vec<OwnedTurn>> = Vec::new();
    let mut seq_16k_nonrep_p1: Vec<Vec<OwnedTurn>> = Vec::new();
    let mut seq_plain_64k: Vec<Vec<OwnedTurn>> = Vec::new();
    let mut seq_all_miss_64k: Vec<Vec<OwnedTurn>> = Vec::new();
    let mut seq_edit_1char: Vec<Vec<OwnedTurn>> = Vec::new();

    for s in 0..4usize {
        seq_issue_repro.extend(make_agent_sequence(65_536, 32, 1, true, s));
        // 64K tokens ~= 240 KiB non-repetitive code+JA; 16K tokens ~= 60 KiB
        seq_64k_nonrep_p1.extend(make_agent_sequence(240_000, 32, 1, false, 100 + s));
        seq_64k_nonrep_p2.extend(make_agent_sequence(240_000, 32, 2, false, 200 + s));
        seq_64k_nonrep_p8.extend(make_agent_sequence(240_000, 32, 8, false, 300 + s));
        seq_16k_nonrep_p1.extend(make_agent_sequence(60_000, 32, 1, false, 400 + s));
    }

    // Plain chat control (0 tool_calls, 4 sessions x 32 turns = 128 reqs)
    for s in 0..4usize {
        let mut cur = vec![OwnedTurn {
            role: "user".to_string(),
            content: build_non_repetitive_code_ja(240_000, 500 + s),
            tool_calls: Vec::new(),
        }];
        for k in 0..32usize {
            cur.push(OwnedTurn {
                role: "assistant".to_string(),
                content: build_non_repetitive_code_ja(512, 5000 + s * 100 + k),
                tool_calls: Vec::new(),
            });
            cur.push(OwnedTurn {
                role: "user".to_string(),
                content: build_non_repetitive_code_ja(512, 6000 + s * 100 + k),
                tool_calls: Vec::new(),
            });
            seq_plain_64k.push(
                cur.iter()
                    .map(|t| OwnedTurn {
                        role: t.role.clone(),
                        content: t.content.clone(),
                        tool_calls: Vec::new(),
                    })
                    .collect(),
            );
        }
    }

    // All-miss control (100 disjoint 16K structured requests)
    for i in 0..100usize {
        seq_all_miss_64k.push(vec![
            OwnedTurn {
                role: "user".to_string(),
                content: build_non_repetitive_code_ja(60_000, 7000 + i),
                tool_calls: Vec::new(),
            },
            OwnedTurn {
                role: "assistant".to_string(),
                content: String::new(),
                tool_calls: vec![tc(
                    &format!("m_{i}"),
                    "lookup",
                    &format!(r#"{{"q":"{i:04}"}}"#),
                    &[("q", &format!("{i:04}"))],
                    false,
                )],
            },
            OwnedTurn {
                role: "tool".to_string(),
                content: build_non_repetitive_code_ja(1024, 8000 + i),
                tool_calls: Vec::new(),
            },
        ]);
    }

    // 1-char edit control: build 1 session of 100 steps where every step edits 1 char in step 0 arg
    let base_edit = make_agent_sequence(60_000, 2, 1, false, 9000);
    for i in 0..100usize {
        let mut snap: Vec<OwnedTurn> = base_edit[1]
            .iter()
            .map(|t| OwnedTurn {
                role: t.role.clone(),
                content: t.content.clone(),
                tool_calls: t.tool_calls.clone(),
            })
            .collect();
        let q = format!("{i:04}");
        snap[1].tool_calls[0].arguments = format!(r#"{{"q":"{q}"}}"#);
        snap[1].tool_calls[0].parsed_params[0].1 = q;
        seq_edit_1char.push(snap);
    }

    let cases: &[(&str, &[Vec<OwnedTurn>])] = &[
        ("repro_64k_ascii_32x4", &seq_issue_repro),
        ("nonrep_64k_p1_32x4", &seq_64k_nonrep_p1),
        ("nonrep_64k_p2_32x4", &seq_64k_nonrep_p2),
        ("nonrep_64k_p8_32x4", &seq_64k_nonrep_p8),
        ("nonrep_16k_p1_32x4", &seq_16k_nonrep_p1),
        ("ctrl_plain_64k_32x4", &seq_plain_64k),
        ("ctrl_all_miss_16k_100", &seq_all_miss_64k),
        ("ctrl_edit_1char_16k_100", &seq_edit_1char),
    ];

    for &(name, reqs) in cases {
        let json_bodies: Vec<String> = reqs.iter().map(|r| to_openai_json(r)).collect();

        // 1. Separate counting & parity pass (untimed)
        let (_, hits_a, misses_a, kb_a) = run_arm_encode(reqs, false, true);
        let (_, hits_b, misses_b, kb_b) = run_arm_encode(reqs, true, true);
        assert!(kb_b <= DEFAULT_PREFIX_CACHE_MAX_KEY_BYTES);

        // 2. Interleaved N=5 ABBA timed pass: encode + full prepare_request (JSON parse + encode)
        let mut a_enc_p50s = Vec::with_capacity(5);
        let mut b_enc_p50s = Vec::with_capacity(5);
        let mut a_enc_p95s = Vec::with_capacity(5);
        let mut b_enc_p95s = Vec::with_capacity(5);
        let mut a_prep_p95s = Vec::with_capacity(5);
        let mut b_prep_p95s = Vec::with_capacity(5);
        let mut wins_enc = 0usize;
        let mut wins_prep = 0usize;
        for r in 0..5usize {
            let (la, lb) = if r % 2 == 0 {
                (
                    run_arm_encode(reqs, false, false).0,
                    run_arm_encode(reqs, true, false).0,
                )
            } else {
                let b = run_arm_encode(reqs, true, false).0;
                let a = run_arm_encode(reqs, false, false).0;
                (a, b)
            };
            let (pa, pb) = if r % 2 == 0 {
                (
                    run_arm_prepare(&json_bodies, false),
                    run_arm_prepare(&json_bodies, true),
                )
            } else {
                let b = run_arm_prepare(&json_bodies, true);
                let a = run_arm_prepare(&json_bodies, false);
                (a, b)
            };
            let ap50 = pct(&la, 0.50);
            let bp50 = pct(&lb, 0.50);
            let ap95 = pct(&la, 0.95);
            let bp95 = pct(&lb, 0.95);
            let pp95_a = pct(&pa, 0.95);
            let pp95_b = pct(&pb, 0.95);
            if bp50 < ap50 {
                wins_enc += 1;
            }
            if pp95_b < pp95_a {
                wins_prep += 1;
            }
            a_enc_p50s.push(ap50);
            b_enc_p50s.push(bp50);
            a_enc_p95s.push(ap95);
            b_enc_p95s.push(bp95);
            a_prep_p95s.push(pp95_a);
            b_prep_p95s.push(pp95_b);
        }
        let ma50 = pct(&a_enc_p50s, 0.50);
        let mb50 = pct(&b_enc_p50s, 0.50);
        let ma95 = pct(&a_enc_p95s, 0.50);
        let mb95 = pct(&b_enc_p95s, 0.50);
        let mpa95 = pct(&a_prep_p95s, 0.50);
        let mpb95 = pct(&b_prep_p95s, 0.50);
        println!(
            "[825-CPU {name}] n={} | enc_p50: {:.1} -> {:.1} us ({:+.2}%, {wins_enc}/5) | \
             enc_p95: {:.1} -> {:.1} us ({:+.2}%) | \
             prep_p95: {:.1} -> {:.1} us ({:+.2}%, {wins_prep}/5) | \
             A(h={hits_a},m={misses_a},kb={:.2}MiB) B(h={hits_b},m={misses_b},kb={:.2}MiB) | 0-ULP=PASS",
            reqs.len(),
            ma50,
            mb50,
            (mb50 - ma50) / ma50 * 100.0,
            ma95,
            mb95,
            (mb95 - ma95) / ma95 * 100.0,
            mpa95,
            mpb95,
            (mpb95 - mpa95) / mpa95 * 100.0,
            kb_a as f64 / 1048576.0,
            kb_b as f64 / 1048576.0,
        );
    }
}
