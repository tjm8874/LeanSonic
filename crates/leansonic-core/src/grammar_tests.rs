//! Extracted unit tests for `grammar.rs` (`Wave 7C` file-bloat refactoring).

#[cfg(test)]
mod tests {
    use super::super::*;

    fn test_vocab() -> Vec<Vec<u8>> {
        let mut v: Vec<Vec<u8>> = Vec::new();
        // 0..128: single ASCII bytes
        for b in 0u8..128u8 {
            v.push(vec![b]);
        }
        // Multi-byte common JSON/tool tokens
        for s in [
            "{\"path\": \"",
            "\", \"line\": ",
            "\"status\": ",
            "\"ok\"",
            "\"err\"",
            "true",
            "false",
            "null",
            "<tool_call>\n<function=get_",
            "weather",
            "time",
            "\"}",
            "}",
        ] {
            v.push(s.as_bytes().to_vec());
        }
        // Control token (empty bytes, `#447`) at id = v.len(), EOS at id = v.len() + 1
        v.push(Vec::new()); // control opener
        v.push(Vec::new()); // EOS
        v
    }

    #[test]
    fn allow_bitset_32x_compression_and_0ulp_logit_masking() {
        let n_vocab = 248_320;
        let mut bs = AllowBitset::new_empty(n_vocab);
        assert_eq!(bs.as_u32_slice().len(), n_vocab.div_ceil(32));
        assert_eq!(bs.byte_len(), 31_040); // 31 KB vs 993 KB f32[248320] (32x smaller!)

        bs.allow(42);
        assert_eq!(bs.unique_allowed_token(), Some(42));
        bs.allow(1000);
        assert_eq!(bs.unique_allowed_token(), None);
        assert_eq!(bs.count_allowed(), 2);

        let mut logits = vec![1.5f32; 1024];
        logits[42] = -0.25;
        logits[1000] = 3.75;
        bs.apply_to_logits(&mut logits);
        assert_eq!(logits[42].to_bits(), (-0.25f32).to_bits()); // 0-ULP preserved
        assert_eq!(logits[1000].to_bits(), (3.75f32).to_bits()); // 0-ULP preserved
        assert!(logits[0].is_infinite() && logits[0].is_sign_negative());
        assert!(logits[999].is_infinite() && logits[999].is_sign_negative());
    }

    #[test]
    fn nested_json_schema_enum_required_and_jump_forward() {
        let schema_str = r#"{
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "line": { "type": "integer" },
                "meta": {
                    "type": "object",
                    "properties": {
                        "status": { "type": "string", "enum": ["ok", "err"] }
                    },
                    "required": ["status"],
                    "additionalProperties": false
                }
            },
            "required": ["path", "line", "meta"],
            "additionalProperties": false
        }"#;
        let schema = JsonSchema::from_json_str(schema_str).expect("parse nested schema");
        let vocab = test_vocab();
        let eos = (vocab.len() - 1) as u32;
        let mut cg = CompiledGrammar::new(
            GrammarState::from_json_schema(schema),
            vocab.clone(),
            vec![eos],
            64,
        );

        // Jump-Forward must immediately emit `{"path": "` in 1 token (0 forward passes)!
        let jf1 = cg.forced_continuation();
        let jf1_bytes: Vec<u8> = jf1
            .iter()
            .flat_map(|&id| vocab[id as usize].clone())
            .collect();
        assert_eq!(std::str::from_utf8(&jf1_bytes).unwrap(), "{\"path\": \"");

        // Emit `"a.rs"` + closing quote
        assert!(cg.advance_token(b'a' as u32));
        assert!(cg.advance_token(b'"' as u32));

        // Jump-Forward must immediately emit `, "line": `!
        let jf2 = cg.forced_continuation();
        let jf2_bytes: Vec<u8> = jf2
            .iter()
            .flat_map(|&id| vocab[id as usize].clone())
            .collect();
        assert_eq!(std::str::from_utf8(&jf2_bytes).unwrap(), ", \"line\": ");

        // Bitset must reject letters and allow digits / '-'
        let bs = cg.allow_bitset();
        assert!(bs.is_allowed(b'4' as usize));
        assert!(bs.is_allowed(b'-' as usize));
        assert!(!bs.is_allowed(b'a' as usize));
        assert!(!bs.is_allowed(eos as usize));

        assert!(cg.advance_token(b'7' as u32));
        assert!(cg.advance_token(b',' as u32));

        // Jump-Forward emits ` "meta": {"status": "` (common prefix of `"ok"` and `"err"` includes `"`)!
        let jf3 = cg.forced_continuation();
        let jf3_bytes: Vec<u8> = jf3
            .iter()
            .flat_map(|&id| vocab[id as usize].clone())
            .collect();
        assert_eq!(
            std::str::from_utf8(&jf3_bytes).unwrap(),
            " \"meta\": {\"status\": \""
        );

        // Now only 'o' (ok) or 'e' (err) are allowed!
        let bs2 = cg.allow_bitset();
        assert!(bs2.is_allowed(b'o' as usize));
        assert!(bs2.is_allowed(b'e' as usize));
        assert!(!bs2.is_allowed(b'x' as usize));

        // Choose 'o' -> Jump-Forward completes `k"}}` all the way to accepting!
        assert!(cg.advance_token(b'o' as u32));
        let jf4 = cg.forced_continuation();
        let jf4_bytes: Vec<u8> = jf4
            .iter()
            .flat_map(|&id| vocab[id as usize].clone())
            .collect();
        assert_eq!(std::str::from_utf8(&jf4_bytes).unwrap(), "k\"}}");
        assert!(cg.is_accepting());
        assert_eq!(cg.allow_bitset().unique_allowed_token(), Some(eos));
    }

    #[test]
    fn multi_tool_common_prefix_jump_forward_and_control_opener_447() {
        let vocab = test_vocab();
        let ctrl_opener = (vocab.len() - 2) as u32;
        let eos = (vocab.len() - 1) as u32;

        let target = GrammarState::from_multi_tool_names(
            b"<tool_call>\n<function=",
            &["get_weather", "get_time"],
        );
        let mut cg = CompiledGrammar::new(target.clone(), vocab.clone(), vec![eos], 32)
            .with_control_opener(ctrl_opener, target);

        // Before opener fires, ONLY the empty-byte control token is allowed (#447)
        assert_eq!(cg.allow_bitset().unique_allowed_token(), Some(ctrl_opener));

        // Jump-Forward fires control opener + common prefix `<tool_call>\n<function=get_`!
        let jf = cg.forced_continuation();
        assert_eq!(jf[0], ctrl_opener);
        let text: Vec<u8> = jf[1..]
            .iter()
            .flat_map(|&id| vocab[id as usize].clone())
            .collect();
        assert_eq!(
            std::str::from_utf8(&text).unwrap(),
            "<tool_call>\n<function=get_"
        );

        // Speculative draft pruning: `[b'w', b'e', b'X', b't']` must truncate at `b'X'`!
        let pruned = cg.prune_spec_draft(&[b'w' as u32, b'e' as u32, b'X' as u32, b't' as u32]);
        assert_eq!(pruned, vec![b'w' as u32, b'e' as u32]);
    }

    #[test]
    fn response_format_json_schema_parsing() {
        let rf = parse_response_format_str(
            r#"{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}}}"#,
        )
        .expect("parse response_format");
        match rf {
            ResponseFormat::JsonSchema { name, schema } => {
                assert_eq!(name, "answer");
                assert!(matches!(schema, JsonSchema::Object { .. }));
            }
            _ => panic!("expected JsonSchema"),
        }
    }

    #[test]
    #[ignore = "requires an SM120 GPU; run under compute-sanitizer --tool memcheck --padding 65536"]
    fn gpu_packed_u32_bitset_mask_0ulp_parity_and_h2d_speedup() {
        use crate::cuda_ffi::{check_cu, compile_cuda_to_ptx_nvrtc, CudaContextHandle, DeviceBuf};
        use std::ffi::{c_void, CString};
        use std::time::Instant;

        let ctx = CudaContextHandle::init(0).expect("CUDA context");
        let src = r#"
        extern "C" __global__ void test_apply_bitset_mask_f32(
            float* __restrict__ logits,
            const unsigned int* __restrict__ allow_bitset,
            int vocab_size) {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < vocab_size) {
                const unsigned int word = __ldg(allow_bitset + (idx >> 5));
                if (((word >> (idx & 31)) & 1u) == 0u) {
                    logits[idx] = -__int_as_float(0x7f800000);
                }
            }
        }
        "#;
        let ptx = compile_cuda_to_ptx_nvrtc(src, "sm_120").expect("nvrtc compile");
        let mut module = std::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr().cast::<c_void>()),
                "cuModuleLoadData",
            )
            .expect("load ptx");
        }
        let mut f_mask = std::ptr::null_mut();
        let name = CString::new("test_apply_bitset_mask_f32").unwrap();
        unsafe {
            check_cu(
                (ctx.api.cuModuleGetFunction)(&mut f_mask, module, name.as_ptr()),
                "get test_apply_bitset_mask_f32",
            )
            .expect("get kernel");
        }

        let n_vocab = 248_320usize;
        let mut bs = AllowBitset::new_empty(n_vocab);
        for tok in (0..n_vocab).step_by(7) {
            bs.allow(tok);
        }
        let h_logits: Vec<f32> = (0..n_vocab)
            .map(|i| ((i as f32) * 0.0013).sin() * 12.5)
            .collect();
        let mut ref_logits = h_logits.clone();
        bs.apply_to_logits(&mut ref_logits);

        let logits_bytes = unsafe {
            core::slice::from_raw_parts(h_logits.as_ptr().cast::<u8>(), h_logits.len() * 4)
        };
        let d_logits = DeviceBuf::from_host_bytes(&ctx, logits_bytes).expect("upload logits");
        let words = bs.as_u32_slice();
        let bits_bytes = unsafe {
            core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words))
        };
        let d_bits = DeviceBuf::from_host_bytes(&ctx, bits_bytes).expect("upload bitset");

        let mut p_logits = d_logits.ptr;
        let mut p_bits = d_bits.ptr;
        let mut v_sz = n_vocab as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut p_logits as *mut _) as *mut c_void,
            (&mut p_bits as *mut _) as *mut c_void,
            (&mut v_sz as *mut _) as *mut c_void,
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f_mask,
                    (n_vocab as u32).div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "launch q38_apply_bitset_mask_f32",
            )
            .expect("launch");
        }
        ctx.sync_compute().expect("sync");

        let mut gpu_out = vec![0.0f32; n_vocab];
        d_logits.copy_to_host_f32(&mut gpu_out).expect("d2h");
        for i in 0..n_vocab {
            assert_eq!(
                gpu_out[i].to_bits(),
                ref_logits[i].to_bits(),
                "0-ULP mismatch at token {i}: gpu={} ref={}",
                gpu_out[i],
                ref_logits[i]
            );
        }

        // Microbenchmark: 200x H2D of 31 KB u32 bitset + GPU mask vs 200x H2D of 993 KB f32[n_vocab]
        let iters = 200;
        let t0 = Instant::now();
        for _ in 0..iters {
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_bits.ptr,
                        bits_bytes.as_ptr().cast::<c_void>(),
                        bits_bytes.len(),
                        ctx.compute_stream,
                    ),
                    "h2d bits",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        f_mask,
                        (n_vocab as u32).div_ceil(256),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch mask",
                )
                .unwrap();
            }
        }
        ctx.sync_compute().unwrap();
        let bitset_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_logits.ptr,
                        h_logits.as_ptr().cast::<c_void>(),
                        h_logits.len() * 4,
                        ctx.compute_stream,
                    ),
                    "h2d f32",
                )
                .unwrap();
            }
        }
        ctx.sync_compute().unwrap();
        let f32_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "[#454 GPU Bitset Benchmark] n_vocab={n_vocab} | u32 bitset (31 KB) H2D+mask = {bitset_us:.2} us | f32[n_vocab] (993 KB) H2D = {f32_us:.2} us | speedup = {:.2}x",
            f32_us / bitset_us
        );
    }

    #[test]
    fn nonstrict_tool_allows_additional_properties_and_strict_rejects_them() {
        let nonstrict_rf = r#"{
            "type": "json_schema",
            "json_schema": {
                "name": "get_weather",
                "schema": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                }
            }
        }"#;
        let strict_rf = r#"{
            "type": "json_schema",
            "json_schema": {
                "name": "get_weather",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                }
            }
        }"#;
        let explicit_closed_rf = r#"{
            "type": "json_schema",
            "json_schema": {
                "name": "get_weather",
                "schema": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }"#;

        let accepts = |rf_json: &str, payload: &str| -> bool {
            let ResponseFormat::JsonSchema { schema, .. } =
                parse_response_format_str(rf_json).unwrap()
            else {
                panic!("expected json_schema");
            };
            let mut st = GrammarState::from_json_schema(schema);
            for b in payload.bytes() {
                let Some(nxt) = st.advance_byte(b) else {
                    return false;
                };
                st = nxt;
            }
            st.is_accepting()
        };

        let exact = r#"{"city": "Tokyo"}"#;
        let with_extra = r#"{"city": "Tokyo", "units": "celsius"}"#;

        // Non-strict tool accepts both exact and extra properties (#629)
        assert!(accepts(nonstrict_rf, exact));
        assert!(accepts(nonstrict_rf, with_extra));
        // `strict: true` rejects undeclared extra properties
        assert!(accepts(strict_rf, exact));
        assert!(!accepts(strict_rf, with_extra));
        // Explicit `"additionalProperties": false` rejects extra properties even without `strict`
        assert!(accepts(explicit_closed_rf, exact));
        assert!(!accepts(explicit_closed_rf, with_extra));
    }

    #[test]
    fn xml_tool_call_preserves_declared_parameter_types_707() {
        let props = vec![
            ("limit".to_string(), JsonSchema::Integer),
            ("enabled".to_string(), JsonSchema::Boolean),
            ("ratio".to_string(), JsonSchema::Number),
            (
                "tags".to_string(),
                JsonSchema::Array {
                    items: Box::new(JsonSchema::Integer),
                },
            ),
            ("query".to_string(), JsonSchema::String),
        ];
        let accepts_xml = |payload: &str| -> bool {
            let mut st = GrammarState::from_xml_tool_schema("search_docs", props.clone());
            for b in payload.bytes() {
                let Some(nxt) = st.advance_byte(b) else {
                    return false;
                };
                st = nxt;
            }
            st.is_accepting()
        };

        let valid_typed = "<tool_call>\n<function=search_docs>\n\
<parameter=limit>\n42\n</parameter>\n\
<parameter=enabled>\ntrue\n</parameter>\n\
<parameter=ratio>\n3.14\n</parameter>\n\
<parameter=tags>\n[1, 2, 3]\n</parameter>\n\
<parameter=query>\n\"blackwell\"\n</parameter>\n\
</function>\n</tool_call>";
        assert!(accepts_xml(valid_typed));

        // Declared `integer` must NOT be squashed into a quoted string `"42"`.
        let squashed_int =
            valid_typed.replace("<parameter=limit>\n42\n", "<parameter=limit>\n\"42\"\n");
        assert!(!accepts_xml(&squashed_int));

        // Declared `boolean` must NOT be squashed into `"true"`.
        let squashed_bool = valid_typed.replace(
            "<parameter=enabled>\ntrue\n",
            "<parameter=enabled>\n\"true\"\n",
        );
        assert!(!accepts_xml(&squashed_bool));

        // Declared `array<integer>` must NOT be squashed into `"[1, 2, 3]"`.
        let squashed_arr = valid_typed.replace(
            "<parameter=tags>\n[1, 2, 3]\n",
            "<parameter=tags>\n\"[1, 2, 3]\"\n",
        );
        assert!(!accepts_xml(&squashed_arr));
    }

    #[test]
    fn json_schema_and_xml_union_bare_types_red_to_green_754() {
        let accepts = |schema_json: &str, payload: &str| -> bool {
            let schema = JsonSchema::from_json_str(schema_json).expect("parse union schema");
            let mut st = GrammarState::from_json_schema(schema);
            for b in payload.bytes() {
                let Some(nxt) = st.advance_byte(b) else {
                    return false;
                };
                st = nxt;
            }
            st.is_accepting()
        };

        // 1. `anyOf` bare primitive union: number | string (must NOT fall back to AnyJsonObject `{...}`)
        let any_of = r#"{"anyOf": [{"type": "number"}, {"type": "string"}]}"#;
        assert!(accepts(any_of, "42"), "anyOf must accept integer/number");
        assert!(accepts(any_of, "-3.14"), "anyOf must accept negative float");
        assert!(accepts(any_of, "\"hello\""), "anyOf must accept string");
        assert!(
            !accepts(any_of, "{}"),
            "anyOf [number, string] must reject object `{{}}`"
        );
        assert!(
            !accepts(any_of, "true"),
            "anyOf [number, string] must reject boolean"
        );
        assert!(
            !accepts(any_of, "null"),
            "anyOf [number, string] must reject null"
        );

        // 2. `oneOf` nullable integer: integer | null
        let one_of = r#"{"oneOf": [{"type": "integer"}, {"type": "null"}]}"#;
        assert!(accepts(one_of, "123"));
        assert!(accepts(one_of, "-7"));
        assert!(accepts(one_of, "null"));
        assert!(!accepts(one_of, "3.14"), "integer branch must reject float");
        assert!(!accepts(one_of, "\"123\""));
        assert!(!accepts(one_of, "{}"));

        // 3. `"type": [...]` array union: string | null and string | integer
        let type_arr = r#"{"type": ["string", "null"]}"#;
        assert!(accepts(type_arr, "\"ok\""));
        assert!(accepts(type_arr, "null"));
        assert!(!accepts(type_arr, "42"));
        assert!(!accepts(type_arr, "{}"));

        // 4. Constrained branch preservation (`enum` / `strict` object inside union must NOT loosen)
        let constrained_rf = r#"{
            "type": "json_schema",
            "json_schema": {
                "name": "strict_union",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "val": {
                            "anyOf": [
                                {"type": "string", "enum": ["alpha", "beta"]},
                                {"type": "integer"}
                            ]
                        }
                    },
                    "required": ["val"]
                }
            }
        }"#;
        let ResponseFormat::JsonSchema { schema, .. } =
            parse_response_format_str(constrained_rf).expect("parse constrained union")
        else {
            panic!("expected JsonSchema");
        };
        let accepts_schema = |s: &JsonSchema, payload: &str| -> bool {
            let mut st = GrammarState::from_json_schema(s.clone());
            for b in payload.bytes() {
                let Some(nxt) = st.advance_byte(b) else {
                    return false;
                };
                st = nxt;
            }
            st.is_accepting()
        };
        assert!(accepts_schema(&schema, r#"{"val": "alpha"}"#));
        assert!(accepts_schema(&schema, r#"{"val": "beta"}"#));
        assert!(accepts_schema(&schema, r#"{"val": 99}"#));
        assert!(
            !accepts_schema(&schema, r#"{"val": "gamma"}"#),
            "enum constraint inside union must reject unlisted string"
        );
        assert!(
            !accepts_schema(&schema, r#"{"val": 99, "extra": 1}"#),
            "strict: true must propagate into union-containing object"
        );

        // 5. XML tool schema (`from_xml_tool_schema`) with bare-type union parameters
        let xml_val_schema =
            JsonSchema::from_json_str(r#"{"anyOf": [{"type": "number"}, {"type": "string"}]}"#)
                .expect("xml anyOf");
        let xml_id_schema =
            JsonSchema::from_json_str(r#"{"type": ["integer", "null"]}"#).expect("xml type arr");
        let xml_props = vec![
            ("value".to_string(), xml_val_schema),
            ("id".to_string(), xml_id_schema),
        ];
        let accepts_xml = |payload: &str| -> bool {
            let mut st = GrammarState::from_xml_tool_schema("set_metric", xml_props.clone());
            for b in payload.bytes() {
                let Some(nxt) = st.advance_byte(b) else {
                    return false;
                };
                st = nxt;
            }
            st.is_accepting()
        };
        assert!(accepts_xml(
            "<tool_call>\n<function=set_metric>\n<parameter=value>\n3.14\n</parameter>\n<parameter=id>\nnull\n</parameter>\n</function>\n</tool_call>"
        ));
        assert!(accepts_xml(
            "<tool_call>\n<function=set_metric>\n<parameter=value>\n\"fast\"\n</parameter>\n<parameter=id>\n42\n</parameter>\n</function>\n</tool_call>"
        ));
        assert!(!accepts_xml(
            "<tool_call>\n<function=set_metric>\n<parameter=value>\n{}\n</parameter>\n<parameter=id>\n42\n</parameter>\n</function>\n</tool_call>"
        ));

        // 6. Empty `anyOf`/`oneOf`/`type: []` must fail closed
        assert!(JsonSchema::from_json_str(r#"{"anyOf": []}"#).is_err());
        assert!(JsonSchema::from_json_str(r#"{"oneOf": []}"#).is_err());
        assert!(JsonSchema::from_json_str(r#"{"type": []}"#).is_err());

        // 7. Token-level CompiledGrammar + Jump-Forward + HTTP `parse_chat_request` E2E
        let vocab = test_vocab();
        let eos = (vocab.len() - 1) as u32;
        let union_schema =
            JsonSchema::from_json_str(r#"{"oneOf": [{"type": "integer"}, {"type": "null"}]}"#)
                .expect("oneOf");
        let mut cg = CompiledGrammar::new(
            GrammarState::from_json_schema(union_schema),
            vocab.clone(),
            vec![eos],
            32,
        );
        // At root of integer | null, neither `'n'` nor `'4'` is uniquely forced (no unsafe Jump-Forward)
        assert!(cg.forced_continuation().is_empty());
        let bs0 = cg.allow_bitset();
        assert!(bs0.is_allowed(b'4' as usize));
        assert!(bs0.is_allowed(b'-' as usize));
        assert!(bs0.is_allowed(b'n' as usize));
        assert!(!bs0.is_allowed(b'{' as usize));
        assert!(!bs0.is_allowed(eos as usize));
        // Entering `'n'` disambiguates to `null` -> Jump-Forward completes `"ull"` deterministically!
        assert!(cg.advance_token(b'n' as u32));
        let jf = cg.forced_continuation();
        let jf_bytes: Vec<u8> = jf
            .iter()
            .flat_map(|&id| vocab[id as usize].clone())
            .collect();
        assert_eq!(std::str::from_utf8(&jf_bytes).unwrap(), "ull");
        assert!(cg.is_accepting());
        assert!(cg.allow_bitset().is_allowed(eos as usize));
    }

    #[test]
    fn json_schema_local_ref_defs_pointer_red_to_green_817() {
        let accepts_schema = |s: &JsonSchema, payload: &str| -> bool {
            let mut st = GrammarState::from_json_schema(s.clone());
            for b in payload.bytes() {
                let Some(nxt) = st.advance_byte(b) else {
                    return false;
                };
                st = nxt;
            }
            st.is_accepting()
        };

        // 1. Real Red->Green #1: `#/$defs/Payload` inside OpenAI `response_format` (`strict: true`).
        // Before #817, `$ref` silently degraded to `AnyJsonObject`, wrongly accepting `{"wrong": 1}`!
        let rf_defs = r##"{
            "type": "json_schema",
            "json_schema": {
                "name": "payload_ref",
                "strict": true,
                "schema": {
                    "$defs": {
                        "Payload": {
                            "type": "object",
                            "properties": {
                                "ok": {"type": "boolean"}
                            },
                            "required": ["ok"]
                        }
                    },
                    "$ref": "#/$defs/Payload"
                }
            }
        }"##;
        let ResponseFormat::JsonSchema { schema, .. } =
            parse_response_format_str(rf_defs).expect("parse #/$defs/Payload response_format")
        else {
            panic!("expected JsonSchema");
        };
        assert!(
            accepts_schema(&schema, r#"{"ok": true}"#),
            "#/$defs/Payload must accept valid {{\"ok\": true}}"
        );
        assert!(
            !accepts_schema(&schema, r#"{"wrong": 1}"#),
            "#/$defs/Payload must NOT silently degrade to AnyJsonObject and accept {{\"wrong\": 1}}"
        );
        assert!(
            !accepts_schema(&schema, r#"{"ok": "yes"}"#),
            "#/$defs/Payload must reject wrong field type"
        );

        // 2. Array-index JSON Pointer (`#/$defs/result/oneOf/0`) + URI percent-decoding
        //    (`#/$defs/My%20Type`) + RFC 6901 `~0`/`~1` unescaping (`#/$defs/a~1b~0c`) + DAG reuse.
        let complex_ref = r##"{
            "$defs": {
                "result": {
                    "oneOf": [
                        {"type": "integer"},
                        {"type": "string", "enum": ["done", "fail"]}
                    ]
                },
                "My Type": {
                    "type": "string",
                    "enum": ["alpha", "beta"]
                },
                "a/b~c": {
                    "type": "boolean"
                }
            },
            "type": "object",
            "properties": {
                "code": {"$ref": "#/$defs/result/oneOf/0"},
                "status": {"$ref": "#/$defs/result/oneOf/1"},
                "kind1": {"$ref": "#/$defs/My%20Type"},
                "kind2": {"$ref": "#/$defs/My%20Type"},
                "flag": {"$ref": "#/$defs/a~1b~0c"}
            },
            "required": ["code", "status", "kind1", "kind2", "flag"],
            "additionalProperties": false
        }"##;
        let complex = JsonSchema::from_json_str(complex_ref).expect("parse complex $ref schema");
        assert!(accepts_schema(
            &complex,
            r#"{"code": 42, "status": "done", "kind1": "alpha", "kind2": "beta", "flag": true}"#
        ));
        assert!(
            !accepts_schema(
                &complex,
                r#"{"code": "42", "status": "done", "kind1": "alpha", "kind2": "beta", "flag": true}"#
            ),
            "array-indexed #/$defs/result/oneOf/0 must enforce integer"
        );
        assert!(
            !accepts_schema(
                &complex,
                r#"{"code": 42, "status": "done", "kind1": "gamma", "kind2": "beta", "flag": true}"#
            ),
            "URI-decoded #/$defs/My%20Type must enforce enum"
        );
        assert!(
            !accepts_schema(
                &complex,
                r#"{"code": 42, "status": "done", "kind1": "alpha", "kind2": "beta", "flag": 1}"#
            ),
            "RFC 6901 ~1/~0 unescaped #/$defs/a~1b~0c must enforce boolean"
        );

        // 3. Fail-closed errors (must return `Err`, NEVER silently degrade to `AnyJsonObject`):
        // 3a. Out-of-bounds array index
        let oob_arr = r##"{
            "$defs": {"result": {"oneOf": [{"type": "integer"}]}},
            "$ref": "#/$defs/result/oneOf/99"
        }"##;
        assert!(JsonSchema::from_json_str(oob_arr).is_err());

        // 3b. Leading-zero array index (`01`) is invalid per RFC 6901
        let leading_zero = r##"{
            "$defs": {"result": {"oneOf": [{"type": "integer"}, {"type": "string"}]}},
            "$ref": "#/$defs/result/oneOf/01"
        }"##;
        assert!(JsonSchema::from_json_str(leading_zero).is_err());

        // 3c. Missing definition
        let missing_def = r##"{"$defs": {}, "$ref": "#/$defs/DoesNotExist"}"##;
        assert!(JsonSchema::from_json_str(missing_def).is_err());

        // 3d. Direct & indirect cyclic `$ref` (including percent-encoded alias cycle)
        let direct_cycle = r##"{
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {"next": {"$ref": "#/$defs/Node"}},
                    "required": ["next"]
                }
            },
            "$ref": "#/$defs/Node"
        }"##;
        assert!(JsonSchema::from_json_str(direct_cycle).is_err());

        let indirect_cycle = r##"{
            "$defs": {
                "A": {"$ref": "#/$defs/B"},
                "B": {"$ref": "#/$defs/%41"}
            },
            "$ref": "#/$defs/A"
        }"##;
        assert!(JsonSchema::from_json_str(indirect_cycle).is_err());

        // 3e. Root self-reference `"#"`
        let root_cycle = r##"{"$ref": "#"}"##;
        assert!(JsonSchema::from_json_str(root_cycle).is_err());

        // 3f. External URI `$ref`
        let ext_uri = r##"{"$ref": "https://example.com/schema.json#/$defs/Foo"}"##;
        assert!(JsonSchema::from_json_str(ext_uri).is_err());

        // 3g. Malformed percent-encoding & invalid RFC 6901 `~2` escape
        let bad_pct = r##"{"$defs": {"x": {"type": "string"}}, "$ref": "#/$defs/%2"}"##;
        assert!(JsonSchema::from_json_str(bad_pct).is_err());
        let bad_tilde = r##"{"$defs": {"x": {"type": "string"}}, "$ref": "#/$defs/a~2b"}"##;
        assert!(JsonSchema::from_json_str(bad_tilde).is_err());

        // 3h. Non-string `$ref`
        let non_str_ref = r##"{"$ref": 123}"##;
        assert!(JsonSchema::from_json_str(non_str_ref).is_err());

        // 4. OpenAI HTTP Structured Output E2E (`parse_openai_generation_request`):
        //    valid local `$ref` compiles cleanly; unresolved / cyclic `$ref` rejects (HTTP 400).
        let ok_http = format!(
            r#"{{"model":"qwen4-35b-a3b","messages":[{{"role":"user","content":"hi"}}],"response_format":{rf_defs}}}"#
        );
        let parsed = crate::serving::parse_openai_generation_request(&ok_http, "qwen4-35b-a3b")
            .expect("valid $ref response_format must succeed");
        assert!(matches!(
            parsed.response_format,
            Some(ResponseFormat::JsonSchema { .. })
        ));

        let bad_http = r##"{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"bad","strict":true,"schema":{"$defs":{"A":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"}}}}"##;
        assert!(
            crate::serving::parse_openai_generation_request(bad_http, "qwen4-35b-a3b").is_err(),
            "cyclic $ref in HTTP response_format must fail closed (HTTP 400)"
        );
    }

    #[test]
    fn red_green_942_walk_forced_spec_drafts_multi_span_cursor_alignment() {
        // Multi-span JSON schema `{"a": integer, "b": boolean, "c": integer}` with strictly unique
        // forced tokens (`count_allowed() == 1`, satisfying `forced_token_unique_equivalence`, #952):
        // - Initial state: only `{"a": ` allowed -> forced!
        // - After `7`: `7`, `9`, or `, "b": ` allowed -> non-forced draft `, "b": `!
        // - After `t`: only `rue` allowed -> forced!
        // - After `true`: only `, "c": ` allowed -> forced!
        let mut vocab: Vec<Vec<u8>> = vec![
            b"7".to_vec(),
            b"9".to_vec(),
            b"t".to_vec(),
            b"f".to_vec(),
            b"}".to_vec(),
        ];
        let tok_7 = 0u32;
        let tok_9 = 1u32;
        let tok_t = 2u32;
        let tok_open_a = vocab.len() as u32;
        vocab.push(b"{\"a\": ".to_vec());
        let tok_comma_b = vocab.len() as u32;
        vocab.push(b", \"b\": ".to_vec());
        let tok_comma_c = vocab.len() as u32;
        vocab.push(b", \"c\": ".to_vec());
        let tok_rue = vocab.len() as u32;
        vocab.push(b"rue".to_vec());
        let eos = vocab.len() as u32;
        vocab.push(Vec::new());

        let schema = JsonSchema::from_json_str(
            r#"{
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "boolean"},
                    "c": {"type": "integer"}
                },
                "required": ["a", "b", "c"],
                "additionalProperties": false
            }"#,
        )
        .expect("schema");
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab);
        let rf = ResponseFormat::JsonSchema {
            name: "multi_span".to_string(),
            schema,
        };
        let mut cg = CompiledGrammar::from_response_format_shared(&rf, &shared, vec![eos], 64)
            .expect("compiled grammar");
        // Verify initial forced token satisfies `hUnique` (`count_allowed() == 1`).
        assert_eq!(cg.allow_bitset().unique_allowed_token(), Some(tok_open_a));

        // 1. Drafter predicts across multiple strictly-unique forced spans (`{"a": `, `rue`, `, "c": `):
        //    `walk_forced_spec_drafts` MUST align the draft cursor across EVERY matching forced
        //    span (`di += span.len()`) instead of halting at the first forced span!
        let drafts = vec![
            tok_open_a,
            tok_7,
            tok_comma_b,
            tok_t,
            tok_rue,
            tok_comma_c,
            tok_9,
        ];
        let plan = cg.walk_forced_spec_drafts(&drafts, 7);
        assert_eq!(plan.tokens, drafts);
        assert_eq!(
            plan.is_forced,
            vec![true, false, false, false, true, true, false],
            "forced spans MUST be flagged is_forced=true while free draft tokens stay false"
        );
        // Must NOT have mutated `cg` during read-only planning!
        assert!(!cg.is_accepting());
        assert_eq!(plan.count_non_forced_drafted(), 4);
        assert_eq!(plan.count_non_forced_accepted(7), 4);
        assert_eq!(plan.count_non_forced_accepted(4), 3);
        assert_eq!(plan.count_non_forced_accepted(1), 0);

        // 2. Mismatch fallback: when draft diverges at a forced span (`t` -> forced `[rue, ", \"c\": "]`,
        //    but drafter wrote `tok_9`), the forced span is still spliced (`is_forced = true`)
        //    and drafting halts cleanly at the boundary!
        let mismatch_at_forced = vec![
            tok_open_a,
            tok_7,
            tok_comma_b,
            tok_t,
            tok_9, // diverges from forced `[tok_rue, tok_comma_c]`
            tok_7, // MUST NOT be consumed after mismatch!
        ];
        let plan_mm = cg.walk_forced_spec_drafts(&mismatch_at_forced, 7);
        assert_eq!(
            plan_mm.tokens,
            vec![tok_open_a, tok_7, tok_comma_b, tok_t, tok_rue, tok_comma_c,]
        );
        assert_eq!(
            plan_mm.is_forced,
            vec![true, false, false, false, true, true],
            "forced span `[rue, \", \\\"c\\\": \"]` MUST still be spliced, and drafting MUST halt at mismatch boundary"
        );

        // 3. Empty drafts still splice the initial unique forced span (`{"a": `)!
        let plan_empty = cg.walk_forced_spec_drafts(&[], 7);
        assert_eq!(plan_empty.tokens, vec![tok_open_a]);
        assert_eq!(plan_empty.is_forced, vec![true]);
        assert_eq!(plan_empty.count_non_forced_accepted(1), 0);
    }

    #[test]
    fn string_body_fast_bitset_matches_bruteforce_0ulp_942() {
        let schema = JsonSchema::from_json_str(
            r#"{"type":"object","properties":{"city":{"type":"string"},"country":{"type":"string"}},"required":["city","country"],"additionalProperties":false}"#,
        )
        .unwrap();
        let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        vocab.push(b"Tokyo".to_vec());
        vocab.push(b"Tokyo\", \"country\": \"".to_vec());
        vocab.push(b"Tokyo\\nline".to_vec());
        vocab.push(b"Tokyo\\xbad".to_vec());
        vocab.push(b"Tokyo\nraw".to_vec());
        vocab.push(b"\", \"".to_vec());
        vocab.push(b"\"}\n".to_vec());
        vocab.push("東京".as_bytes().to_vec());
        vocab.push(Vec::new()); // special empty token
        let eos = vocab.len() as u32;
        vocab.push(Vec::new());

        let mut cg = CompiledGrammar::new(
            GrammarState::from_json_schema(schema),
            vocab.clone(),
            vec![eos],
            64,
        );
        // Advance into `"city": "` -> `Frame::StringBody { escaped: false }`
        for &b in b"{\"city\": \"" {
            assert!(cg.advance_token(b as u32));
        }
        assert!(cg.state().is_unescaped_string_body());

        let fast_bs = cg.allow_bitset().clone();
        let mut brute_bs = AllowBitset::new_empty(vocab.len());
        for (tid, bytes) in vocab.iter().enumerate() {
            if !bytes.is_empty() && cg.state().advance_bytes(bytes).is_some() {
                brute_bs.allow(tid);
            }
        }
        assert_eq!(
            fast_bs.as_u32_slice(),
            brute_bs.as_u32_slice(),
            "StringBody fast AllowBitset MUST be 100% bit-exact with brute-force scan"
        );
        // Verify persistent LRU cache hit via `allow_bitset_for_state`
        let st = cg.state().clone();
        let hits_before = cg.cache_hits;
        let cached_bs = cg.allow_bitset_for_state(&st, false).clone();
        assert_eq!(cg.cache_hits, hits_before + 1);
        assert_eq!(cached_bs.as_u32_slice(), brute_bs.as_u32_slice());
    }

    #[test]
    fn red_green_952_non_unique_forced_prefix_must_not_override_masked_argmax() {
        // Issue #952 exact Drift-Audit repro:
        // Both token 0 (`"{"`) and token 1 (`"{\"a\": "`) are valid prefixes of the unique forced
        // byte prefix `"{\"a\": "` -> `count_allowed() == 2`, `unique_allowed_token() == None`.
        // `forced_token_unique_equivalence`'s `hUnique` does NOT hold, so `walk_forced_spec_drafts`
        // MUST NOT force token 1 over token 0 (which has higher masked logit score 2.0 > 1.0)!
        let schema = JsonSchema::from_json_str(
            r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}"#,
        )
        .unwrap();
        let mut g = CompiledGrammar::new(
            GrammarState::from_json_schema(schema),
            vec![
                b"{".to_vec(),
                b"{\"a\": ".to_vec(),
                b"1".to_vec(),
                b"}".to_vec(),
                vec![],
            ],
            vec![4],
            8,
        );
        let mut scores = [2.0f32, 1.0, 9.0, 8.0, 7.0];
        let bs = g.allow_bitset();
        bs.apply_to_logits(&mut scores);
        assert_eq!(bs.count_allowed(), 2);
        assert_eq!(bs.unique_allowed_token(), None);
        assert_eq!(
            scores,
            [
                2.0,
                1.0,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY
            ]
        );
        let plan = g.walk_forced_spec_drafts(&[0], 1);
        assert_eq!(
            (plan.tokens, plan.is_forced),
            (vec![0], vec![false]),
            "when count_allowed() > 1, walk_forced_spec_drafts MUST NOT force longest token 1 over draft 0 (#952)"
        );
    }

    #[test]
    fn literal_second_byte_index_matches_bruteforce_0ulp_957() {
        // Exhaustive #957 CPU equivalence check across trailing-space string (`"`), integer (`-0..9`),
        // boolean (`t`/`f`), multi-byte literals, duplicate byte IDs, boundary-crossing tokens, and EOS.
        let schema = JsonSchema::from_json_str(
            r#"{
                "type": "object",
                "properties": {
                    "s": {"type": "string"},
                    "n": {"type": "integer"},
                    "b": {"type": "boolean"}
                },
                "required": ["s", "n", "b"],
                "additionalProperties": false
            }"#,
        )
        .unwrap();

        let mut vocab: Vec<Vec<u8>> = vec![
            b" ".to_vec(),
            b" ".to_vec(), // duplicate 1-byte ID for space!
            b" \"".to_vec(),
            b" \"Tokyo".to_vec(),
            b" \"Tokyo\", \"n\": ".to_vec(),
            b" \"bad\nctrl".to_vec(),
            b" 42".to_vec(),
            b" -7".to_vec(),
            b" -".to_vec(),
            b" true".to_vec(),
            b" false".to_vec(),
            b" t".to_vec(),
            b" xyz".to_vec(),
            b" \xff".to_vec(),
            b"{\"s\":".to_vec(),
            b"{\"s\": ".to_vec(),
            b"\", \"n\":".to_vec(),
            b", \"b\":".to_vec(),
            b"123".to_vec(),
            b"true".to_vec(),
            b"}".to_vec(),
            vec![], // control / empty
        ];
        // Add 256 ASCII/byte singletons + extra space-prefixed decoys
        for b in 0u8..=127u8 {
            vocab.push(vec![b]);
        }
        for i in 0u8..64u8 {
            vocab.push(vec![b' ', b'a' + (i % 26), b'0' + (i % 10)]);
        }
        let eos = vocab.len() as u32;
        vocab.push(Vec::new());

        let mut cg = CompiledGrammar::new(
            GrammarState::from_json_schema(schema),
            vocab.clone(),
            vec![eos],
            64,
        );
        let check_state_exact = |cg: &mut CompiledGrammar, label: &str| {
            let fast_bs = cg.allow_bitset().clone();
            let mut brute_bs = AllowBitset::new_empty(vocab.len());
            if cg.state().is_accepting() {
                brute_bs.allow(eos as usize);
            }
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && cg.state().advance_bytes(bytes).is_some() {
                    brute_bs.allow(tid);
                }
            }
            assert_eq!(
                fast_bs.as_u32_slice(),
                brute_bs.as_u32_slice(),
                "{label}: fast allow_bitset MUST match advance_bytes brute-force 0-ULP (#957)"
            );
            assert_eq!(
                cg.unique_allowed_token_in_state(cg.state(), cg.is_awaiting_control_opener()),
                brute_bs.unique_allowed_token(),
                "{label}: unique_allowed_token_in_state MUST match brute-force unique_allowed_token (#957)"
            );
        };

        // 1. Initial multi-byte literal `{"s": `
        check_state_exact(&mut cg, "init_literal");
        // 2. Trailing-space literal before string (`"`)
        assert!(cg.advance_token(14)); // `{"s":`
        check_state_exact(&mut cg, "trailing_space_before_string");
        // 3. Advance into string, close quote, reach trailing-space before integer (`-0..9`)
        assert!(cg.advance_token(3)); // ` "Tokyo`
        assert!(cg.advance_token(16)); // `", "n":`
        check_state_exact(&mut cg, "trailing_space_before_int");
        // 4. Advance integer, reach trailing-space before boolean (`t`/`f`)
        assert!(cg.advance_token(6)); // ` 42`
        assert!(cg.advance_token(17)); // `, "b":`
        check_state_exact(&mut cg, "trailing_space_before_bool");
        // 5. Advance boolean, close object, check accepting EOS state
        assert!(cg.advance_token(9)); // ` true`
        check_state_exact(&mut cg, "before_close_brace");
        assert!(cg.advance_token(20)); // `}`
        check_state_exact(&mut cg, "accepting_eos");
    }

    #[test]
    fn string_body_post_quote_suffix_grouping_0ulp_968() {
        // Exhaustive #968 equivalence test covering:
        // - quote followed by multiple delimiters (`", "`, `"}`, `"]`, `", \"b\": 1`)
        // - double/triple escapes (`\\"`, `\\\\"`, `\\\"`), invalid escape (`\\x`), trailing single `\`
        // - split UTF-8 multi-byte sequences (`東京`, raw lead/continuation bytes `0xE6`, `0x9D`, `0xB1`)
        // - duplicate token IDs with identical bytes (`count_allowed` and `hUnique` ID-exact)
        // - identical post-quote suffix evaluated under distinct parent states (mid-object, last-field, array)
        // - empty control tokens, EOS, `escaped=true` start state, and `Union`
        let schema = JsonSchema::from_json_str(
            r#"{
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                    "b": {"type": "array", "items": {"type": "string"}},
                    "c": {"type": "string"}
                },
                "required": ["a", "b", "c"],
                "additionalProperties": false
            }"#,
        )
        .unwrap();

        let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        let extras: &[&[u8]] = &[
            b"Tokyo",
            b"Tokyo", // duplicate plain ID
            b"Tokyo\"",
            b"Paris\"",
            b"Tokyo\", ",
            b"Osaka\", ", // same suffix `, ` different prefix
            b"Tokyo\", \"b\": [",
            b"Osaka\", \"b\": [", // same suffix `, "b": [`
            b"Tokyo\", \"c\": \"",
            b"Tokyo\"}",
            b"Paris\"}",
            b"Tokyo\"]",
            b"Tokyo\"], \"c\": \"",
            b"foo\\\"bar",            // valid escaped quote staying in string
            b"foo\\\\\"bar",          // escaped backslash THEN closing quote (suffix `bar`)
            b"foo\\\\\", ",           // escaped backslash THEN closing quote + `, `
            b"foo\\\\\\\"",           // escaped backslash + escaped quote (stays in string)
            b"foo\\", // trailing single backslash (stays in string, ends escaped=true)
            b"bar\\", // second trailing single backslash
            b"foo\\n\\t\\/\\b\\f\\r", // all valid JSON escapes staying in string
            b"foo\\xbad", // invalid escape before close
            b"foo\\x\", ", // invalid escape before quote MUST stay rejected
            b"foo\nbar", // raw control char < 0x20
            b"foo\x1f\", ", // control char before quote MUST stay rejected
            "東京".as_bytes(),
            "東京\", ".as_bytes(),
            "東京\"}".as_bytes(),
            &[0xE6, 0x9D],             // split UTF-8 lead bytes
            &[0xB1, b'"', b',', b' '], // split UTF-8 continuation + close + `, `
            b"",                       // empty special token
        ];
        for e in extras {
            vocab.push(e.to_vec());
        }
        let eos = vocab.len() as u32;
        vocab.push(Vec::new());
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());
        assert!(shared.string_body_close_index_bytes() < 1024 * 1024);

        let verify_state_all_modes = |st: &GrammarState, label: &str| {
            let mut brute = AllowBitset::new_empty(vocab.len());
            if st.is_accepting() {
                brute.allow(eos as usize);
            }
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && st.advance_bytes(bytes).is_some() {
                    brute.allow(tid);
                }
            }
            for mode in 0u8..=2u8 {
                let mut cg = CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![eos], 16);
                cg.set_string_body_mode_968(mode);
                let got = cg.allow_bitset_for_state(st, false).clone();
                assert_eq!(
                    got.as_u32_slice(),
                    brute.as_u32_slice(),
                    "{label} mode={mode}: bitset mismatch vs brute-force (#968)"
                );
                assert_eq!(
                    got.count_allowed(),
                    brute.count_allowed(),
                    "{label} mode={mode}: count_allowed mismatch (#968)"
                );
                assert_eq!(
                    cg.unique_allowed_token_in_state(st, false),
                    brute.unique_allowed_token(),
                    "{label} mode={mode}: unique_allowed_token mismatch (#968)"
                );
            }
        };

        // 1. Mid-object string (`"a": "` -> parent expects `, "b": `)
        let st_a = GrammarState::from_json_schema(schema.clone())
            .advance_bytes(b"{\"a\": \"")
            .unwrap();
        assert!(st_a.is_unescaped_string_body());
        verify_state_all_modes(&st_a, "mid_object_string_a");

        // 2. Escaped string body (`"a": "foo\` -> `escaped=true`, must NOT take unescaped path)
        let st_a_esc = st_a.advance_bytes(b"foo\\").unwrap();
        assert!(!st_a_esc.is_unescaped_string_body());
        verify_state_all_modes(&st_a_esc, "escaped_string_a");

        // 3. Array element string (`"b": ["` -> parent expects `, ` or `]`)
        let st_arr = st_a.advance_bytes(b"x\", \"b\": [\"").unwrap();
        assert!(st_arr.is_unescaped_string_body());
        verify_state_all_modes(&st_arr, "array_item_string_b");

        // 4. Final object string (`"c": "` -> parent expects `}`)
        let st_c = st_arr.advance_bytes(b"y\"], \"c\": \"").unwrap();
        assert!(st_c.is_unescaped_string_body());
        verify_state_all_modes(&st_c, "final_object_string_c");

        // 5. Union containing string branch (must stay untouched by unescaped StringBody fast path)
        let union_schema =
            JsonSchema::from_json_str(r#"{"anyOf":[{"type":"string"},{"type":"integer"}]}"#)
                .unwrap();
        let st_u = GrammarState::from_json_schema(union_schema);
        assert!(!st_u.is_unescaped_string_body());
        verify_state_all_modes(&st_u, "union_root");
    }

    #[test]
    fn string_body_escaped_strip_grouping_0ulp_986() {
        let vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),               // 0: empty (must be rejected!)
            b"\"".to_vec(),             // 1: escaped quote -> StayInString (NOT close!)
            b"\\".to_vec(),             // 2: escaped backslash -> StayInString
            b"/".to_vec(),              // 3: escaped slash -> StayInString
            b"b".to_vec(),              // 4: \b
            b"f".to_vec(),              // 5: \f
            b"n".to_vec(),              // 6: \n
            b"r".to_vec(),              // 7: \r
            b"t".to_vec(),              // 8: \t
            b"u".to_vec(),              // 9: unsupported \u -> invalid
            b"u0041".to_vec(),          // 10: unsupported \u0041 -> invalid
            b"x".to_vec(),              // 11: invalid escape
            b"\"\"".to_vec(),           // 12: escaped quote + closing quote -> empty close
            b"\\\"".to_vec(),           // 13: escaped backslash + closing quote -> empty close
            b"n\"".to_vec(),            // 14: \n + closing quote -> empty close
            b"n\", \"".to_vec(),        // 15: \n + close + `, "`
            b"t\", \"".to_vec(),        // 16: \t + close + `, "` (same suffix as 15!)
            b"\"\", \"".to_vec(),       // 17: \" + close + `, "` (same suffix as 15!)
            b"\\\", \"".to_vec(),       // 18: \\ + close + `, "` (same suffix as 15!)
            b"n\"}".to_vec(),           // 19: \n + close + `}`
            b"r\"}".to_vec(),           // 20: \r + close + `}` (duplicate suffix)
            b"n\"], \"".to_vec(),       // 21: \n + close + `], "`
            b"n\\".to_vec(),            // 22: \n + trailing backslash (StayInString, escaped=true)
            b"n\\\\".to_vec(),          // 23: \n + double backslash (StayInString, escaped=false)
            b"n\\n\"".to_vec(),         // 24: \n + \n + close -> empty close
            b"n\\u0041\"".to_vec(),     // 25: \n + invalid \u -> InvalidPreClose
            b"n\x01\"".to_vec(),        // 26: \n + ctrl byte -> InvalidPreClose
            b"n\"bad".to_vec(),         // 27: \n + close + invalid parent suffix
            b"n\", \"b\": \"".to_vec(), // 28: \n + close + next key
            b"n".to_vec(),              // 29: duplicate byte string for `n` (distinct ID)
            vec![b'n', 0xE3, 0x81],     // 30: \n + partial UTF-8 bytes (>= 0x20)
        ];
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());
        assert!(shared.string_body_escaped_index_bytes() < 128 * 1024);
        assert!(shared.string_body_escaped_close_group_count() >= 4);

        let schema = JsonSchema::from_json_str(
            r#"{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"array","items":{"type":"string"}},"c":{"type":"string"}},"required":["a","b","c"]}"#,
        )
        .unwrap();

        let verify_escaped = |st: &GrammarState, label: &str| {
            assert!(st.is_escaped_string_body(), "{label} must be escaped");
            let mut ref_mask = AllowBitset::new_empty(vocab.len());
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && st.can_accept_bytes(bytes) {
                    ref_mask.allow(tid);
                }
            }
            for enabled in [false, true] {
                let mut cg = CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![0], 32);
                cg.set_string_body_escaped_986(enabled);
                let got = cg.allow_bitset_for_state(st, false).clone();
                assert_eq!(
                    got.as_u32_slice(),
                    ref_mask.as_u32_slice(),
                    "{label} enabled={enabled} bitset mismatch"
                );
                assert_eq!(got.count_allowed(), ref_mask.count_allowed());
                assert_eq!(cg.unique_allowed_token_in_state(st, false), None);
            }
        };

        let st_a_esc = GrammarState::from_json_schema(schema)
            .advance_bytes(b"{\"a\": \"foo\\")
            .unwrap();
        verify_escaped(&st_a_esc, "mid_obj_a_escaped");

        let st_arr_esc = st_a_esc.advance_bytes(b"n\", \"b\": [\"bar\\").unwrap();
        verify_escaped(&st_arr_esc, "array_item_b_escaped");

        let st_c_esc = st_arr_esc.advance_bytes(b"t\"], \"c\": \"baz\\").unwrap();
        verify_escaped(&st_c_esc, "final_obj_c_escaped");

        // Verify #952 forced unique-token invariant when only 1 token matches in escaped=true
        let tiny_vocab = vec![b"x".to_vec(), b"n".to_vec()];
        let tiny_shared = SharedGrammarVocab::from_vocab_bytes(tiny_vocab);
        let cg_tiny = CompiledGrammar::with_shared_vocab(st_a_esc.clone(), &tiny_shared, vec![], 8);
        assert_eq!(
            cg_tiny.unique_allowed_token_in_state(&st_a_esc, false),
            Some(1)
        );
    }

    #[test]
    fn union_all_string_body_fast_mask_0ulp_988() {
        let vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),                       // 0: empty
            b"a".to_vec(),                      // 1: safe ASCII
            b"Street ".to_vec(),                // 2: safe multi-byte
            b"\\n".to_vec(),                    // 3: valid escape stay-in-string
            b"\\".to_vec(),                     // 4: trailing backslash stay-in-string
            b"\\u0041".to_vec(),                // 5: invalid escape
            b"\x07".to_vec(),                   // 6: invalid ctrl byte
            b"\"".to_vec(),                     // 7: bare closing quote
            b"foo\"".to_vec(),                  // 8: text + closing quote
            b"\", \"".to_vec(),                 // 9: close + `, "` (valid for all branches!)
            b"\", \"zip".to_vec(),              // 10: close + partial key branch 0
            b"\", \"zip\": \"".to_vec(),        // 11: close + full key branch 0
            b"\", \"country".to_vec(),          // 12: close + partial key branch 1 ONLY
            b"\", \"country\": \"".to_vec(),    // 13: close + full key branch 1 ONLY
            b"\", \"customs\": \"".to_vec(),    // 14: close + full key branch 3 ONLY
            b"\", \"region7\": \"".to_vec(),    // 15: close + full key branch 7 ONLY
            b"\", \"invalid\": \"".to_vec(),    // 16: close + key matching NO branch
            b"\"}".to_vec(), // 17: close + `}` (valid only when no more required keys)
            b"bar\", \"country\": \"".to_vec(), // 18: duplicate suffix of tid 13
            b"123".to_vec(), // 19: digits (for mixed string|integer control)
            b"null".to_vec(), // 20: null (for mixed string|null control)
        ];
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());

        let verify_union = |st: &GrammarState, expect_fast: bool, label: &str| {
            assert_eq!(
                st.is_union_all_unescaped_string_body(),
                expect_fast,
                "{label}: is_union_all_unescaped_string_body mismatch"
            );
            assert!(
                !st.is_unescaped_string_body(),
                "{label}: single-branch predicate must stay untouched for Union"
            );
            let mut ref_mask = AllowBitset::new_empty(vocab.len());
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && st.advance_bytes(bytes).is_some() {
                    ref_mask.allow(tid);
                }
            }
            for mode in [0u8, 1, 2] {
                let mut cg = CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![0], 32);
                cg.set_union_string_body_mode_988(mode);
                let got = cg.allow_bitset_for_state(st, false).clone();
                assert_eq!(
                    got.as_u32_slice(),
                    ref_mask.as_u32_slice(),
                    "{label} mode={mode} bitset mismatch"
                );
                assert_eq!(got.count_allowed(), ref_mask.count_allowed());
                assert_eq!(cg.unique_allowed_token_in_state(st, false), None);
            }
        };

        // 1. 2-branch anyOf sharing first string key "address", diverging on "zip" vs "country"
        let s2 = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"address":{"type":"string"},"zip":{"type":"string"}},"required":["address","zip"],"additionalProperties":false},
                {"type":"object","properties":{"address":{"type":"string"},"country":{"type":"string"}},"required":["address","country"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st2 = GrammarState::from_json_schema(s2)
            .advance_bytes(b"{\"address\": \"123 Main ")
            .unwrap();
        verify_union(&st2, true, "union_2branch");
        // Verify branch-1-only key (`", "country": "`) is allowed (no branch-0-only drop bug!)
        assert!(st2.advance_bytes(&vocab[13]).is_some());
        assert!(st2.advance_bytes(&vocab[16]).is_none());

        // 2. 4-branch and 8-branch anyOf
        let make_n_branch = |n: usize| {
            let branches: Vec<String> = (0..n)
                .map(|i| {
                    let k = match i {
                        0 => "zip".to_string(),
                        1 => "country".to_string(),
                        3 => "customs".to_string(),
                        7 => "region7".to_string(),
                        _ => format!("k{i}"),
                    };
                    format!(
                        r#"{{"type":"object","properties":{{"address":{{"type":"string"}},"{k}":{{"type":"string"}}}},"required":["address","{k}"],"additionalProperties":false}}"#
                    )
                })
                .collect();
            JsonSchema::from_json_str(&format!(r#"{{"anyOf":[{}]}}"#, branches.join(","))).unwrap()
        };
        let st4 = GrammarState::from_json_schema(make_n_branch(4))
            .advance_bytes(b"{\"address\": \"")
            .unwrap();
        verify_union(&st4, true, "union_4branch");
        let st8 = GrammarState::from_json_schema(make_n_branch(8))
            .advance_bytes(b"{\"address\": \"")
            .unwrap();
        verify_union(&st8, true, "union_8branch");

        // 3. Collapse-to-single-parent union: two real `anyOf` branches with distinct `ObjectFields`
        // schemas (`a: string` vs `a: string|integer`) remain a 2-branch `Union` while inside `"a"`,
        // then BOTH normalize to the exact same single `[Literal("}")]` parent upon closing `"`!
        let s_collapse = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false},
                {"type":"object","properties":{"a":{"anyOf":[{"type":"string"},{"type":"integer"}]}},"required":["a"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_collapse = GrammarState::from_json_schema(s_collapse)
            .advance_bytes(b"{\"a\": \"")
            .unwrap();
        assert!(matches!(
            st_collapse.stack.as_slice(),
            [Frame::Union(bs)] if bs.len() == 2
        ));
        assert!(!matches!(
            st_collapse.advance_byte(b'"').unwrap().stack.as_slice(),
            [Frame::Union(_)]
        ));
        verify_union(&st_collapse, true, "union_collapse_to_single_parent");

        // Also check close-brace-or-continue union (`}` vs `, "zip": `)
        let s_close_or_cont = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"address":{"type":"string"}},"required":["address"],"additionalProperties":false},
                {"type":"object","properties":{"address":{"type":"string"},"zip":{"type":"string"}},"required":["address","zip"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_close_brace = GrammarState::from_json_schema(s_close_or_cont)
            .advance_bytes(b"{\"address\": \"")
            .unwrap();
        verify_union(&st_close_brace, true, "union_close_or_continue");

        // 4. Alternating distinct-parent Union states in the SAME CompiledGrammar LRU cache
        let mut cg_lru = CompiledGrammar::with_shared_vocab(st2.clone(), &shared, vec![0], 16);
        let m2_first = cg_lru.allow_bitset_for_state(&st2, false).clone();
        let m4_first = cg_lru.allow_bitset_for_state(&st4, false).clone();
        let m8_first = cg_lru.allow_bitset_for_state(&st8, false).clone();
        let m2_again = cg_lru.allow_bitset_for_state(&st2, false).clone();
        let m4_again = cg_lru.allow_bitset_for_state(&st4, false).clone();
        assert_eq!(m2_first.as_u32_slice(), m2_again.as_u32_slice());
        assert_eq!(m4_first.as_u32_slice(), m4_again.as_u32_slice());
        assert_ne!(m2_first.as_u32_slice(), m4_first.as_u32_slice());
        assert_ne!(m4_first.as_u32_slice(), m8_first.as_u32_slice());

        // 5. Mixed-type controls MUST NOT enter union-all-StringBody fast path
        let s_mixed =
            JsonSchema::from_json_str(r#"{"anyOf":[{"type":"string"},{"type":"integer"}]}"#)
                .unwrap();
        let st_mixed = GrammarState::from_json_schema(s_mixed);
        verify_union(&st_mixed, false, "mixed_string_or_int");
        let st_esc_union = st2.advance_byte(b'\\').unwrap();
        assert!(
            !st_esc_union.is_union_all_unescaped_string_body(),
            "escaped=true union must NOT enter #988 unescaped fast path"
        );
    }

    #[test]
    fn union_shared_one_byte_literal_fast_mask_0ulp_1002() {
        let vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),                            // 0: empty
            b" ".to_vec(),                           // 1: bare space
            b" ".to_vec(),                           // 2: duplicate bare space ID (must preserve!)
            b" \"".to_vec(),                         // 3: space + quote
            b" \"123 Main".to_vec(),                 // 4: space + quote + string body
            b" \"a\", \"zip\": \"1\"".to_vec(),      // 5: branch 0 only
            b" \"a\", \"country\": \"JP\"".to_vec(), // 6: branch 1 only
            b" \"a\", \"region7\": \"X\"".to_vec(),  // 7: branch 7 only
            b" \"a\", \"bad\": \"X\"".to_vec(),      // 8: invalid key
            b" 42".to_vec(),                         // 9: integer branch
            b" null".to_vec(),                       // 10: null branch
            b" true".to_vec(),                       // 11: bool branch
            b" false".to_vec(),                      // 12: bool branch
            b" trull".to_vec(),                      // 13: cross-branch hop trap (`t` vs `null`)
            b" \"bad\x07\"".to_vec(),                // 14: invalid ctrl byte after quote
            b"\"".to_vec(),                          // 15: wrong first byte
            b"a".to_vec(),                           // 16: wrong first byte
            b" \"a\"}".to_vec(),                     // 17: close-brace after string
        ];
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());

        let verify_lit_union = |st: &GrammarState, expect_b0: Option<u8>, label: &str| {
            assert_eq!(
                st.union_shared_one_byte_literal(),
                expect_b0,
                "{label}: union_shared_one_byte_literal mismatch"
            );
            let mut ref_mask = AllowBitset::new_empty(vocab.len());
            let mut ref_unique: Option<u32> = None;
            let mut ref_multi = false;
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && st.advance_bytes(bytes).is_some() {
                    ref_mask.allow(tid);
                    if ref_unique.is_some() {
                        ref_multi = true;
                    } else {
                        ref_unique = Some(tid as u32);
                    }
                }
            }
            let want_unique = if ref_multi { None } else { ref_unique };
            for mode in [0u8, 1, 2] {
                let mut cg = CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![0], 32);
                cg.set_union_one_byte_literal_mode_1002(mode);
                let got = cg.allow_bitset_for_state(st, false).clone();
                assert_eq!(
                    got.as_u32_slice(),
                    ref_mask.as_u32_slice(),
                    "{label} mode={mode} bitset mismatch"
                );
                assert_eq!(got.count_allowed(), ref_mask.count_allowed());
                assert_eq!(
                    cg.unique_allowed_token_in_state(st, false),
                    want_unique,
                    "{label} mode={mode} hUnique mismatch"
                );
            }
        };

        // 1. 2-branch, 4-branch, 8-branch shipping anyOf paused right after `{"address":`
        let make_n_branch = |n: usize| {
            let branches: Vec<String> = (0..n)
                .map(|i| {
                    let k = match i {
                        0 => "zip".to_string(),
                        1 => "country".to_string(),
                        7 => "region7".to_string(),
                        _ => format!("k{i}"),
                    };
                    format!(
                        r#"{{"type":"object","properties":{{"address":{{"type":"string"}},"{k}":{{"type":"string"}}}},"required":["address","{k}"],"additionalProperties":false}}"#
                    )
                })
                .collect();
            JsonSchema::from_json_str(&format!(r#"{{"anyOf":[{}]}}"#, branches.join(","))).unwrap()
        };
        for (n, label) in [(2, "2branch"), (4, "4branch"), (8, "8branch")] {
            let st = GrammarState::from_json_schema(make_n_branch(n))
                .advance_bytes(b"{\"address\":")
                .unwrap();
            verify_lit_union(&st, Some(b' '), label);
        }

        // 2. Divergent value types after shared `: ` (`string` vs `integer` vs `null` vs `boolean`)
        let s_types = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"v":{"type":"string"},"a":{"type":"integer"}},"required":["v","a"],"additionalProperties":false},
                {"type":"object","properties":{"v":{"type":"integer"},"b":{"type":"integer"}},"required":["v","b"],"additionalProperties":false},
                {"type":"object","properties":{"v":{"type":"null"},"c":{"type":"integer"}},"required":["v","c"],"additionalProperties":false},
                {"type":"object","properties":{"v":{"type":"boolean"},"d":{"type":"integer"}},"required":["v","d"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_types = GrammarState::from_json_schema(s_types)
            .advance_bytes(b"{\"v\":")
            .unwrap();
        verify_lit_union(&st_types, Some(b' '), "mixed_post_types");

        // 3. Collapse-to-single-parent after consuming shared `b' '`
        let s_collapse = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false},
                {"type":"object","properties":{"a":{"anyOf":[{"type":"string"},{"type":"integer"}]}},"required":["a"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_col = GrammarState::from_json_schema(s_collapse)
            .advance_bytes(b"{\"a\":")
            .unwrap();
        verify_lit_union(&st_col, Some(b' '), "collapse_after_space");

        // 4. Strictly unique allowed token (`hUnique == Some(1)`) when only 1 token ID matches
        let vocab_uniq: Vec<Vec<u8>> = vec![b"".to_vec(), b" ".to_vec(), b"x".to_vec()];
        let shared_uniq = SharedGrammarVocab::from_vocab_bytes(vocab_uniq);
        let st2 = GrammarState::from_json_schema(make_n_branch(2))
            .advance_bytes(b"{\"address\":")
            .unwrap();
        for mode in [0u8, 1, 2] {
            let mut cg = CompiledGrammar::with_shared_vocab(st2.clone(), &shared_uniq, vec![0], 16);
            cg.set_union_one_byte_literal_mode_1002(mode);
            assert_eq!(cg.unique_allowed_token_in_state(&st2, false), Some(1));
        }

        // 5. Non-trigger controls: rem.len() > 1 (`{"address"`), different key names (`{"`)
        let st_rem2 = GrammarState::from_json_schema(make_n_branch(2))
            .advance_bytes(b"{\"address\"")
            .unwrap();
        verify_lit_union(&st_rem2, None, "rem_len_2_control");
        let s_diff_key = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"alpha":{"type":"string"}},"required":["alpha"],"additionalProperties":false},
                {"type":"object","properties":{"beta":{"type":"string"}},"required":["beta"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_diff = GrammarState::from_json_schema(s_diff_key)
            .advance_bytes(b"{\"")
            .unwrap();
        verify_lit_union(&st_diff, None, "diff_first_byte_control");
    }

    #[test]
    fn any_json_obj_relative_depth_fast_mask_0ulp_987() {
        let vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),               // 0: empty (must be rejected)
            b"a".to_vec(),              // 1: plain ASCII
            b"\"".to_vec(),             // 2: quote toggling in_str
            b"\\".to_vec(),             // 3: backslash
            b"\\\\".to_vec(),           // 4: double backslash
            b"\\\\\"".to_vec(),         // 5: double backslash + quote (leaves string!)
            b"\\\"}".to_vec(),          // 6: escaped quote + `}` (stays in string if in_str)
            b"{".to_vec(),              // 7: open brace (+1)
            b"}".to_vec(),              // 8: close brace on LAST byte (always allowed for d>=1!)
            b"{}".to_vec(),             // 9: balanced +1/-1 (rel_depth=0)
            b"}}".to_vec(), // 10: -1 before last byte (rejected at root d=1, allowed d>=2!)
            b"}]".to_vec(), // 11: close obj + close array (allowed at arr d=1 & root d>=2, rejected at root d=1!)
            b"}, ".to_vec(), // 12: close obj + `, ` (allowed at arr d=1 & root d>=2, rejected at root d=1!)
            b"}, {".to_vec(), // 13: close obj + next array item
            b"\"}".to_vec(), // 14: close str + close obj on LAST byte (always allowed from in_str!)
            b"\"}]".to_vec(), // 15: close str + close obj + `]` (recheck from in_str!)
            b"\"\x01".to_vec(), // 16: close str + ctrl byte (valid outside str, invalid if starts outside str!)
            b"\x01".to_vec(), // 17: ctrl byte (allowed out_of_str & in_str_esc, rejected in_str_unesc!)
            b"\n".to_vec(), // 18: newline (allowed out_of_str & in_str_esc, rejected in_str_unesc!)
            b"\"}\x01".to_vec(), // 19: quote + `}` + ctrl byte
            b"}\"".to_vec(), // 20: close obj + quote (recheck!)
            b"}\"\x01".to_vec(), // 21: close obj + quote + ctrl byte (invalid at d>=2, rejected at root d=1!)
            b"n\"}".to_vec(),    // 22: escaped byte + close str + close obj on LAST byte
            b"n\"}]".to_vec(), // 23: escaped byte + close str + close obj + `]` (recheck from esc!)
            b"\"{\"a\": 1}\"".to_vec(), // 24: braces inside string literal
            vec![0xE3, 0x81],  // 25: split UTF-8 bytes (>= 0x20)
        ];
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());
        assert!(shared.any_json_obj_index_bytes() < 256 * 1024);

        let verify_state = |st: &GrammarState, expect_mode: Option<usize>, label: &str| {
            assert_eq!(st.any_json_obj_mode(), expect_mode, "{label} mode mismatch");
            let mut ref_mask = AllowBitset::new_empty(vocab.len());
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && st.advance_bytes(bytes).is_some() {
                    ref_mask.allow(tid);
                }
            }
            for enabled in [false, true] {
                let mut cg = CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![0], 32);
                cg.set_any_json_obj_fast_987(enabled);
                let got = cg.allow_bitset_for_state(st, false).clone();
                assert_eq!(
                    got.as_u32_slice(),
                    ref_mask.as_u32_slice(),
                    "{label} enabled={enabled} bitset mismatch"
                );
                assert_eq!(got.count_allowed(), ref_mask.count_allowed());
                assert_eq!(cg.unique_allowed_token_in_state(st, false), None);
            }
        };

        // 1. Top-level AnyJsonObject at depths 1, 2, 3, 8 across all 3 modes
        let root = GrammarState::from_json_schema(JsonSchema::AnyJsonObject);
        verify_state(&root.advance_bytes(b"{").unwrap(), Some(0), "root_d1_out");
        verify_state(
            &root.advance_bytes(b"{\"k\": \"").unwrap(),
            Some(1),
            "root_d1_str",
        );
        verify_state(
            &root.advance_bytes(b"{\"k\": \"\\").unwrap(),
            Some(2),
            "root_d1_esc",
        );
        verify_state(
            &root.advance_bytes(b"{\"a\":{").unwrap(),
            Some(0),
            "root_d2_out",
        );
        verify_state(
            &root.advance_bytes(b"{\"a\":{\"k\":\"").unwrap(),
            Some(1),
            "root_d2_str",
        );
        verify_state(
            &root.advance_bytes(b"{\"a\":{\"k\":\"\\").unwrap(),
            Some(2),
            "root_d2_esc",
        );
        verify_state(
            &root.advance_bytes(b"{\"a\":{\"b\":{").unwrap(),
            Some(0),
            "root_d3_out",
        );
        verify_state(
            &root
                .advance_bytes(b"{\"1\":{\"2\":{\"3\":{\"4\":{\"5\":{\"6\":{\"7\":{")
                .unwrap(),
            Some(0),
            "root_d8_out",
        );

        // 2. AnyJsonObject inside an array (`[{...}]`) where `}]` and `}, {` are valid at depth=1!
        let arr_schema =
            JsonSchema::from_json_str(r#"{"type":"array","items":{"type":"object"}}"#).unwrap();
        let arr = GrammarState::from_json_schema(arr_schema);
        let arr_d1 = arr.advance_bytes(b"[{").unwrap();
        let arr_d2 = arr.advance_bytes(b"[{\"x\":{").unwrap();
        verify_state(&arr_d1, Some(0), "arr_d1_out");
        verify_state(
            &arr_d1.advance_bytes(b"\"a\": \"").unwrap(),
            Some(1),
            "arr_d1_str",
        );
        verify_state(
            &arr_d1.advance_bytes(b"\"a\": \"\\").unwrap(),
            Some(2),
            "arr_d1_esc",
        );
        verify_state(&arr_d2, Some(0), "arr_d2_out");
        // Confirm `}]` (tid 11) is allowed in arr_d1 and rejected in root_d1
        let root_d1 = root.advance_bytes(b"{").unwrap();
        assert!(arr_d1.advance_bytes(&vocab[11]).is_some());
        assert!(root_d1.advance_bytes(&vocab[11]).is_none());

        // 3. Non-strict object (`additionalProperties: true`) entering AnyJsonObj
        let ns_schema = JsonSchema::from_json_str(
            r#"{"type":"object","properties":{"id":{"type":"string"}},"required":["id"],"additionalProperties":true}"#,
        )
        .unwrap();
        let ns_st = GrammarState::from_json_schema(ns_schema)
            .advance_bytes(b"{\"id\": \"x\",")
            .unwrap();
        verify_state(&ns_st, Some(0), "nonstrict_extra_d1_out");

        // 4. Tiny vocab #952 unique_allowed_token_in_state invariant
        let tiny_vocab = vec![b"\x01".to_vec(), b"a".to_vec()];
        let tiny_shared = SharedGrammarVocab::from_vocab_bytes(tiny_vocab);
        let st_d1_str = root.advance_bytes(b"{\"k\": \"").unwrap();
        let cg_tiny =
            CompiledGrammar::with_shared_vocab(st_d1_str.clone(), &tiny_shared, vec![], 8);
        assert_eq!(
            cg_tiny.unique_allowed_token_in_state(&st_d1_str, false),
            Some(1)
        );
    }

    #[test]
    fn union_shared_multi_byte_literal_fast_mask_0ulp_1018() {
        let mut vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),                  // 0: EOS / empty (must be rejected unless accepting)
            b"\"".to_vec(),                // 1: len-1 quote
            b"\"".to_vec(),                // 2: duplicate len-1 quote (must preserve both!)
            b"\"a".to_vec(),               // 3: short prefix len-2
            b"\"addr".to_vec(),            // 4: short prefix
            b"\"addr".to_vec(),            // 5: duplicate short prefix
            b"\"address\"".to_vec(),       // 6: short prefix up to closing quote
            b"\"address\": ".to_vec(),     // 7: exact match from `{`
            b"\"address\": \"".to_vec(),   // 8: crossing into string
            b"\"address\": \"1".to_vec(),  // 9: crossing into string + digit
            b"\"address\": 1".to_vec(),    // 10: crossing into integer
            b"\"address\": 1\"".to_vec(), // 11: cross-branch trap (int digit + string quote -> MUST reject!)
            b"\"address\": null".to_vec(), // 12: crossing into null
            b"\"address\": true".to_vec(), // 13: crossing into bool
            b"\"address\": [".to_vec(),   // 14: crossing into disallowed `[`
            b"\"addresX".to_vec(),        // 15: mismatch at byte 7
            b"\"x".to_vec(),              // 16: mismatch at byte 1
            b"a".to_vec(),                // 17: len-1 `a`
            b"ad".to_vec(),               // 18: prefix from `{"`
            b"address".to_vec(),          // 19: prefix from `{"`
            b"address\": ".to_vec(),      // 20: exact match from `{"`
            b"address\": \"".to_vec(),    // 21: crossing from `{"`
            b"address\": 42".to_vec(),    // 22: crossing int from `{"`
            b"address\": \"a\", \"zip\"".to_vec(), // 23: deep crossing into branch 0 only
            b"address\": \"a\", \"country\"".to_vec(), // 24: deep crossing into branch 1 only
            b"address\": \"a\", \"bogus\"".to_vec(), // 25: deep crossing into NO branch
            b"ess\": ".to_vec(),          // 26: exact from `{"addr`
            b"ess\": \"".to_vec(),        // 27: crossing from `{"addr`
            b":".to_vec(),                // 28: len-1 `:`
            b": ".to_vec(),               // 29: exact from `{"address"`
            b": \"".to_vec(),             // 30: crossing from `{"address"`
            b": 1".to_vec(),              // 31: crossing int from `{"address"`
            b": 1\"".to_vec(),            // 32: cross-branch trap from `{"address"`
            b": \"1\", \"z".to_vec(),     // 33: crossing branch 0
            b" ".to_vec(),                // 34: len-1 space
            b"{\"".to_vec(),              // 35: brace + quote
            b"{\"address\": ".to_vec(),   // 36: full key
            b"\"v\": \"x\"".to_vec(),     // 37: short key crossing string
            b"\"v\": 12".to_vec(),        // 38: short key crossing int
            b"\"v\": 12\"".to_vec(),      // 39: cross-branch trap (`12` int then `"`!)
            b"\"v\": null".to_vec(),      // 40: crossing null
            b"\"v\": true".to_vec(),      // 41: crossing bool
            b"\"v\": true, \"d\"".to_vec(), // 42: branch 3 only
            b"\"v\": true, \"a\"".to_vec(), // 43: cross-branch trap (bool from br3 + key `a` from br0!)
            "\"\u{4F4F}".as_bytes().to_vec(), // 44: UTF-8 multi-byte prefix
            "\"\u{4F4F}\u{6240}\": ".as_bytes().to_vec(), // 45: UTF-8 exact
            "\"\u{4F4F}\u{6240}\": \"".as_bytes().to_vec(), // 46: UTF-8 crossing
            vec![0xE4],                     // 47: 1-byte UTF-8 lead byte
            vec![0xE4, 0xBD],               // 48: 2-byte UTF-8 prefix
        ];
        // Pad `b'"'` bucket above `SECOND_BYTE_INDEX_MIN_BUCKET` (`2048`) to exercise Arm C's
        // `second_byte_index` path while keeping `b'a'` / `b':'` unindexed (< 2048) to exercise
        // the unindexed fallback path in the exact same test!
        for i in 0..2100u32 {
            let b1 = (0x21 + (i % 90)) as u8;
            let b2 = (0x21 + ((i / 90) % 90)) as u8;
            vocab.push(vec![b'"', b1, b2]);
        }
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());
        assert!(shared.second_byte_index[b'"' as usize].is_some());
        assert!(shared.second_byte_index[b'a' as usize].is_none());
        assert!(shared.second_byte_index[b':' as usize].is_none());

        let verify_multi = |st: &GrammarState, expect_rem: Option<&[u8]>, label: &str| {
            assert_eq!(
                st.union_shared_multi_byte_literal().map(|(_, r)| r),
                expect_rem,
                "{label}: union_shared_multi_byte_literal mismatch"
            );
            let mut ref_mask = AllowBitset::new_empty(vocab.len());
            let mut ref_unique: Option<u32> = None;
            let mut ref_multi = false;
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && st.advance_bytes(bytes).is_some() {
                    ref_mask.allow(tid);
                    if ref_unique.is_some() {
                        ref_multi = true;
                    } else {
                        ref_unique = Some(tid as u32);
                    }
                }
            }
            let want_unique = if ref_multi { None } else { ref_unique };
            for mode in [0u8, 1, 2] {
                let mut cg = CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![0], 32);
                cg.set_union_multi_byte_literal_mode_1018(mode);
                let got = cg.allow_bitset_for_state(st, false).clone();
                assert_eq!(
                    got.as_u32_slice(),
                    ref_mask.as_u32_slice(),
                    "{label} mode={mode} bitset mismatch"
                );
                assert_eq!(got.count_allowed(), ref_mask.count_allowed());
                assert_eq!(
                    cg.unique_allowed_token_in_state(st, false),
                    want_unique,
                    "{label} mode={mode} hUnique mismatch"
                );
            }
        };

        let make_n_branch = |n: usize| {
            let branches: Vec<String> = (0..n)
                .map(|i| {
                    let k = match i {
                        0 => "zip".to_string(),
                        1 => "country".to_string(),
                        7 => "region7".to_string(),
                        _ => format!("k{i}"),
                    };
                    format!(
                        r#"{{"type":"object","properties":{{"address":{{"type":"string"}},"{k}":{{"type":"string"}}}},"required":["address","{k}"],"additionalProperties":false}}"#
                    )
                })
                .collect();
            JsonSchema::from_json_str(&format!(r#"{{"anyOf":[{}]}}"#, branches.join(","))).unwrap()
        };

        // 1. 2/4/8-branch shipping anyOf across indexed (`"`) and unindexed (`a`, `e`, `:`) states
        for (n, tag) in [(2, "2br"), (4, "4br"), (8, "8br")] {
            let root = GrammarState::from_json_schema(make_n_branch(n));
            verify_multi(
                &root.advance_bytes(b"{").unwrap(),
                Some(b"\"address\": "),
                &format!("{tag}_after_brace"),
            );
            verify_multi(
                &root.advance_bytes(b"{\"").unwrap(),
                Some(b"address\": "),
                &format!("{tag}_after_quote"),
            );
            verify_multi(
                &root.advance_bytes(b"{\"addr").unwrap(),
                Some(b"ess\": "),
                &format!("{tag}_mid_key"),
            );
            verify_multi(
                &root.advance_bytes(b"{\"address\"").unwrap(),
                Some(b": "),
                &format!("{tag}_colon_space"),
            );
            // Control: len-1 remainder (`b" "`) must NOT trigger multi-byte path
            verify_multi(
                &root.advance_bytes(b"{\"address\":").unwrap(),
                None,
                &format!("{tag}_rem1_ctrl"),
            );
            // Shared diverging-key prefix after closing `"address"` string: `", \""` and `" \""`!
            verify_multi(
                &root.advance_bytes(b"{\"address\": \"123 Main\"").unwrap(),
                Some(b", \""),
                &format!("{tag}_post_addr_comma_space_quote"),
            );
            verify_multi(
                &root.advance_bytes(b"{\"address\": \"123 Main\",").unwrap(),
                Some(b" \""),
                &format!("{tag}_post_addr_space_quote"),
            );
        }

        // 2. Divergent value types + cross-branch trap (`true` from br3 + `"a"` from br0)
        let s_types = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"v":{"type":"string"},"a":{"type":"integer"}},"required":["v","a"],"additionalProperties":false},
                {"type":"object","properties":{"v":{"type":"integer"},"b":{"type":"integer"}},"required":["v","b"],"additionalProperties":false},
                {"type":"object","properties":{"v":{"type":"null"},"c":{"type":"integer"}},"required":["v","c"],"additionalProperties":false},
                {"type":"object","properties":{"v":{"type":"boolean"},"d":{"type":"integer"}},"required":["v","d"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_types = GrammarState::from_json_schema(s_types)
            .advance_bytes(b"{")
            .unwrap();
        verify_multi(&st_types, Some(b"\"v\": "), "mixed_post_cross_branch");
        assert!(st_types.advance_bytes(&vocab[42]).is_some());
        assert!(st_types.advance_bytes(&vocab[43]).is_none());

        // 3. Multi-byte UTF-8 shared literal key
        let s_utf8 = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"住所":{"type":"string"},"a":{"type":"integer"}},"required":["住所","a"],"additionalProperties":false},
                {"type":"object","properties":{"住所":{"type":"string"},"b":{"type":"integer"}},"required":["住所","b"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_utf8 = GrammarState::from_json_schema(s_utf8)
            .advance_bytes(b"{")
            .unwrap();
        verify_multi(
            &st_utf8,
            Some("\"\u{4F4F}\u{6240}\": ".as_bytes()),
            "utf8_shared_key",
        );

        // 4. Unique forced token (`hUnique`) on both unindexed & indexed vocabs + control opener
        let mut uniq_vocab = vec![b"".to_vec(), b"\"address\": ".to_vec(), b"z".to_vec()];
        for i in 0..2060u32 {
            uniq_vocab.push(vec![b'"', b'Z', (0x21 + (i % 90)) as u8]);
        }
        let shared_uniq = SharedGrammarVocab::from_vocab_bytes(uniq_vocab);
        assert!(shared_uniq.second_byte_index[b'"' as usize].is_some());
        let st2 = GrammarState::from_json_schema(make_n_branch(2))
            .advance_bytes(b"{")
            .unwrap();
        for mode in [0u8, 1, 2] {
            let mut cg = CompiledGrammar::with_shared_vocab(st2.clone(), &shared_uniq, vec![0], 16);
            cg.set_union_multi_byte_literal_mode_1018(mode);
            assert_eq!(cg.unique_allowed_token_in_state(&st2, false), Some(1));
            // Control opener must override normal grammar state
            let cg_ctrl = cg.with_control_opener(2, st2.clone());
            assert_eq!(cg_ctrl.unique_allowed_token_in_state(&st2, true), Some(2));
        }

        // 5. Non-trigger controls: different key names (`{"`)
        let s_diff = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"alpha":{"type":"string"}},"required":["alpha"],"additionalProperties":false},
                {"type":"object","properties":{"beta":{"type":"string"}},"required":["beta"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_diff = GrammarState::from_json_schema(s_diff)
            .advance_bytes(b"{\"")
            .unwrap();
        verify_multi(&st_diff, None, "diff_key_control");
    }

    #[test]
    fn union_mixed_string_body_complement_0ulp_1033() {
        let make_schema = |reversed: bool, extra_branches: usize| -> JsonSchema {
            let mut branches = Vec::new();
            let free = r#"{"type":"object","properties":{"mode":{"type":"string"}},"required":["mode"],"additionalProperties":false}"#.to_string();
            let sea_air = r#"{"type":"object","properties":{"mode":{"enum":["SEA","AIR"]},"port":{"type":"string"}},"required":["mode","port"],"additionalProperties":false}"#.to_string();
            if reversed {
                branches.push(sea_air);
                branches.push(free);
            } else {
                branches.push(free);
                branches.push(sea_air);
            }
            let extra_specs = [
                ("RAIL", "station"),
                ("ROAD", "depot"),
                ("PIPE", "valve"),
                ("DRONE", "pad"),
                ("BARGE", "dock"),
                ("COURIER", "hub"),
            ];
            for (tag, key) in extra_specs.iter().take(extra_branches) {
                branches.push(format!(
                    r#"{{"type":"object","properties":{{"mode":{{"enum":["{tag}"]}},"{key}":{{"type":"string"}}}},"required":["mode","{key}"],"additionalProperties":false}}"#
                ));
            }
            JsonSchema::from_json_str(&format!(r#"{{"anyOf":[{}]}}"#, branches.join(","))).unwrap()
        };

        // Rich synthetic vocab exercising:
        // - empty & EOS tokens, control bytes (<0x20),
        // - duplicate token IDs with identical bytes,
        // - quote-crossing tokens (`SEA",`, `AIR",`, `X",`, `",`, `"}`, `SEA"}`, `SEA", "port": "`),
        // - escape sequences (`\n`, `\"`, `\x`, `\\"`),
        // - tail word padding (`n_vocab % 32 != 0`).
        let vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),                        // 0: empty (EOS)
            b"S".to_vec(),                       // 1
            b"SE".to_vec(),                      // 2
            b"SEA".to_vec(),                     // 3
            b"SEA\"".to_vec(),                   // 4
            b"SEA\",".to_vec(), // 5: rejected by free-text (`}`), accepted by enum!
            b"SEA\",".to_vec(), // 6: duplicate ID of #5
            b"SEA\"}".to_vec(), // 7: accepted by free-text, rejected by enum
            b"SEA\", \"port\": \"".to_vec(), // 8: crossing into enum's next key
            b"AIR\",".to_vec(), // 9: accepted by enum only
            b"X\",".to_vec(),   // 10: counterexample — rejected by BOTH free-text & enum!
            b"X\"}".to_vec(),   // 11: accepted by free-text only
            b"\",".to_vec(),    // 12: accepted after SEA/AIR by enum only
            b"\"}".to_vec(),    // 13: accepted by free-text only
            b"\"".to_vec(),     // 14
            b"\\n".to_vec(),    // 15: valid escape in free-text
            b"\\\"".to_vec(),   // 16: escaped quote
            b"\\x".to_vec(),    // 17: invalid escape
            b"\\\\\"".to_vec(), // 18: escaped backslash then closing quote
            b"\\\\\",".to_vec(), // 19: rejected by both
            b"\\\\\"}".to_vec(), // 20: accepted by free-text
            b"\x01".to_vec(),   // 21: control byte
            b"A".to_vec(),      // 22
            b"AI".to_vec(),     // 23
            b"AIR".to_vec(),    // 24
            b"R".to_vec(),      // 25
            b"RAIL\",".to_vec(), // 26: 3rd+ branch enum crossing
            b"RAIL\", \"station\": \"".to_vec(), // 27
            b"hello".to_vec(),  // 28
            b"hello\"}".to_vec(), // 29
            b"hello\",".to_vec(), // 30
            b"E".to_vec(),      // 31
            b"EA\",".to_vec(),  // 32: word 1 bit 0 (tests multi-word & non-32-aligned tail!)
            b"EA\"}".to_vec(),  // 33: word 1 bit 1
            b"A\",".to_vec(),   // 34: word 1 bit 2 (accepted after "SE" by enum only!)
            b"IR\",".to_vec(),  // 35: word 1 bit 3 (accepted after "A" by enum only!)
        ];
        assert_ne!(vocab.len() % 32, 0);
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());

        let assert_exact_parity = |state: &GrammarState, expect_trigger: bool, tag: &str| {
            assert_eq!(
                state
                    .union_mixed_unescaped_string_body_and_literals()
                    .is_some(),
                expect_trigger,
                "{tag}: unexpected trigger status"
            );
            let mut cg_ref =
                CompiledGrammar::with_shared_vocab(state.clone(), &shared, vec![0], 32);
            cg_ref.set_union_mixed_string_body_enabled_1033(false);
            let mut cg_fast =
                CompiledGrammar::with_shared_vocab(state.clone(), &shared, vec![0], 32);
            cg_fast.set_union_mixed_string_body_enabled_1033(true);

            let bs_ref = cg_ref.allow_bitset_for_state(state, false).clone();
            let bs_fast = cg_fast.allow_bitset_for_state(state, false).clone();
            assert_eq!(
                bs_fast.as_u32_slice(),
                bs_ref.as_u32_slice(),
                "{tag}: bitset words mismatch"
            );
            assert_eq!(
                bs_fast.count_allowed(),
                bs_ref.count_allowed(),
                "{tag}: count_allowed mismatch"
            );
            assert_eq!(
                cg_fast.unique_allowed_token_in_state(state, false),
                cg_ref.unique_allowed_token_in_state(state, false),
                "{tag}: hUnique mismatch"
            );
            // Independent brute-force `advance_bytes` oracle over every non-empty token
            for (tid, bytes) in vocab.iter().enumerate() {
                let oracle_ok = if bytes.is_empty() {
                    state.is_accepting() && tid == 0
                } else {
                    state.advance_bytes(bytes).is_some()
                };
                assert_eq!(
                    bs_fast.is_allowed(tid),
                    oracle_ok,
                    "{tag}: tid={tid} ({:?}) oracle mismatch",
                    String::from_utf8_lossy(bytes)
                );
            }
        };

        for reversed in [false, true] {
            for extra in [0usize, 2, 6] {
                let root = GrammarState::from_json_schema(make_schema(reversed, extra));
                for (suffix, expect_trig) in [
                    (b"{\"mode\": \"".as_slice(), true),
                    (b"{\"mode\": \"S".as_slice(), true),
                    (b"{\"mode\": \"SE".as_slice(), true),
                    (b"{\"mode\": \"SEA".as_slice(), true),
                    (b"{\"mode\": \"A".as_slice(), true),
                    // After `\` we enter escaped StringBody -> must NOT trigger #1033
                    (b"{\"mode\": \"\\".as_slice(), false),
                    // After `X`, enum branch is pruned -> single StringBody, not Union
                    (b"{\"mode\": \"X".as_slice(), false),
                ] {
                    let st = root.advance_bytes(suffix).unwrap();
                    assert_exact_parity(
                        &st,
                        expect_trig,
                        &format!(
                            "rev={reversed}_extra={extra}_{}",
                            String::from_utf8_lossy(suffix)
                        ),
                    );
                }

                // Explicit counterexample checks + state transition preservation (enum branch NOT dropped!):
                let st_empty = root.advance_bytes(b"{\"mode\": \"").unwrap();
                let mut cg =
                    CompiledGrammar::with_shared_vocab(st_empty.clone(), &shared, vec![0], 32);
                cg.set_union_mixed_string_body_enabled_1033(true);
                let bs_empty = cg.allow_bitset().clone();
                assert!(bs_empty.is_allowed(5), "SEA\", must be allowed");
                assert!(bs_empty.is_allowed(6), "duplicate SEA\", must be allowed");
                assert!(!bs_empty.is_allowed(10), "X\", must be rejected");

                // Speculative rollback / resume: advance into SEA (tid 3), reject X", (tid 10), then accept ", (tid 12)
                let snap = cg.state().clone();
                assert!(cg.advance_token(3)); // "SEA"
                let bs_sea = cg.allow_bitset().clone();
                assert!(bs_sea.is_allowed(12), "\", must be allowed after SEA");
                assert!(!bs_sea.is_allowed(10), "X\", must be rejected after SEA");
                assert!(!cg.advance_token(10)); // "X\"," rejected without corrupting state
                assert!(cg.advance_token(12)); // "\","
                assert!(cg
                    .state()
                    .advance_bytes(b" \"port\": \"NRT\"}")
                    .expect("enum tail")
                    .is_accepting());
                // Rollback to snap and take free-text branch instead ("hello\"}" = tid 29)
                let mut cg_rb = CompiledGrammar::with_shared_vocab(snap, &shared, vec![0], 32);
                assert!(cg_rb.advance_token(29));
                assert!(cg_rb.is_accepting());
            }
        }

        // Non-trigger control: 2 unescaped StringBody branches (handled by #988, NOT #1033)
        let s_two_free = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"mode":{"type":"string"}},"required":["mode"],"additionalProperties":false},
                {"type":"object","properties":{"mode":{"type":"string"},"port":{"type":"string"}},"required":["mode","port"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_two_free = GrammarState::from_json_schema(s_two_free)
            .advance_bytes(b"{\"mode\": \"")
            .unwrap();
        assert_exact_parity(&st_two_free, false, "two_free_988_control");
    }

    #[test]
    fn red_green_1153_dflash2_flist_grammar_ssot_guards() {
        use crate::generated_low_ir::{
            df2_dims_match_1153_ir, df2_exceeds_limit_1153_ir, df2_idx_in_bounds_1153_ir,
            df2_nonzero_len_1153_ir, df2_reached_limit_1153_ir, df2_within_limit_1153_ir,
            flist_dims_match_1153_ir, flist_exceeds_limit_1153_ir, flist_half_bpw_valid_1153_ir,
            flist_idx_in_bounds_1153_ir, flist_nonzero_len_1153_ir, flist_reached_limit_1153_ir,
            flist_within_limit_1153_ir, grammar_bucket_uses_second_byte_1153_ir,
            grammar_byte_is_printable_1153_ir, grammar_eq_u64_1153_ir,
            grammar_exceeds_limit_1153_ir, grammar_idx_in_bounds_1153_ir,
            grammar_nonzero_len_1153_ir, grammar_reached_limit_1153_ir,
            grammar_ref_depth_exceeded_1153_ir, grammar_within_limit_1153_ir,
        };
        use crate::generated_spec::{
            FLIST_BLOCK_SSOT, FLIST_MAX_HALF_BPW_SSOT, FLIST_MIN_HALF_BPW_SSOT,
            GRAMMAR_MAX_JSON_SCHEMA_REF_DEPTH_SSOT, GRAMMAR_SECOND_BYTE_INDEX_MIN_BUCKET_SSOT,
            Q4_DF2_QKV_SSOT, Q4_DF2_RING_SSOT,
        };

        // 1. DFlash2 SSOT constants & boundary guards
        assert_eq!(Q4_DF2_QKV_SSOT, 2560);
        assert_eq!(Q4_DF2_RING_SSOT, 2112);
        assert!(!df2_nonzero_len_1153_ir(0));
        assert!(df2_nonzero_len_1153_ir(1));
        assert!(df2_idx_in_bounds_1153_ir(7, 8));
        assert!(!df2_idx_in_bounds_1153_ir(8, 8));
        assert!(df2_exceeds_limit_1153_ir(9, 8));
        assert!(!df2_exceeds_limit_1153_ir(8, 8));
        assert!(df2_reached_limit_1153_ir(8, 8));
        assert!(df2_within_limit_1153_ir(8, 8));
        assert!(df2_dims_match_1153_ir(2048, 2048));

        // 2. FLIST Quant SSOT constants & half-bpw boundary guards
        assert_eq!(FLIST_BLOCK_SSOT, 128);
        assert!(!flist_half_bpw_valid_1153_ir(
            (FLIST_MIN_HALF_BPW_SSOT - 1) as u64
        ));
        assert!(flist_half_bpw_valid_1153_ir(FLIST_MIN_HALF_BPW_SSOT as u64));
        assert!(flist_half_bpw_valid_1153_ir(FLIST_MAX_HALF_BPW_SSOT as u64));
        assert!(!flist_half_bpw_valid_1153_ir(
            (FLIST_MAX_HALF_BPW_SSOT + 1) as u64
        ));
        assert!(!flist_nonzero_len_1153_ir(0));
        assert!(flist_idx_in_bounds_1153_ir(127, 128));
        assert!(flist_exceeds_limit_1153_ir(129, 128));
        assert!(flist_reached_limit_1153_ir(128, 128));
        assert!(flist_within_limit_1153_ir(128, 128));
        assert!(flist_dims_match_1153_ir(128, 128));

        // 3. Grammar SSOT constants & depth/bucket/ASCII boundary guards
        assert_eq!(
            MAX_JSON_SCHEMA_REF_DEPTH,
            GRAMMAR_MAX_JSON_SCHEMA_REF_DEPTH_SSOT
        );
        assert_eq!(
            SECOND_BYTE_INDEX_MIN_BUCKET,
            GRAMMAR_SECOND_BYTE_INDEX_MIN_BUCKET_SSOT
        );
        assert!(!grammar_ref_depth_exceeded_1153_ir(32));
        assert!(grammar_ref_depth_exceeded_1153_ir(33));
        assert!(!grammar_bucket_uses_second_byte_1153_ir(2047));
        assert!(grammar_bucket_uses_second_byte_1153_ir(2048));
        assert!(!grammar_byte_is_printable_1153_ir(0x1F));
        assert!(grammar_byte_is_printable_1153_ir(0x20));
        assert!(!grammar_nonzero_len_1153_ir(0));
        assert!(grammar_idx_in_bounds_1153_ir(0, 1));
        assert!(grammar_exceeds_limit_1153_ir(2, 1));
        assert!(grammar_reached_limit_1153_ir(1, 1));
        assert!(grammar_within_limit_1153_ir(1, 1));
        assert!(grammar_eq_u64_1153_ir(42, 42));
    }

    #[test]
    fn red_green_1238_schema_non_ref_nesting_depth_rejected() {
        let mut s_prop = r#"{"type":"string"}"#.to_string();
        for _ in 0..80 {
            s_prop = format!(r#"{{"type":"object","properties":{{"a":{s_prop}}}}}"#);
        }
        assert!(
            JsonSchema::from_json_str(&s_prop).is_err(),
            "deep properties nesting must fail closed"
        );
        let mut s_arr = r#"{"type":"integer"}"#.to_string();
        for _ in 0..80 {
            s_arr = format!(r#"{{"type":"array","items":{s_arr}}}"#);
        }
        assert!(
            JsonSchema::from_json_str(&s_arr).is_err(),
            "deep items nesting must fail closed"
        );
        let mut s_any = r#"{"type":"boolean"}"#.to_string();
        for _ in 0..80 {
            s_any = format!(r#"{{"anyOf":[{s_any}]}}"#);
        }
        assert!(
            JsonSchema::from_json_str(&s_any).is_err(),
            "deep anyOf nesting must fail closed"
        );
    }

    #[test]
    fn red_green_1337_unsupported_json_schema_constraints_fail_closed() {
        // Real Red->Green cases from basalt#3897 / Issue #1337: pre-fix silently returned Ok(...)
        // and degraded to String / AnyJsonObject; post-fix MUST return Err (HTTP 400).
        let bad_schemas = [
            // Exact basalt#3897 reproducer
            (
                "pattern",
                r#"{"type":"object","properties":{"code":{"type":"string","pattern":"^[a-z]+ [a-z]+$"}},"required":["code"],"additionalProperties":false}"#,
            ),
            ("minLength", r#"{"type":"string","minLength":3}"#),
            ("maxLength", r#"{"type":"string","maxLength":10}"#),
            ("format", r#"{"type":"string","format":"email"}"#),
            ("minimum", r#"{"type":"integer","minimum":1,"maximum":100}"#),
            ("multipleOf", r#"{"type":"number","multipleOf":0.5}"#),
            (
                "minItems",
                r#"{"type":"array","items":{"type":"string"},"minItems":2}"#,
            ),
            (
                "uniqueItems",
                r#"{"type":"array","items":{"type":"integer"},"uniqueItems":true}"#,
            ),
            (
                "allOf",
                r#"{"allOf":[{"type":"object","properties":{"a":{"type":"string"}}}]}"#,
            ),
            ("not", r#"{"not":{"type":"null"}}"#),
            (
                "if",
                r#"{"if":{"type":"object"},"then":{"type":"object"},"else":{"type":"object"}}"#,
            ),
            (
                "additionalProperties (sub-schema object)",
                r#"{"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":{"type":"integer"}}"#,
            ),
            (
                "patternProperties",
                r#"{"type":"object","patternProperties":{"^S_":{"type":"string"}}}"#,
            ),
            ("minProperties", r#"{"type":"object","minProperties":1}"#),
        ];
        for (expected_kw, raw) in bad_schemas {
            let err = match JsonSchema::from_json_str(raw) {
                Ok(v) => panic!(
                    "#1337 must reject unsupported constraint `{expected_kw}`: {raw} (got {v:?})"
                ),
                Err(e) => e,
            };
            assert!(
                err.contains(expected_kw),
                "error `{err}` should mention `{expected_kw}`"
            );
            let rf = format!(
                r#"{{"type":"json_schema","json_schema":{{"name":"t","strict":true,"schema":{raw}}}}}"#
            );
            assert!(
                parse_response_format_str(&rf).is_err(),
                "parse_response_format_str must fail closed for `{expected_kw}`"
            );
        }

        // Non-interference: empty `{}` additionalProperties and annotation keywords MUST stay allowed!
        let good_schemas = [
            r#"{"$schema":"https://json-schema.org/draft/2020-12/schema","title":"Resp","description":"desc","type":"object","properties":{"a":{"type":"string","description":"field"}},"required":["a"],"additionalProperties":false}"#,
            r#"{"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":{}}"#,
            r##"{"$defs":{"num":{"type":"integer"}},"type":"object","properties":{"x":{"$ref":"#/$defs/num"}},"required":["x"],"additionalProperties":false}"##,
            r#"{"anyOf":[{"type":"string"},{"type":"null"}]}"#,
            r#"{"type":["string","null"]}"#,
            r#"{"enum":["red","green","blue"]}"#,
            r#"{"const":"ok"}"#,
        ];
        for raw in good_schemas {
            if let Err(e) = JsonSchema::from_json_str(raw) {
                panic!("supported schema must pass: {raw} (err={e})");
            }
        }

        assert!(!grammar_reject_unsupported_constraint_1337_ir(0, false));
        assert!(grammar_reject_unsupported_constraint_1337_ir(1, false));
        assert!(grammar_reject_unsupported_constraint_1337_ir(0, true));
        assert!(grammar_reject_unsupported_constraint_1337_ir(2, true));
        assert_eq!(
            crate::generated_spec::GRAMMAR_UNSUPPORTED_SCHEMA_CONSTRAINTS_1337_SSOT.len(),
            32
        );
    }

    /// Issue `#1426` (`basalt#4274` self-audit): Real Red->Green regression tests proving strict
    /// RFC 8259 Section 6 JSON number & integer conformance (scientific notation exponents accepted,
    /// leading zeros rejected) at both byte-DFA and token-`AllowBitset` levels, plus differential
    /// parity against `crate::config::parse_json` and `anyOf: [number, string]` union support.
    #[test]
    fn red_green_1426_rfc8259_scientific_notation_and_no_leading_zeros() {
        let obj_schema = JsonSchema::from_json_str(
            r#"{"type":"object","properties":{"lr":{"type":"number"},"id":{"type":"integer"}},"required":["lr","id"],"additionalProperties":false}"#,
        )
        .expect("parse schema");

        let accepts_full = |schema: &JsonSchema, s: &str| -> bool {
            GrammarState::from_json_schema(schema.clone())
                .advance_bytes(s.as_bytes())
                .is_some_and(|st| st.is_accepting())
        };

        // Required Red->Green cases from Issue #1426
        assert!(accepts_full(&obj_schema, r#"{"lr": 1e-05, "id": 0}"#));
        assert!(accepts_full(&obj_schema, r#"{"lr": 2.5E+10, "id": -0}"#));
        assert!(accepts_full(&obj_schema, r#"{"lr": 0e0, "id": 42}"#));
        assert!(accepts_full(
            &obj_schema,
            r#"{"lr": -0.05e+007, "id": -10}"#
        ));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 01, "id": 0}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": -00.5, "id": 0}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1e-, "id": 0}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1e, "id": 0}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1e-05, "id": 00}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1e-05, "id": 01}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1e-05, "id": -05}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1.2.3, "id": 0}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1e2e3, "id": 0}"#));

        // Differential parity vs strict JSON parser across standalone number cases
        let num_cases: &[(&str, bool)] = &[
            ("0", true),
            ("-0", true),
            ("0.5", true),
            ("-0.05", true),
            ("42", true),
            ("-42", true),
            ("1e-05", true),
            ("1E+05", true),
            ("0e0", true),
            ("6.022e23", true),
            ("01", false),
            ("-01", false),
            ("00.5", false),
            ("-00.5", false),
            ("1.", false),
            (".5", false),
            ("1e", false),
            ("1e-", false),
            ("1E+", false),
            ("1.2.3", false),
            ("1e2e3", false),
        ];
        for &(lit, expect_ok) in num_cases {
            assert_eq!(
                accepts_full(&JsonSchema::Number, lit),
                expect_ok,
                "Number DFA mismatch for `{lit}`"
            );
            if expect_ok {
                assert!(
                    crate::config::parse_json(lit).is_ok(),
                    "valid RFC 8259 number `{lit}` must parse"
                );
            }
        }

        // Union `anyOf: [number, string]` compatibility
        let union_schema =
            JsonSchema::from_json_str(r#"{"anyOf":[{"type":"number"},{"type":"string"}]}"#)
                .expect("union schema");
        assert!(accepts_full(&union_schema, "1e-05"));
        assert!(accepts_full(&union_schema, r#""01""#));
        assert!(!accepts_full(&union_schema, "01"));
        assert!(!accepts_full(&union_schema, "1e-"));

        // Token-level AllowBitset verification (`e-05` token MUST be allowed after `{"lr": 1`,
        // while `01` token MUST be masked after `{"lr": `)
        let vocab: Vec<Vec<u8>> = vec![
            b"{\"lr\": ".to_vec(),  // 0
            b"1".to_vec(),          // 1
            b"e-05".to_vec(),       // 2
            b"01".to_vec(),         // 3
            b"0".to_vec(),          // 4
            b", \"id\": ".to_vec(), // 5
            b"00".to_vec(),         // 6
            b"}".to_vec(),          // 7
            b"</s>".to_vec(),       // 8 (EOS)
        ];
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab);
        let mut cg = CompiledGrammar::from_response_format_shared(
            &ResponseFormat::JsonSchema {
                name: "t".to_string(),
                schema: obj_schema,
            },
            &shared,
            vec![8],
            64,
        )
        .expect("compile");
        assert!(cg.advance_token(0), "tok 0");
        assert!(
            !cg.allow_bitset().is_allowed(3),
            "leading-zero `01` must be masked"
        );
        assert!(cg.allow_bitset().is_allowed(1), "`1` allowed");
        assert!(cg.allow_bitset().is_allowed(4), "`0` allowed");
        assert!(cg.advance_token(1), "tok 1");
        assert!(
            cg.allow_bitset().is_allowed(2),
            "`e-05` must be allowed after `1`"
        );
        assert!(cg.advance_token(2), "tok 2 (`e-05`)");
        assert!(cg.advance_token(5), "tok 5");
        assert!(
            !cg.allow_bitset().is_allowed(6),
            "leading-zero int `00` must be masked"
        );
        assert!(cg.allow_bitset().is_allowed(4), "`0` allowed for id");
        assert!(cg.advance_token(4), "tok 4");
        assert!(cg.advance_token(7), "tok 7");
        assert!(
            cg.allow_bitset().is_allowed(8),
            "EOS allowed at complete JSON"
        );
    }

    #[test]
    fn literal_union_1byte_hoist_1671_parity_across_dups_eos_crossing_and_ctrl() {
        let mut props = Vec::new();
        for f in 0..3usize {
            let alts: Vec<String> = (0..16).map(|i| format!("\"air {i:02}\"")).collect();
            props.push((format!("m{f}"), JsonSchema::Enum(alts), true));
        }
        props.push((
            "num".into(),
            JsonSchema::Enum(vec!["1".into(), "10".into()]),
            true,
        ));
        let schema = JsonSchema::Object {
            properties: props,
            additional_properties: false,
        };
        let vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),                                         // 0: empty token
            b"\"".to_vec(),                                       // 1: exact 1-byte quote
            b"\"".to_vec(),           // 2: duplicate spelling of `"` (blocks unique!)
            b"\", ".to_vec(),         // 3: quote + comma + space (prefix of next key)
            b"\", \"m1\": ".to_vec(), // 4: quote + full next key literal
            b"\", \"m1\": \"air 03\"".to_vec(), // 5: crosses past parent key into next enum!
            b"\", \"m1\": \"zzz\"".to_vec(), // 6: crosses past parent key into INVALID enum!
            b"\": ".to_vec(),         // 7: quote + colon (rejected!)
            b"\"}".to_vec(),          // 8: quote + close brace (only valid on final str field)
            b"\"\\n".to_vec(),        // 9: quote + backslash
            vec![b'"', 0xe3, 0x81],   // 10: quote + UTF-8 fragment
            b"{\"m0\": \"air 07".to_vec(), // 11: advances m0 to 1-alt, 1-byte `"` remaining!
            b"\", \"m1\": \"air 02\", \"m2\": \"air 09".to_vec(), // 12: advances m2 to 1-byte `"`!
            b"\", \"num\": ".to_vec(), // 13: advances into `[1, 10]` numeric enum
            b"1".to_vec(),            // 14: `"1"`
            b"0}".to_vec(),           // 15: `"0}"` finishing `"10}"`
            b"}".to_vec(),            // 16: `"}"`
            b"\", ".to_vec(),         // 17: non-empty EOS sharing allowed bytes (#1609)!
            b"<eos>".to_vec(),        // 18: standard EOS
        ];
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());
        let eos_ids = vec![17u32, 18u32];
        let rf = ResponseFormat::JsonSchema {
            name: "t1671".into(),
            schema: schema.clone(),
        };

        let build_mode = |mode: u8| -> CompiledGrammar {
            let mut g =
                CompiledGrammar::from_response_format_shared(&rf, &shared, eos_ids.clone(), 64)
                    .expect("compile");
            g.set_literal_union_1byte_mode_1671(mode);
            g
        };

        // Step into 1-alt, 1-byte remaining `"` on `m0`, then `m2`, then `[1, 10]` conflict:
        let mut ga = build_mode(0);
        let mut gb = build_mode(1);
        let mut gc = build_mode(2);
        for tok in [11u32, 12u32, 13u32, 14u32, 15u32] {
            assert_eq!(
                gb.allow_bitset(),
                ga.allow_bitset(),
                "mask A vs B before {tok}"
            );
            assert_eq!(
                gc.allow_bitset(),
                ga.allow_bitset(),
                "mask A vs C before {tok}"
            );
            let ua = ga.unique_allowed_token_in_state(ga.state(), false);
            assert_eq!(
                gb.unique_allowed_token_in_state(gb.state(), false),
                ua,
                "unique A vs B before {tok}"
            );
            assert_eq!(
                gc.unique_allowed_token_in_state(gc.state(), false),
                ua,
                "unique A vs C before {tok}"
            );
            let fa = ga.clone_state_snapshot().forced_continuation();
            assert_eq!(
                gb.clone_state_snapshot().forced_continuation(),
                fa,
                "forced A vs B before {tok}"
            );
            assert_eq!(
                gc.clone_state_snapshot().forced_continuation(),
                fa,
                "forced A vs C before {tok}"
            );
            assert!(ga.advance_token(tok));
            assert!(gb.advance_token(tok));
            assert!(gc.advance_token(tok));
        }
        assert_eq!(gc.allow_bitset(), ga.allow_bitset());
        assert_eq!(gc.forced_continuation(), ga.forced_continuation());

        // Control-opener guard: must NOT fire `#1671` while awaiting opener token!
        let init_st = GrammarState::from_json_schema(schema);
        let mut ctrl_a = CompiledGrammar::with_shared_vocab(init_st.clone(), &shared, vec![18], 16)
            .with_control_opener(0, init_st.clone());
        ctrl_a.set_literal_union_1byte_mode_1671(0);
        let mut ctrl_c = CompiledGrammar::with_shared_vocab(init_st.clone(), &shared, vec![18], 16)
            .with_control_opener(0, init_st);
        ctrl_c.set_literal_union_1byte_mode_1671(2);
        assert_eq!(ctrl_c.allow_bitset(), ctrl_a.allow_bitset());
        assert_eq!(ctrl_c.forced_continuation(), ctrl_a.forced_continuation());

        // Unique-ID test when single `"\"` ID exists vs when both `"` and `", ` are allowed:
        let single_q_vocab: Vec<Vec<u8>> = vec![
            b"{\"m\": \"a".to_vec(), // 0
            b"\"".to_vec(),          // 1 (only quote token!)
            b"}".to_vec(),           // 2
            b"\"}".to_vec(),         // 3 (also valid -> 2 allowed IDs 1 & 3 -> not unique!)
        ];
        let s_schema = JsonSchema::Object {
            properties: vec![("m".into(), JsonSchema::Enum(vec!["\"ab\"".into()]), true)],
            additional_properties: false,
        };
        let mut u0 = CompiledGrammar::new(
            GrammarState::from_json_schema(s_schema.clone()),
            vec![
                b"{\"m\": \"a".to_vec(),
                b"b".to_vec(),
                b"\"".to_vec(),
                b"}".to_vec(),
            ],
            vec![],
            16,
        );
        u0.set_literal_union_1byte_mode_1671(0);
        let mut u2 = CompiledGrammar::new(
            GrammarState::from_json_schema(s_schema.clone()),
            vec![
                b"{\"m\": \"a".to_vec(),
                b"b".to_vec(),
                b"\"".to_vec(),
                b"}".to_vec(),
            ],
            vec![],
            16,
        );
        u2.set_literal_union_1byte_mode_1671(2);
        assert!(u0.advance_token(0) && u2.advance_token(0));
        // Remaining is `"b"` (`1` byte `'b'`), and ONLY token `1` (`"b"`) starts with `'b'`!
        assert_eq!(u0.unique_allowed_token_in_state(u0.state(), false), Some(1));
        assert_eq!(u2.unique_allowed_token_in_state(u2.state(), false), Some(1));
        assert_eq!(
            u0.clone_state_snapshot().forced_continuation(),
            vec![1, 2, 3]
        );
        assert_eq!(
            u2.clone_state_snapshot().forced_continuation(),
            vec![1, 2, 3]
        );
        assert!(u0.advance_token(1) && u2.advance_token(1));
        // Remaining is `"` (`1` byte `'"'`), and ONLY token `2` (`"\""`) starts with `'"'`!
        assert_eq!(u0.unique_allowed_token_in_state(u0.state(), false), Some(2));
        assert_eq!(u2.unique_allowed_token_in_state(u2.state(), false), Some(2));

        // Now with both `"` (1) and `"}` (3) legal after `"a"` -> `"b"`: must NOT force either!
        let mut m0 = CompiledGrammar::new(
            GrammarState::from_json_schema(s_schema.clone()),
            vec![
                b"{\"m\": \"ab".to_vec(),
                single_q_vocab[1].clone(),
                single_q_vocab[2].clone(),
                single_q_vocab[3].clone(),
            ],
            vec![],
            16,
        );
        m0.set_literal_union_1byte_mode_1671(0);
        let mut m2 = CompiledGrammar::new(
            GrammarState::from_json_schema(s_schema),
            vec![
                b"{\"m\": \"ab".to_vec(),
                single_q_vocab[1].clone(),
                single_q_vocab[2].clone(),
                single_q_vocab[3].clone(),
            ],
            vec![],
            16,
        );
        m2.set_literal_union_1byte_mode_1671(2);
        assert!(m0.advance_token(0) && m2.advance_token(0));
        assert_eq!(m0.unique_allowed_token_in_state(m0.state(), false), None);
        assert_eq!(m2.unique_allowed_token_in_state(m2.state(), false), None);
        assert_eq!(m2.allow_bitset(), m0.allow_bitset());
        assert_eq!(m2.forced_continuation(), m0.forced_continuation());
    }
}
