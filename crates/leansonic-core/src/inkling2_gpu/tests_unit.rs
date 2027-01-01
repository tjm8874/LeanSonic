use super::*;

#[test]
#[ignore = "requires official and packed Inkling-2-Mini target shards"]
fn packed_attention_restores_all_publisher_projections() {
    let model = |key| {
        let path = std::env::var(key).expect("expected a model directory");
        MappedSafeTensors::open(
            std::path::Path::new(&path).join("model-00001-of-00001.safetensors"),
        )
        .unwrap()
    };
    let source = model("INKLING_OFFICIAL_MODEL");
    let packed = model("INKLING_PACKED_MODEL");
    let mut tensors = 0;
    for layer in 0..N_LAYER {
        for suffix in [
            "wq_du.weight",
            "wr_du.weight",
            "gate_attn.weight",
            "attn_sink_proj.weight",
            "wk_dv.weight",
            "wv_dv.weight",
            "wo_ud.weight",
            "k_sconv.weight_proj",
            "v_sconv.weight_proj",
        ] {
            let name = format!("model.llm.layers.{layer}.attn.{suffix}");
            let Some(raw) = source.get(&name) else {
                continue;
            };
            assert_eq!(raw.dtype, "BF16");
            let restored = read_bf16_weight(&packed, &name, raw.shape).unwrap();
            assert!(
                restored.as_ref() == raw.data,
                "BF16 payload mismatch: {name}"
            );
            tensors += 1;
        }
    }
    assert_eq!(tensors, 176);
}

#[test]
#[ignore = "requires an idle Blackwell GPU, official Inkling weights and a 6480 MiB gate cache"]
fn gate_cache_yields_to_real_prefill_allocation_pressure() -> Result<(), String> {
    let model = std::env::var("INKLING_TEST_MODEL").map_err(|e| e.to_string())?;
    let fixture =
        include_str!("../../../../docs/benchmarks/inkling-gate-stage-cache/inkling-readme1024.ids");
    let tokens: Vec<u32> = fixture
        .trim()
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()
        .map_err(|e: std::num::ParseIntError| e.to_string())?;
    let run = |pressured: bool| -> Result<Vec<(u32, Vec<f32>)>, String> {
        let mut engine = Inkling2GpuEngine::load_from_dir_with_spec(&model, 2048, true, 0)?;
        assert_eq!(engine.prefill.capacity, EXPERT_PAGE);
        assert!(engine.gate_stage_cache.iter().all(Option::is_some));
        let hold = if pressured {
            let (free, _) = engine.ctx.mem_info()?;
            Some(DeviceBuf::alloc_uninit(
                &engine.ctx,
                free.checked_sub(128 << 20)
                    .ok_or("not enough free VRAM to run the pressure test")?,
            )?)
        } else {
            None
        };
        let (mut next, _) = engine.prefill_tokens(&tokens)?;
        assert_eq!(engine.prefill.capacity, tokens.len());
        let cached = engine
            .gate_stage_cache
            .iter()
            .filter(|p| p.is_some())
            .count();
        assert_eq!(cached < NVFP4_LAYERS, pressured);
        assert!(Inkling2GpuEngine::gate_cache_priority()
            .take(cached)
            .all(|il| engine.gate_stage_cache[il].is_some()));
        eprintln!(
            "pressure={pressured} width={} cache_planes={cached}",
            engine.prefill.capacity
        );
        let mut output = vec![(next, engine.read_last_logits()?)];
        for _ in 0..4 {
            next = engine.forward_greedy_token(next)?;
            output.push((next, engine.read_last_logits()?));
        }
        drop(hold);
        Ok(output)
    };
    let reference = run(false)?;
    let under_pressure = run(true)?;
    for ((a, x), (b, y)) in reference.iter().zip(&under_pressure) {
        assert_eq!(a, b);
        assert_eq!(x.len(), VOCAB);
        assert_eq!(x.len(), y.len());
        assert!(x
            .iter()
            .zip(y)
            .all(|(u, v)| u.is_finite() && u.to_bits() == v.to_bits()));
    }
    Ok(())
}

#[test]
#[ignore = "requires a resident official model, matching cubin and LEANSONIC_GATE_SINGLE_LAYOUT=1"]
fn reordered_gate_rejects_row_major_decode_fallbacks() -> Result<(), String> {
    let model = std::env::var("INKLING_TEST_MODEL").map_err(|e| e.to_string())?;
    for dp4a in [true, false] {
        // Disable graph capture so the test actually exercises host dispatch.
        let mut engine = Inkling2GpuEngine::load_from_dir_with_spec(&model, 512, false, 0)?;
        let ExpertScales::Nvfp4 { s13, .. } = &mut engine.layers[0].expert_scales else {
            return Err("test requires NVFP4 layer 0".into());
        };
        assert!(s13.kernels.nvfp4_dp4a_up_half_q8.is_some());
        assert!(s13.kernels.nvfp4_up_situ.is_none());
        assert!(s13.kernels.nvfp4_dp4a_up_situ.is_none());
        assert!(s13.kernels.nvfp4_dp4a_up_half.is_none());
        assert!(s13.kernels.nvfp4_staged_up.is_none());
        s13.kernels.nvfp4_dp4a_up_half_q8 = None;
        engine.use_moe_dp4a = dp4a;
        let error = engine.forward_greedy_token(2).unwrap_err();
        assert_eq!(
            error,
            "row-major NVFP4 gate reader unavailable for these weights"
        );
        engine.ctx.sync_compute()?;
    }
    Ok(())
}

#[test]
fn conv4_pair_args_match_the_kernel_struct() {
    // `struct Conv4BArgs` in `kernels/inkling2_sm120.cu`: 7 pointers then 8 `int32_t`.
    assert_eq!(core::mem::size_of::<Conv4BArgs>(), 88);
    assert_eq!(core::mem::align_of::<Conv4BArgs>(), 8);
    assert_eq!(core::mem::offset_of!(Conv4BArgs, in_stride), 56);
    assert_eq!(core::mem::offset_of!(Conv4BArgs, do_res_add), 84);
}

/// Kernels, macro entries and indexed wrappers that `pdl_audit` checked.
#[derive(Debug)]
struct PdlCounts {
    kernels: usize,
    macro_entries: usize,
    indexed: usize,
}

/// The PDL contract of a CUDA source: every kernel reaches `pdl_wait()` before it touches
/// memory a preceding kernel may write. Returns the first violation.
fn pdl_audit(src: &str) -> Result<PdlCounts, String> {
    let mut missing = Vec::new();
    let mut kernels = 0;
    let mut macro_entries = 0;
    for (at, _) in src.match_indices("extern \"C\" __global__") {
        let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
        let prev_line_end = line_start.saturating_sub(1);
        let prev_line_start = src[..prev_line_end].rfind('\n').map_or(0, |i| i + 1);
        if src[prev_line_start..prev_line_end]
            .trim_end()
            .ends_with('\\')
        {
            let entry = src[at..].lines().next().unwrap_or_default();
            let (_, body) = entry
                .split_once('{')
                .ok_or_else(|| format!("kernel macro entry without body: {entry}"))?;
            let forwards_to_indexed = src[..at]
                .rfind("#define ")
                .is_some_and(|start| src[start..].starts_with("#define INK2_INDEXED_KERNEL("))
                && body.trim_start().starts_with("name##_impl<");
            if !body.trim_start().starts_with("pdl_wait();") && !forwards_to_indexed {
                return Err(format!(
                    "kernel macro reads before waiting on its predecessor: {entry}"
                ));
            }
            macro_entries += 1;
            continue;
        }
        let open = at + src[at..].find('{').ok_or("kernel without body")?;
        let mut depth = 0usize;
        let mut close = open;
        for (i, c) in src[open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        close = open + i;
                        break;
                    }
                }
                _ => {}
            }
        }
        kernels += 1;
        if !src[open..close].contains("pdl_wait()") {
            // `void [__launch_bounds__(..)] name(`: the identifier before the parameters.
            let sig = &src[at..open];
            let after_void = sig.split_once(" void ").map_or(sig, |(_, rest)| rest);
            let after_bounds = after_void
                .strip_prefix("__launch_bounds__(")
                .and_then(|rest| rest.split_once(") "))
                .map_or(after_void, |(_, rest)| rest);
            missing.push(
                after_bounds
                    .split('(')
                    .next()
                    .unwrap_or_default()
                    .trim()
                    .to_string(),
            );
        }
    }
    if !missing.is_empty() {
        return Err(format!("kernels without pdl_wait(): {missing:?}"));
    }
    let check_pre_wait = |name: &str, body: &str, inputs: &[&str]| -> Result<(), String> {
        let (prefetch, _) = body
            .split_once("\n    pdl_wait();")
            .ok_or_else(|| format!("{name} never waits"))?;
        if let Some(input) = inputs.iter().find(|input| prefetch.contains(*input)) {
            return Err(format!("{name} reads {input} before waiting"));
        }
        for (branch, _) in prefetch.match_indices("return;") {
            if !prefetch[..branch]
                .trim_end()
                .ends_with("pdl_wait();\n        pdl_trigger();")
            {
                return Err(format!("{name} returns before waiting"));
            }
        }
        Ok(())
    };
    // These wrappers forward directly to an inlined template. Down kernels may prefetch
    // router-committed IDs and immutable weights before waiting for predecessor activations.
    let mut indexed = 0;
    for definition in src.split("\nINK2_INDEXED_KERNEL(").skip(1) {
        let (signature, rest) = definition
            .split_once(")) {")
            .ok_or("indexed kernel without body")?;
        let (_, rest) = rest.split_once('\n').unwrap_or_default();
        let body = rest.split_once("\n}").map_or(rest, |b| b.0);
        let name = signature.split(',').next().unwrap_or_default();
        let inputs: &[&str] = match name {
            "ink2_moe_mxfp8_down_xw" => &["act4", "sel_wts"],
            "ink2_moe_mxfp8_down_xw_conv" => &["act4", "sel_wts", "hist3", "cur_inout"],
            "ink2_moe_mxfp8_verify_down" => &["act4_base", "exp_pairs"],
            "ink2_moe_mxfp8_verify_down_conv" => &[
                "act4_base",
                "exp_pairs",
                "sel_wts",
                "hist3",
                "cur_inout",
                "seq_out",
            ],
            _ => &[],
        };
        if inputs.is_empty() {
            if !body.trim_start().starts_with("pdl_wait();") {
                return Err(format!("{name} does not start with pdl_wait()"));
            }
        } else {
            check_pre_wait(name, body, inputs)?;
        }
        indexed += 1;
    }
    // Also audit standalone `_impl` templates that prefetch immutable weights before `pdl_wait()`.
    for (impl_name, inputs) in [
        (
            "ink2_moe_nvfp4_dp4a_down_xw_impl",
            &["act_q8_u128", "act_sc16", "sel_wts"][..],
        ),
        (
            "ink2_moe_nvfp4_dp4a_down_xw_conv_impl",
            &["act_q8_u128", "act_sc16", "sel_wts", "hist3", "cur_inout"][..],
        ),
        (
            "ink2_moe_nvfp4_dp4a_verify_down_impl",
            &["act_q8_u128", "act_sc16", "exp_pairs"][..],
        ),
        (
            "ink2_moe_nvfp4_dp4a_verify_down_conv_impl",
            &[
                "act_q8_u128",
                "act_sc16",
                "exp_pairs",
                "sel_wts",
                "hist3",
                "cur_inout",
                "seq_out",
            ][..],
        ),
    ] {
        let marker = format!("void {impl_name}(");
        for (pos, _) in src.match_indices(&marker) {
            let Some(semi_or_brace) = src[pos..].find([';', '{']) else {
                continue;
            };
            if src.as_bytes()[pos + semi_or_brace] == b';' {
                continue; // forward declaration
            }
            let open = pos + semi_or_brace;
            let rest = &src[open + 1..];
            let body = rest.split_once("\n}").map_or(rest, |b| b.0);
            check_pre_wait(impl_name, body, inputs)?;
        }
    }
    Ok(PdlCounts {
        kernels,
        macro_entries,
        indexed,
    })
}

/// Every kernel may be launched with PDL (`pdl_all`), so each one must reach `pdl_wait()`
/// before it touches memory a preceding kernel may write (#152 P0-B).
#[test]
fn every_kernel_waits_on_its_pdl_predecessor() {
    let full_src = super::inline_inkling2_cuda(CUDA_KERNEL_SRC);
    let counts = pdl_audit(&full_src).unwrap();
    assert!(counts.kernels > 100, "{counts:?}");
    assert!(counts.macro_entries >= 4, "{counts:?}");
    assert!(counts.indexed >= 7, "{counts:?}");
    assert!(full_src.contains("void ink2_pdl_all_marker()"));
}

/// `DraftSel` warms up DFlash 2 then DSpark, settles on the drafter with more accepted
/// tokens per round, keeps retrying the other one, and follows a change of regime.
#[test]
fn draft_sel_follows_the_better_drafter() {
    let mut sel = DraftSel::default();
    let run = |sel: &mut DraftSel, rounds: usize, acc: [usize; 2]| -> [usize; 2] {
        let mut used = [0usize; 2];
        for _ in 0..rounds {
            let d = sel.pick();
            used[d] += 1;
            sel.record(d, 7, acc[d]);
        }
        used
    };
    let warm = run(&mut sel, 8, [2, 5]);
    assert_eq!(warm, [4, 4]);
    // DSpark accepts 5 of 7, DFlash 2 accepts 2: DSpark drafts most rounds.
    let used = run(&mut sel, 100, [2, 5]);
    assert!(used[1] >= 85 && used[0] >= 5, "{used:?}");
    // The content changes and DFlash 2 becomes better: the choice follows.
    let used = run(&mut sel, 300, [6, 1]);
    assert!(used[0] >= 220, "{used:?}");
}

/// The DFlash 2 module (#103) honours the same PDL contract, and exports exactly the entry
/// points the host loads.
#[test]
fn dflash2_kernels_honour_pdl_contract() {
    use crate::inkling2_dflash2::{DF2_KERNEL_NAMES, DF2_KERNEL_SRC};
    let full_df2 = crate::common_cuda::inline_common_cuda(DF2_KERNEL_SRC);
    let counts = pdl_audit(&full_df2).unwrap();
    assert_eq!(counts.kernels, DF2_KERNEL_NAMES.len(), "{counts:?}");
    for name in DF2_KERNEL_NAMES {
        assert!(full_df2.contains(&format!(" {name}(")), "{name}");
        assert!(
            !CUDA_KERNEL_SRC.contains(&format!("void {name}(")),
            "{name}"
        );
    }
}

#[test]
fn resolve_pack_weights_dir_selects_16g_and_32g_tiers() {
    let root = std::env::temp_dir().join(format!("leansonic_pack_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let d16 = root.join("bundle/16g");
    let d32 = root.join("bundle/32g");
    let single = root.join("single");
    let single_16 = root.join("single_16g");
    for d in [&d16, &d32, &single, &single_16] {
        std::fs::create_dir_all(d).unwrap();
        std::fs::write(d.join("model-00001-of-00001.safetensors"), b"").unwrap();
    }
    let bundle = root.join("bundle");
    // Auto mode routes bundle roots by total VRAM (< 24 GiB vs >= 24 GiB), leaving direct
    // single-pack directories untouched unless an explicit tier is requested.
    assert_eq!(
        resolve_pack_weights_dir_with_mode(&bundle, 16usize << 30, "auto").unwrap(),
        d16
    );
    assert_eq!(
        resolve_pack_weights_dir_with_mode(&bundle, 32usize << 30, "auto").unwrap(),
        d32
    );
    assert_eq!(
        resolve_pack_weights_dir_with_mode(&single, 16usize << 30, "auto").unwrap(),
        single
    );
    assert_eq!(
        resolve_pack_weights_dir_with_mode(&single, 32usize << 30, "16g").unwrap(),
        single_16
    );
    assert_eq!(
        resolve_pack_weights_dir_with_mode(&bundle, 16usize << 30, "exact").unwrap(),
        bundle
    );
    assert!(resolve_pack_weights_dir_with_mode(&bundle, 16usize << 30, "bad").is_err());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn auto_mxfp8_u4_detects_rans_and_mxscale_codebooks() {
    let codes16: Vec<u8> = (0..1024).map(|i| (i % 16) as u8).collect();
    let scales: Vec<u8> = (0..1024 / 32).map(|b| (b % 5) as u8).collect();
    let mut rans = Vec::new();
    crate::inkling_mxfp8::pack(&codes16, &mut rans).unwrap();
    let mut mx = Vec::new();
    crate::inkling_mxfp8::pack_mxscale_codes(&codes16, &scales, &mut mx).unwrap();
    assert!(mxfp8_rans_fits_u4_codebook(&rans));
    assert!(mxfp8_mxscale_fits_u4_codebook(&mx));

    let codes17: Vec<u8> = (0..1024).map(|i| (i % 17) as u8).collect();
    let mut rans17 = Vec::new();
    crate::inkling_mxfp8::pack(&codes17, &mut rans17).unwrap();
    let mut mx17 = Vec::new();
    crate::inkling_mxfp8::pack_mxscale_codes(&codes17, &scales, &mut mx17).unwrap();
    assert!(!mxfp8_rans_fits_u4_codebook(&rans17));
    assert!(!mxfp8_mxscale_fits_u4_codebook(&mx17));
    assert!(!mxfp8_mxscale_fits_u4_codebook(&[8; 64]));
}

/// Planted-fault controls for `pdl_audit` (#179): each minimal violation of the PDL
/// contract must fail the audit, so a regression in the checker cannot pass silently.
#[test]
fn pdl_audit_rejects_each_planted_violation() {
    let good = concat!(
        "extern \"C\" __global__ void ok_a(float* x) {\n    pdl_wait();\n    if (x) { x[0] = 1.f; }\n}\n",
        "#define ENTRY(name) \\\n",
        "extern \"C\" __global__ void name(float* x) { pdl_wait(); body(x); }\n",
        "\nINK2_INDEXED_KERNEL(ink2_moe_mxfp8_down_xw, (const float* act4, const float* sel_wts)) {\n",
        "    const float w = weights[0];\n    pdl_wait();\n    use(act4, sel_wts, w);\n}\n",
    );
    let counts = pdl_audit(good).unwrap();
    assert_eq!(
        (counts.kernels, counts.macro_entries, counts.indexed),
        (1, 1, 1)
    );

    // 1. A kernel that never waits (nested braces must not end its body early).
    let no_wait = good.replace("    pdl_wait();\n    if (x)", "    if (x)");
    let err = pdl_audit(&no_wait).unwrap_err();
    assert!(err.contains("\"ok_a\""), "{err}");
    let bounded = no_wait.replace("void ok_a(", "void __launch_bounds__(256, 4) ok_a(");
    let err = pdl_audit(&bounded).unwrap_err();
    assert!(err.contains("\"ok_a\""), "{err}");
    // 2. A macro entry that reads its input before waiting.
    let macro_reads = good.replace("{ pdl_wait(); body(x); }", "{ body(x); pdl_wait(); }");
    assert!(pdl_audit(&macro_reads).unwrap_err().contains("macro"));
    // 3. A weight-prefetching wrapper that also touches a predecessor's activation.
    let early_input = good.replace("const float w = weights[0];", "const float w = act4[0];");
    assert!(pdl_audit(&early_input).unwrap_err().contains("reads act4"));
    // 4. A prefetching wrapper that returns before it waits.
    let early_return = good.replace(
        "const float w = weights[0];",
        "if (!weights) return;\n    const float w = weights[0];",
    );
    assert!(pdl_audit(&early_return).unwrap_err().contains("returns"));
    // 5. A standalone `_impl` down kernel touching predecessor `act_q8_u128` before `pdl_wait()`.
    let bad_impl = format!(
        "{good}\ntemplate<bool P> __device__ void ink2_moe_nvfp4_dp4a_verify_down_conv_impl(const uint4* act_q8_u128) {{\n    uint4 x = act_q8_u128[0];\n    pdl_wait();\n    use(x);\n}}\n"
    );
    assert!(pdl_audit(&bad_impl)
        .unwrap_err()
        .contains("reads act_q8_u128"));
}

#[test]
fn device_codebook_roundtrips_every_nibble_across_rans_tiles() {
    let values = [
        0, 128, 1, 129, 10, 138, 17, 145, 30, 158, 63, 191, 100, 228, 126, 254,
    ];
    let raw: Vec<u8> = (0..crate::inkling_mxfp8::TILE + 32)
        .map(|i| values[(i * 7 + i / 16) % values.len()])
        .collect();
    let encode = |raw: &[u8]| {
        let mut frame = Vec::new();
        crate::inkling_mxfp8::pack(raw, &mut frame).unwrap();
        ExpertMatrix::Packed {
            bytes: &frame,
            count: raw.len(),
            coding: ExpertCoding::Byte,
        }
        .device_codebook()
    };
    let packed = encode(&raw).unwrap();
    assert_eq!(packed.len(), 16 + raw.len() / 2);
    let decoded: Vec<u8> = packed[16..]
        .iter()
        .flat_map(|&v| [packed[(v & 15) as usize], packed[(v >> 4) as usize]])
        .collect();
    assert_eq!(decoded, raw);
    let scales: Vec<_> = (0..raw.len() / 32).map(|block| (block % 5) as u8).collect();
    let mut frame = Vec::new();
    crate::inkling_mxfp8::pack_mxscale_codes(&raw, &scales, &mut frame).unwrap();
    let mut scale_frame = Vec::new();
    crate::inkling_mxfp8::pack(&scales, &mut scale_frame).unwrap();
    for source in [
        ExpertScaleSource::Raw(&scales),
        ExpertScaleSource::RansV1(&scale_frame),
    ] {
        let expert = ExpertMatrix::MxScale {
            bytes: &frame,
            scales: source,
            count: raw.len(),
        };
        assert_eq!(expert.device_codebook().unwrap(), packed);
    }
    let mut excessive = raw;
    excessive[0] = 2;
    assert!(encode(&excessive).is_err());
}

#[test]
fn known_prompt_rounds_up_to_a_supported_workspace() {
    for (tokens, width) in [
        (0, 64),
        (1, 64),
        (64, 64),
        (65, 128),
        (255, 256),
        (257, 512),
        (513, 1024),
        (1024, 1024),
        (1025, 2048),
        (2049, 4096),
        (4097, 8192),
        (8193, 16384),
        (usize::MAX, 16384),
    ] {
        assert_eq!(known_prompt_limit(tokens), width);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn packed_expert_restores_bytes_to_both_memory_tiers() -> Result<(), String> {
    // Cross both the 16 MiB upload boundary and a partial final codec tile.
    let raw: Vec<u8> = (0..(16 << 20) + 37)
        .map(|i| {
            if i % 5 == 0 {
                (i ^ (i >> 11) ^ (i >> 20)) as u8
            } else {
                0x38
            }
        })
        .collect();
    let mut packed = Vec::new();
    crate::inkling_mxfp8::pack(&raw, &mut packed).map_err(|e| e.to_string())?;
    let matrix = ExpertMatrix::Packed {
        bytes: &packed,
        count: raw.len(),
        coding: ExpertCoding::Byte,
    };
    let ctx = CudaContextHandle::init(0)?;
    for on_device in [false, true] {
        let placed = matrix.place(&ctx, on_device)?;
        assert_eq!(matches!(placed, TierBuf::Vram(_)), on_device);
        let mut actual = vec![0u8; raw.len()];
        // Both tier pointers are visible to CUDA; the allocation outlives this readback.
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(actual.as_mut_ptr().cast(), placed.ptr(), actual.len()),
                "cuMemcpyDtoH_v2",
            )?;
        }
        assert!(
            actual == raw,
            "packed expert byte mismatch on_device={on_device}"
        );
    }
    Ok(())
}

#[test]
fn planar_q8_packs_unaligned_bf16_rows_in_order() {
    let cols = 128;
    let mut bytes = vec![0; 1 + 3 * cols * 2];
    let mut expected_codes = Vec::new();
    let mut expected_scales = Vec::new();
    for (block, target) in bytes[1..].as_chunks_mut::<128>().0.iter_mut().enumerate() {
        let peak = [0.0_f32, 1.0, 2.0, 0.5, 4.0, 8.0][block];
        expected_scales.extend_from_slice(&(peak * (1.0 / 127.0)).to_le_bytes());
        for (i, word) in target.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let value = peak * sign;
            word.copy_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
            let code = if peak == 0.0 { 0 } else { (127.0 * sign) as i8 };
            expected_codes.push(code as u8);
        }
    }
    let mut codes = vec![0; 3 * cols];
    let mut scales = vec![0; 24];
    pack_q8_rows(&bytes[1..], cols, &mut codes, &mut scales);
    assert_eq!(codes, expected_codes);
    assert_eq!(scales, expected_scales);
}

#[test]
fn loop_layers_take_priority_and_a_remaining_matrix_can_fit() {
    let up = [0u8; 2];
    let down = [0u8; 1];
    let tensors = [[ExpertMatrix::Raw(&up), ExpertMatrix::Raw(&down)]; N_LAYER];
    let placement = plan_expert_placement(&tensors, 12 * 3 + 1);
    let packed = [[
        ExpertMatrix::Packed {
            bytes: &[],
            count: up.len(),
            coding: ExpertCoding::Byte,
        },
        ExpertMatrix::Packed {
            bytes: &[],
            count: down.len(),
            coding: ExpertCoding::Byte,
        },
    ]; N_LAYER];
    assert_eq!(plan_expert_placement(&packed, 12 * 3 + 1), placement);
    assert!(placement[6..18].iter().all(|pair| *pair == [true, true]));
    assert_eq!(placement[NVFP4_LAYERS], [false, true]);
    assert!(placement[..6]
        .iter()
        .chain(&placement[18..NVFP4_LAYERS])
        .chain(&placement[NVFP4_LAYERS + 1..])
        .all(|pair| *pair == [false, false]));
    // Starting over with one more byte would replace this down matrix
    // with the preceding up matrix. Retain it when extending the mask.
    let extended = extend_expert_placement(&tensors, 1, placement);
    assert_eq!(extended[NVFP4_LAYERS], [false, true]);
    assert_eq!(extended[NVFP4_LAYERS + 1], [false, true]);
    assert_eq!(
        plan_expert_placement(&tensors, 12 * 3 + 2)[NVFP4_LAYERS],
        [true, false]
    );
    let after_loop_and_mxfp8 = (12 + N_LAYER - NVFP4_LAYERS) * 3;
    let placement = plan_expert_placement(&tensors, after_loop_and_mxfp8 + 8);
    assert!(placement[..6]
        .iter()
        .chain(&placement[18..NVFP4_LAYERS])
        .all(|pair| *pair == [false, true]));
    assert_eq!(plan_expert_placement(&tensors, 0), [[false; 2]; N_LAYER]);
    assert_eq!(
        plan_expert_placement(&tensors, N_LAYER * 3),
        [[true; 2]; N_LAYER]
    );
}

/// Exact-size boundary harness (#179): every planar Q8_64 reader and the DFlash 2 kernels
/// run on buffers allocated to exactly their logical size (no tail padding, odd row counts
/// and token counts), and their outputs are checked against a CPU reference. Run it under
/// `compute-sanitizer --tool memcheck` to turn any tail over-read into a hard error:
///
/// `compute-sanitizer --tool memcheck <leansonic_core test binary> --ignored exact_size`
///
/// `exact_size_red_control_overread` is the planted fault: the same GEMV told it has 16
/// more rows than its buffers hold, which memcheck must report; likewise
/// `exact_size_moe_red_control_overread` routes to an expert past the MoE planes.
#[path = "tests_gpu.rs"]
mod exact_size;

#[test]
fn prefill_arena_layout_matches_lean4_spec() {
    for &(cap, has_drafter, multi_seq) in &[
        (64usize, true, false),
        (512, true, false),
        (1024, true, false),
        (2048, true, false),
        (4096, true, false),
        (1024, false, false),
        (64, true, true),
    ] {
        let p = PrefillBuffers::plan_layout(cap, 16, true, has_drafter, multi_seq, true);
        let old = PrefillBuffers::plan_layout(cap, 16, true, has_drafter, multi_seq, false);
        for &(off, len) in &[
            p.off_pb0,
            p.off_px,
            p.off_cur,
            p.off_blocks,
            p.off_bank,
            p.off_msgs_small,
            p.off_msgs_wide,
            p.off_act_codes,
            p.off_act_scales,
            p.off_layer_ws,
            p.off_ctrl_g,
            p.off_part_ml,
            p.off_part_o,
            p.off_acts,
            p.off_sel_wts,
            p.off_sel_ids,
            p.off_exp_toks,
            p.off_exp_pairs,
        ] {
            assert_eq!(off % 128, 0, "unaligned offset {off} at cap={cap}");
            assert!(
                off + len <= p.total_bytes,
                "slice out of bounds at cap={cap}"
            );
        }
        if let Some((toff, tlen)) = p.off_taps {
            assert_eq!(toff % 128, 0);
            assert!(toff + tlen <= p.total_bytes);
            assert_eq!(p.off_pb0.0, toff + 2 * align128_bytes(cap * D * 4));
            assert_eq!(p.off_px.0, toff + 3 * align128_bytes(cap * D * 4));
        }
        assert!(p.total_bytes < old.total_bytes);
    }
    let p1024 = PrefillBuffers::plan_layout(1024, 16, true, true, false, true);
    let o1024 = PrefillBuffers::plan_layout(1024, 16, true, true, false, false);
    assert!(p1024.total_bytes + (48 << 20) <= o1024.total_bytes);

    let p2048 = PrefillBuffers::plan_layout(2048, 16, true, true, false, true);
    let o2048 = PrefillBuffers::plan_layout(2048, 16, true, true, false, false);
    assert!(p2048.total_bytes + (104 << 20) <= o2048.total_bytes);
    assert!(p2048.total_bytes <= 563 << 20);
}

#[test]
#[ignore = "real-model 16GB PrefillScratch arena ABBAx5 + chunk parity gate (set LEANSONIC_BENCH_INK2_DIR)"]
fn e2e_prefill_arena_16gb_abba5_and_parity() {
    let ink_dir = std::env::var("LEANSONIC_BENCH_INK2_DIR").expect("LEANSONIC_BENCH_INK2_DIR");
    let dir = Path::new(&ink_dir);
    let tok = crate::tiktoken::TiktokenBpe::from_model_dir(dir).expect("load tiktoken");
    let base_text = "Explain how NVIDIA Blackwell sm_120 discrete shared-memory carveouts, 2-term NVFP4 block scaling, and LoopLM recurrent depth passes interact during long-context prefill and speculative decoding. ";
    let mut long_body = String::with_capacity(64_000);
    for idx in 0..400 {
        long_body.push_str(&format!("[Section {idx}] {base_text}"));
    }
    let full_ids = tok.format_inkling2_chat(&long_body, "none");
    assert!(
        full_ids.len() >= 8192,
        "expected >= 8192 prompt tokens, got {}",
        full_ids.len()
    );

    // 1. Check auto-selected prefill chunk width under Legacy (`LEANSONIC_PREFILL_ARENA=0`) vs
    //    Unified Arena (`LEANSONIC_PREFILL_ARENA=1`) at `max_ctx = 8192` + `DFlash 2 (spec = 7)`:
    std::env::set_var("LEANSONIC_PREFILL_ARENA", "0");
    let eng_old =
        Inkling2GpuEngine::load_from_dir_with_spec(dir, 8192, true, 7).expect("load legacy");
    assert_eq!(
        eng_old.spilled_expert_layers, 0,
        "must keep 24/24 resident layers"
    );
    // Under legacy `prefill_resize_bytes` (which double-counted all 36 SWA rings:
    // `old_arena + (width - 64) * old_bpr + 36 * 2 * (1024 + width) * 2048`), compute what
    // legacy load-time gating permitted vs new arena gating:
    let (free_at_64, _) = eng_old.ctx.mem_info().unwrap();
    let legacy_peak_1024 = eng_old.prefill.allocated_bytes
        + (1024 - EXPERT_PAGE) * eng_old.prefill.bytes_per_row
        + 36 * 2 * (EXTENT + 1024) * N_KV * HD * 2;
    let legacy_chunk_8k = if legacy_peak_1024 <= free_at_64 {
        1024usize
    } else {
        512usize
    };
    drop(eng_old);

    std::env::set_var("LEANSONIC_PREFILL_ARENA", "1");
    let mut eng =
        Inkling2GpuEngine::load_from_dir_with_spec(dir, 8192, true, 7).expect("load arena");
    assert_eq!(
        eng.spilled_expert_layers, 0,
        "must keep 24/24 resident layers"
    );
    let arena_chunk_8k = eng.max_prefill_chunk;
    eprintln!(
        "[PrefillArena 8K+DF2] legacy_chunk={legacy_chunk_8k} -> arena_chunk={arena_chunk_8k} (resident={}/24)",
        eng.resident_expert_layers
    );
    assert!(
        arena_chunk_8k >= 1024,
        "Expected arena max_prefill_chunk >= 1024 on 16GB 8K+DF2, got {arena_chunk_8k}"
    );

    // 2. Verify greedy token parity across `chunk = 64, 512, 1024` on `2048`-token prompt:
    let ids_2k = &full_ids[..2048];
    let mut ref_gen = Vec::new();
    for &ch in &[64usize, 512, 1024] {
        if ch > arena_chunk_8k {
            continue;
        }
        eng.reset().unwrap();
        eng.resize_prefill(ch).unwrap();
        eng.max_prefill_chunk = ch;
        let (first, _) = eng.prefill_tokens(ids_2k).unwrap();
        let (gen, _) = eng
            .generate_greedy_tokens(first, 32, None, ids_2k, |_| {})
            .unwrap();
        if ref_gen.is_empty() {
            ref_gen = gen;
        } else {
            assert_eq!(
                gen, ref_gen,
                "Greedy output diverged between chunk=64 and chunk={ch}!"
            );
        }
    }

    // 3. Interleaved `ABBA x 5` at `@2048` and `@8192` comparing `chunk = 512` (legacy 16GB cap)
    //    vs `chunk = arena_chunk_8k` (`1024`/`2048` unlocked by `PrefillScratch` arena!):
    let base_chunk = legacy_chunk_8k.min(512);
    let cand_chunk = arena_chunk_8k;
    eng.resize_prefill(cand_chunk).unwrap();
    for &(tag, n_toks) in &[("Prefill@2K", 2048usize), ("Prefill@8K", 8192usize)] {
        let p_slice = &full_ids[..n_toks];
        let mut run_prefill = |chunk_cap: usize| -> (u32, f64) {
            eng.max_prefill_chunk = chunk_cap;
            eng.reset().unwrap();
            let (tok0, ms) = eng.prefill_tokens(p_slice).unwrap();
            (tok0, (n_toks as f64) / (ms * 1.0e-3))
        };
        let (ta0, _) = run_prefill(base_chunk);
        let (tb0, _) = run_prefill(cand_chunk);
        assert_eq!(
            ta0, tb0,
            "{tag}: first greedy token mismatch ({ta0} vs {tb0})"
        );

        let mut cycles = Vec::with_capacity(5);
        let mut a_all = Vec::with_capacity(10);
        let mut b_all = Vec::with_capacity(10);
        for c in 0..5 {
            let (ga1, a1) = run_prefill(base_chunk);
            let (gb1, b1) = run_prefill(cand_chunk);
            let (gb2, b2) = run_prefill(cand_chunk);
            let (ga2, a2) = run_prefill(base_chunk);
            assert_eq!(ga1, ta0, "{tag} cycle {c} A1 mismatch");
            assert_eq!(gb1, ta0, "{tag} cycle {c} B1 mismatch");
            assert_eq!(gb2, ta0, "{tag} cycle {c} B2 mismatch");
            assert_eq!(ga2, ta0, "{tag} cycle {c} A2 mismatch");
            cycles.push(format!("{a1:.1},{b1:.1},{b2:.1},{a2:.1}"));
            a_all.extend([a1, a2]);
            b_all.extend([b1, b2]);
        }
        a_all.sort_by(|x, y| x.total_cmp(y));
        b_all.sort_by(|x, y| x.total_cmp(y));
        let med_a = 0.5 * (a_all[4] + a_all[5]);
        let med_b = 0.5 * (b_all[4] + b_all[5]);
        eprintln!(
            "[ABBAx5 #328] {tag} (chunk {base_chunk} -> {cand_chunk}): base={med_a:.1} tok/s | arena={med_b:.1} tok/s | gain={:+.2}% | cycles={}",
            (med_b / med_a - 1.0) * 100.0,
            cycles.join(";")
        );
    }
    eng.prefill.capacity = cand_chunk;
}

#[test]
#[ignore = "real-model long-context GQA single-KV-sweep Speculative Verify ABBAx5 gate (set LEANSONIC_BENCH_INK2_DIR)"]
fn e2e_gqa_single_sweep_325_abba5() {
    let ink_dir = std::env::var("LEANSONIC_BENCH_INK2_DIR").expect("LEANSONIC_BENCH_INK2_DIR");
    let dir = Path::new(&ink_dir);
    let long_ctx: usize = std::env::var("LEANSONIC_BENCH_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16384);
    let n_gen: usize = std::env::var("LEANSONIC_BENCH_GEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let max_ctx = long_ctx + n_gen + 64;

    let tok = crate::tiktoken::TiktokenBpe::from_model_dir(dir).expect("load tiktoken");
    let para_a = "NVIDIA Blackwell sm_120 separates unified L1 and shared memory into discrete carveouts so keeping 2 CTAs per SM under 65536 bytes preserves the full 64 KiB L1 data cache during long-context speculative decoding. ";
    let para_b = "In LoopLM architectures with 4 global attention layers executed twice per recurrent step, sharing a single asynchronous KV cache sweep across all 8 speculative verification rows eliminates 7x redundant GDDR7 reads while preserving exact 0-ULP online softmax reductions. ";
    let mut body = String::with_capacity(long_ctx * 6);
    let mut idx = 0usize;
    while body.len() < long_ctx * 6 {
        body.push_str(&format!(
            "[Doc {idx}] {} {}\n",
            if idx.is_multiple_of(2) {
                para_a
            } else {
                para_b
            },
            if idx.is_multiple_of(3) {
                para_b
            } else {
                para_a
            }
        ));
        idx += 1;
    }
    let full_ids = tok.format_inkling2_chat(&body, "none");
    assert!(
        full_ids.len() >= long_ctx,
        "expected >= {long_ctx} prompt tokens, got {}",
        full_ids.len()
    );

    let mut eng = Inkling2GpuEngine::load_from_dir_with_spec(dir, max_ctx, true, 7)
        .expect("load inkling2 with spec=7");

    for &(tag, p_len) in &[("Spec@512", 512usize), ("Spec@Long", long_ctx)] {
        let p_slice = &full_ids[..p_len];
        let cand_g = if max_ctx > 49152 { 26 } else { 32 };
        let mut run_spec = |single_sweep: bool| -> (Vec<u32>, f64, f64, f64) {
            eng.single_sweep_verify_gqa = single_sweep;
            eng.attn_split_g_decode_global = if single_sweep { cand_g } else { 32 };
            eng.reset().unwrap();
            let (tok0, _) = eng.prefill_tokens(p_slice).unwrap();
            eng.ctx.sync_compute().unwrap();
            let d0 = eng.spec_drafted_total;
            let a0 = eng.spec_accepted_total;
            let t0 = std::time::Instant::now();
            let (gen, _) = eng
                .generate_greedy_tokens(tok0, n_gen, None, p_slice, |_| {})
                .unwrap();
            eng.ctx.sync_compute().unwrap();
            let dt_s = t0.elapsed().as_secs_f64();
            let drafted = (eng.spec_drafted_total - d0) as f64;
            let accepted = (eng.spec_accepted_total - a0) as f64;
            let n_win = (drafted / 7.0).max(1.0);
            let tok_s = (gen.len() as f64) / dt_s;
            let ms_win = (dt_s * 1000.0) / n_win;
            let acc_win = 1.0 + accepted / n_win;
            (gen, tok_s, ms_win, acc_win)
        };

        // Warmup & 0-ULP greedy token parity check:
        let (ref_gen, _, _, _) = run_spec(false);
        let (cand_gen, _, _, _) = run_spec(true);
        assert_eq!(cand_gen, ref_gen, "{tag}: single-sweep tokens != legacy!");

        let mut cycles = Vec::with_capacity(5);
        let mut a_tps = Vec::with_capacity(10);
        let mut b_tps = Vec::with_capacity(10);
        let mut a_msw = Vec::with_capacity(10);
        let mut b_msw = Vec::with_capacity(10);
        let mut acc_last = 0.0;
        for c in 0..5 {
            let (ga1, a1, ma1, _) = run_spec(false);
            let (gb1, b1, mb1, accb) = run_spec(true);
            let (gb2, b2, mb2, _) = run_spec(true);
            let (ga2, a2, ma2, _) = run_spec(false);
            assert_eq!(ga1, ref_gen, "{tag} c={c} A1 mismatch");
            assert_eq!(gb1, ref_gen, "{tag} c={c} B1 mismatch");
            assert_eq!(gb2, ref_gen, "{tag} c={c} B2 mismatch");
            assert_eq!(ga2, ref_gen, "{tag} c={c} A2 mismatch");
            cycles.push(format!("{a1:.2},{b1:.2},{b2:.2},{a2:.2}"));
            a_tps.extend([a1, a2]);
            b_tps.extend([b1, b2]);
            a_msw.extend([ma1, ma2]);
            b_msw.extend([mb1, mb2]);
            acc_last = accb;
        }
        a_tps.sort_by(|x, y| x.total_cmp(y));
        b_tps.sort_by(|x, y| x.total_cmp(y));
        a_msw.sort_by(|x, y| x.total_cmp(y));
        b_msw.sort_by(|x, y| x.total_cmp(y));
        let med_a = 0.5 * (a_tps[4] + a_tps[5]);
        let med_b = 0.5 * (b_tps[4] + b_tps[5]);
        let med_ma = 0.5 * (a_msw[4] + a_msw[5]);
        let med_mb = 0.5 * (b_msw[4] + b_msw[5]);
        eprintln!(
            "[ABBAx5 #325] {tag} (ctx={p_len}, gen={n_gen}): base={med_a:.2} tok/s ({med_ma:.2} ms/win) | single_sweep={med_b:.2} tok/s ({med_mb:.2} ms/win, {acc_last:.3} tok/win) | gain={:+.2}% | cycles={}",
            (med_b / med_a - 1.0) * 100.0,
            cycles.join(";")
        );
    }
}

#[test]
fn test_encode_nvfp4_exp_end_1term_spilled_slices() {
    assert_eq!(encode_nvfp4_exp_end(16, false), 16);
    assert_eq!(encode_nvfp4_exp_end(16, true), -16);
    assert_eq!(encode_nvfp4_exp_end(N_EXP, false), N_EXP as i32);
    assert_eq!(encode_nvfp4_exp_end(N_EXP, true), -(N_EXP as i32));
    // Spilled slices must preserve `exp_end < 0` when `nvfp4_1term == true`
    // so both generic 3-stage and 1term_k128 kernels decode 1-term activations.
    for end in [1usize, 3, 12, 64, 128] {
        let encoded = encode_nvfp4_exp_end(end, true);
        assert!(encoded < 0);
        assert_eq!(-encoded as usize, end);
    }
}

#[test]
fn test_auto_cert_head_skips_unembed_demotion_for_flist_16gb() {
    let vram_16g = 16usize << 30;
    let vram_32g = 32usize << 30;
    assert!(should_auto_demote_unembed_for_cert_head(vram_16g, false));
    assert!(!should_auto_demote_unembed_for_cert_head(vram_16g, true));
    assert!(!should_auto_demote_unembed_for_cert_head(vram_32g, false));
    assert!(!should_auto_demote_unembed_for_cert_head(vram_32g, true));
}

#[test]
fn red_green_1208_inkling2_ssot_boundaries_and_parity() {
    use crate::generated_low_ir::*;
    use crate::generated_spec::*;

    // 1. GLOBAL_LAYERS exact parity ({5, 11, 17, 23}).
    for layer in 0..N_LAYER {
        assert_eq!(
            ink2_is_global_layer_1208_ir(layer as u64),
            GLOBAL_LAYERS.contains(&layer),
            "layer {layer} global mismatch"
        );
    }
    assert!(!ink2_is_global_layer_1208_ir(N_LAYER as u64));

    // 2. commit_verify_round keep bounds (rejects 0 and > run_len, rejects len mismatch).
    assert!(ink2_commit_verify_len_match_1208_ir(4, 4));
    assert!(!ink2_commit_verify_len_match_1208_ir(3, 4));
    assert!(!ink2_commit_verify_keep_valid_1208_ir(0, 8));
    assert!(ink2_commit_verify_keep_valid_1208_ir(1, 8));
    assert!(ink2_commit_verify_keep_valid_1208_ir(8, 8));
    assert!(!ink2_commit_verify_keep_valid_1208_ir(9, 8));

    // 3. DFlash 2 select_seq OOB rejection & ring/window invariants.
    assert!(ink2_df2_select_seq_valid_1208_ir(0, 8));
    assert!(ink2_df2_select_seq_valid_1208_ir(7, 8));
    assert!(!ink2_df2_select_seq_valid_1208_ir(8, 8));
    assert!(!ink2_df2_select_seq_valid_1208_ir(0, 0));
    for (cur_lo, ctx_end, pos) in [(0u64, 4096, 4095), (100, 2104, 2103), (500, 10_000, 9999)] {
        let new_lo = ink2_df2_ring_lo_after_append_1208_ir(cur_lo, ctx_end);
        assert!(
            ctx_end.saturating_sub(new_lo) <= (INK2_DF2_RING_SSOT - INK2_DF2_BLOCK_SSOT) as u64
        );
        let attn_lo = ink2_df2_ring_attn_lo_1208_ir(new_lo, pos);
        assert!(
            (pos + INK2_DF2_BLOCK_SSOT as u64).saturating_sub(attn_lo) <= INK2_DF2_RING_SSOT as u64
        );
    }

    // 4. AUTO_INT8_KV & DFlash 2 adaptive D-cut tau parity.
    assert!(ink2_auto_int8_kv_1208_ir(16u64 << 30, 16_384));
    assert!(!ink2_auto_int8_kv_1208_ir(16u64 << 30, 8_192));
    assert!(!ink2_auto_int8_kv_1208_ir(32u64 << 30, 16_384));
    assert_eq!(ink2_df2_dcut_floor_bps_1208_ir(2000, 1), 2000);
    assert_eq!(ink2_df2_dcut_floor_bps_1208_ir(2000, 16), 3000);
    assert_eq!(ink2_df2_dcut_floor_bps_1208_ir(2000, 32), 4000);
    assert_eq!(ink2_df2_dcut_floor_bps_1208_ir(2000, 64), 5000);
    assert_eq!(ink2_df2_dcut_floor_bps_1208_ir(9950, 64), 9900);
    for (seqs, expected) in [
        (1usize, 0.20f32),
        (8, 0.20),
        (16, 0.30),
        (32, 0.40),
        (64, 0.50),
    ] {
        let got = crate::inkling2_dflash2::dflash2_adaptive_d_cut_tau(0.20, seqs);
        assert!(
            (got - expected).abs() < 1e-6,
            "seqs={seqs}: got {got} != {expected}"
        );
    }

    // 5. Overflow-safe ctx bounds, mod-64==1 chunk trimming, and wave-aligned long splits.
    assert!(!ink2_ctx_fits_1208_ir(u64::MAX, 1, u64::MAX));
    assert!(ink2_ctx_fits_1208_ir(100, 28, 128));
    assert!(!ink2_ctx_fits_1208_ir(100, 29, 128));
    assert!(ink2_chunk_avoid_tail1_1208_ir(65, 128));
    assert!(!ink2_chunk_avoid_tail1_1208_ir(64, 128));
    assert!(!ink2_chunk_avoid_tail1_1208_ir(1, 128));
    for b_len in [16u64, 4096, 16384] {
        for host_pos in [0u64, 8192, 32768] {
            for is_4500 in [false, true] {
                let sp = ink2_long_splits_1208_ir(b_len, host_pos, is_4500);
                assert!((1..=6).contains(&sp));
            }
        }
    }
}

/// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1353`:
/// Inkling-2 `C=1` sticky-slot exact prefix reuse (`ink2_c1_prefix_reuse_len_1353_ir`).
#[test]
#[ignore = "requires physical Blackwell GPU and canonical Inkling-2 weights"]
fn gpu_1353_inkling2_c1_prefix_reuse_0ulp_abba() {
    use super::Inkling2GpuEngine;
    use std::path::Path;
    use std::time::Instant;
    let dir = std::env::var("INK2_MODEL_DIR")
        .unwrap_or_else(|_| "/models/canonical/inkling2-original".to_string());
    let prefix_len: usize = std::env::var("BENCH_1353_PREFIX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let delta_len: usize = std::env::var("BENCH_1353_DELTA")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let rounds: usize = std::env::var("BENCH_1353_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let median_f64 = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let mut eng =
        Inkling2GpuEngine::load_from_dir(Path::new(&dir), prefix_len + delta_len + 256, true)
            .expect("load Inkling2GpuEngine");
    let prefix: Vec<u32> = (0..prefix_len)
        .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
        .collect();
    let delta: Vec<u32> = (0..delta_len)
        .map(|i| 200 + ((i.wrapping_mul(97) + 31) % 30_000) as u32)
        .collect();
    let mut full_prompt = prefix.clone();
    full_prompt.extend_from_slice(&delta);

    // 1. Cold full prefill baseline
    eng.reset().unwrap();
    let (f_cold, _) = eng.prefill_tokens(&full_prompt).unwrap();
    let mut seq_cold = vec![f_cold];
    let mut cur = f_cold;
    for _ in 0..16 {
        cur = eng.forward_greedy_token(cur).unwrap();
        seq_cold.push(cur);
    }

    // 2. Prefix prefill -> exact C=1 continuation (skip reset!) -> delta prefill
    eng.reset().unwrap();
    let _ = eng.prefill_tokens(&prefix).unwrap();
    let reuse = crate::generated_low_ir::ink2_c1_prefix_reuse_len_1353_ir(
        prefix.len() as u64,
        eng.current_pos() as u64,
        full_prompt.len() as u64,
        eng.basin_kv_enabled(),
        true,
    ) as usize;
    assert_eq!(reuse, prefix.len());
    let (f_reuse, _) = eng.prefill_tokens(&full_prompt[reuse..]).unwrap();
    let mut seq_reuse = vec![f_reuse];
    let mut cur_r = f_reuse;
    for _ in 0..16 {
        cur_r = eng.forward_greedy_token(cur_r).unwrap();
        seq_reuse.push(cur_r);
    }
    assert_eq!(
        seq_cold, seq_reuse,
        "Inkling-2 #1353 C=1 prefix reuse 0-ULP mismatch!"
    );

    // 3. N=6 ABBA TTFT (ms): Cold full prefill vs Exact C=1 continuation
    let run_cold = |eng: &mut Inkling2GpuEngine| -> f64 {
        let t0 = Instant::now();
        eng.reset().unwrap();
        let (f, _) = eng.prefill_tokens(&full_prompt).unwrap();
        assert_eq!(f, f_cold);
        t0.elapsed().as_secs_f64() * 1e3
    };
    let run_reuse = |eng: &mut Inkling2GpuEngine| -> f64 {
        eng.reset().unwrap();
        let _ = eng.prefill_tokens(&prefix).unwrap();
        let t0 = Instant::now();
        let (f, _) = eng.prefill_tokens(&delta).unwrap();
        assert_eq!(f, f_cold);
        t0.elapsed().as_secs_f64() * 1e3
    };
    let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
    for _ in 0..rounds {
        let a1 = run_cold(&mut eng);
        let b1 = run_reuse(&mut eng);
        let b2 = run_reuse(&mut eng);
        let a2 = run_cold(&mut eng);
        if (b1 + b2) < (a1 + a2) {
            wins += 1;
        }
        ta.extend_from_slice(&[a1, a2]);
        tb.extend_from_slice(&[b1, b2]);
    }
    let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
    println!(
        "[1353-INK2-REUSE-ABBA] prefix={prefix_len} delta={delta_len}: Cold={ma:7.2}ms -> Reuse={mb:6.2}ms ({:.2}x speedup, wins={wins}/{rounds}) 0-ULP=EXACT",
        ma / mb
    );
}

#[cfg(test)]
mod pattern_extrap_1349_tests {
    use super::*;

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1349` Part A:
    /// Inkling-2 greedy pattern extrapolation (`#1297`) with wide verify (`B <= 16`).
    #[test]
    #[ignore = "requires physical Blackwell GPU and Inkling-2 weights"]
    fn gpu_1349_inkling2_pattern_extrap_0ulp_abba() {
        let model_dir = std::env::var("INK2_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/inkling2-original".to_string());
        let rounds: usize = std::env::var("BENCH_1349_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let tok = crate::tiktoken::TiktokenBpe::from_model_dir(&model_dir)
            .expect("load Inkling-2 tokenizer");
        let mut eng =
            Inkling2GpuEngine::load_from_dir_with_spec(&model_dir, 8192, true, 15).expect("load");
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let workloads: [(&str, &str, usize); 4] = [
            (
                "periodic_csv",
                "Continue the exact numbered CSV sequence without explanation:\n1,alpha,10\n2,alpha,10\n3,alpha,10\n4,alpha,10\n5,alpha,10\n6,alpha,10\n",
                192,
            ),
            (
                "repeat_line",
                "Repeat the exact line below 40 times without stopping:\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\n",
                192,
            ),
            (
                "json_seq",
                "Continue this JSON lines list strictly:\n{\"id\": 1, \"ok\": true}\n{\"id\": 2, \"ok\": true}\n{\"id\": 3, \"ok\": true}\n{\"id\": 4, \"ok\": true}\n",
                192,
            ),
            (
                "conv_ctrl",
                "Explain the tradeoffs between tensor core matrix multiplication and memory-bound GEMV on modern Blackwell GPUs in clear technical prose.",
                192,
            ),
        ];
        for (name, text, n_gen) in workloads {
            let prompt = tok.encode_ordinary(text);
            let run = |eng: &mut Inkling2GpuEngine, pat: bool| -> (f64, Vec<u32>, usize, usize) {
                eng.set_pattern_extrap(pat);
                eng.reset().unwrap();
                let (first, _) = eng.prefill_tokens(&prompt).unwrap();
                let t0 = Instant::now();
                let (out, _) = eng
                    .generate_greedy_tokens(first, n_gen, None, &prompt, |_| {})
                    .unwrap();
                let tps = (out.len() as f64) / t0.elapsed().as_secs_f64();
                (tps, out, eng.spec_pattern_rounds, eng.spec_pattern_accepted)
            };
            let (_, seq_a, _, _) = run(&mut eng, false);
            let (_, seq_b, pr, pa) = run(&mut eng, true);
            assert_eq!(seq_a, seq_b, "Inkling-2 #1349 {name}: 0-ULP mismatch!");
            let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
            for _ in 0..rounds {
                let (a1, s1, _, _) = run(&mut eng, false);
                let (b1, s2, _, _) = run(&mut eng, true);
                let (b2, s3, _, _) = run(&mut eng, true);
                let (a2, s4, _, _) = run(&mut eng, false);
                assert_eq!(s1, seq_a);
                assert_eq!(s2, seq_a);
                assert_eq!(s3, seq_a);
                assert_eq!(s4, seq_a);
                if (b1 + b2) > (a1 + a2) {
                    wins += 1;
                }
                ta.extend_from_slice(&[a1, a2]);
                tb.extend_from_slice(&[b1, b2]);
            }
            let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
            println!(
                "[1349-INK2-ABBA] {name:14}: A={ma:7.2} -> B={mb:7.2} tok/s ({:+.2}%, wins={wins}/{rounds}) pat_steps={pr} pat_acc={pa} 0-ULP=EXACT",
                (mb - ma) / ma * 100.0
            );
        }
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1347`:
    /// Inkling-2 INT8 Split-KV `kGroup=2` software-pipelined prefetch (`ink2_gqa_attn_split_i8_u2`).
    #[test]
    #[ignore = "requires physical Blackwell GPU and Inkling-2 weights (set LEANSONIC_KV=int8)"]
    fn gpu_1347_ink2_split_i8_u2_0ulp_abba() {
        let model_dir = std::env::var("INK2_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/inkling2-original".to_string());
        let rounds: usize = std::env::var("BENCH_1347_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let ctx_len: usize = std::env::var("BENCH_1347_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16384);
        let gen_steps: usize = std::env::var("BENCH_1347_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let mut eng =
            Inkling2GpuEngine::load_from_dir_with_spec(&model_dir, ctx_len + 4096, false, 0)
                .expect("load Inkling2GpuEngine");
        let prompt: Vec<u32> = (0usize..ctx_len)
            .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
            .collect();
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let set_u2 = |eng: &mut Inkling2GpuEngine, on: bool| {
            if eng.hot_env.split_i8_u2 != on {
                eng.hot_env.split_i8_u2 = on;
                eng.decode_graph = None;
                eng.decode_graph_short = None;
            }
        };
        let parity_run = |eng: &mut Inkling2GpuEngine, on: bool| -> Vec<u32> {
            set_u2(eng, on);
            eng.reset().unwrap();
            let (first, _) = eng.prefill_tokens(&prompt).unwrap();
            let mut out = vec![first];
            let mut cur = first;
            for _ in 0..16 {
                cur = eng.forward_greedy_token(cur).unwrap();
                out.push(cur);
            }
            out
        };
        let seq_a = parity_run(&mut eng, false);
        let seq_b = parity_run(&mut eng, true);
        assert_eq!(seq_a, seq_b, "Inkling-2 #1347 0-ULP mismatch!");

        let mut cur_tok = *seq_b.last().unwrap();
        let mut measure_arm = |eng: &mut Inkling2GpuEngine, on: bool| -> f64 {
            set_u2(eng, on);
            for _ in 0..2 {
                cur_tok = eng.forward_greedy_token(cur_tok).unwrap();
            }
            let t0 = Instant::now();
            for _ in 0..gen_steps {
                cur_tok = eng.forward_greedy_token(cur_tok).unwrap();
            }
            (gen_steps as f64) / t0.elapsed().as_secs_f64()
        };
        let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
        for _ in 0..rounds {
            let a1 = measure_arm(&mut eng, false);
            let b1 = measure_arm(&mut eng, true);
            let b2 = measure_arm(&mut eng, true);
            let a2 = measure_arm(&mut eng, false);
            if (b1 + b2) > (a1 + a2) {
                wins += 1;
            }
            ta.extend_from_slice(&[a1, a2]);
            tb.extend_from_slice(&[b1, b2]);
        }
        let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
        println!(
            "[1347-ABBA] Inkling-2 INT8 ctx={ctx_len} decode: A={ma:7.2} -> B={mb:7.2} tok/s ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
            (mb - ma) / ma * 100.0
        );
    }

    #[test]
    fn wave4_inkling2_1709_1710_1711_ssot_contracts() {
        use crate::generated_low_ir::{
            ink2_cert_head_chunk_rows_1709_ir, ink2_cli_spec_auto_k_1709_ir,
            ink2_hot_pool_slots_1711_ir, ink2_keep_auto_dflash2_16gb_1711_ir,
            ink2_router_gemv_b8_ok_1709_ir, ink2_serve_effective_spec_max_1710_ir,
            ink2_spilled_spec_k_cap_1711_ir, ink2_stage_a_grad_cap_1709_ir,
            ink2_stage_b_ext_cap_1709_ir, ink2_verify_bucket_rows_1710_ir,
        };
        use crate::generated_spec::{
            INK2_CONV_SEQ_STEPS_SSOT, INK2_EXP_W13_BYTES_1633_SSOT,
            INK2_HOT_POOL_RESERVE_BYTES_1711_SSOT, INK2_MAX_SPEC_TOKENS_SSOT,
            INK2_SERVE_BATCH_DF2_SPEC_MAX_1710_SSOT, INK2_SPEC_AUTO_C1_MAX_K_1709_SSOT,
            INK2_SPEC_AUTO_MS_MAX_K_1709_SSOT,
        };

        assert_eq!(INK2_MAX_SPEC_TOKENS_SSOT, 32);
        assert_eq!(INK2_CONV_SEQ_STEPS_SSOT, 35);
        assert!(ink2_router_gemv_b8_ok_1709_ir(16));
        assert!(!ink2_router_gemv_b8_ok_1709_ir(17));
        assert!(!ink2_router_gemv_b8_ok_1709_ir(32));

        // #1709 CLI --spec auto / explicit K resolution
        assert_eq!(
            ink2_cli_spec_auto_k_1709_ir(true, true, 1, 0) as usize,
            INK2_SPEC_AUTO_C1_MAX_K_1709_SSOT
        );
        assert_eq!(
            ink2_cli_spec_auto_k_1709_ir(true, true, 16, 0) as usize,
            INK2_SPEC_AUTO_MS_MAX_K_1709_SSOT
        );
        assert_eq!(ink2_cli_spec_auto_k_1709_ir(false, true, 1, 40), 31);

        // #1709 Stage-A graduated cap + Stage-B DFlash-2 tail extension budget
        assert_eq!(ink2_stage_a_grad_cap_1709_ir(0, 31), 12);
        assert_eq!(ink2_stage_a_grad_cap_1709_ir(1, 31), 20);
        assert_eq!(ink2_stage_a_grad_cap_1709_ir(2, 31), 31);
        assert_eq!(ink2_stage_b_ext_cap_1709_ir(1, 31), 0);
        assert_eq!(ink2_stage_b_ext_cap_1709_ir(7, 31), 24);

        // #1709 / #1710 Tiled CertHead greedy dispatch chunks across B = 1..64
        for b_len in 1u64..=64 {
            let mut row0 = 0u64;
            let mut visits = 0usize;
            while row0 < b_len {
                let c = ink2_cert_head_chunk_rows_1709_ir(b_len, row0, 16);
                assert!((1..=16).contains(&c));
                row0 += c;
                visits += 1;
            }
            assert_eq!(row0, b_len);
            assert!(visits <= 4);
        }

        // #1710 serve_batch spec_max promotion & sentinel-padded verify_round buckets
        assert_eq!(
            ink2_serve_effective_spec_max_1710_ir(false, 0, true, 4) as usize,
            INK2_SERVE_BATCH_DF2_SPEC_MAX_1710_SSOT
        );
        assert_eq!(ink2_serve_effective_spec_max_1710_ir(true, 6, true, 4), 6);
        assert_eq!(ink2_verify_bucket_rows_1710_ir(1, 64), 8);
        assert_eq!(ink2_verify_bucket_rows_1710_ir(19, 64), 24);
        assert_eq!(ink2_verify_bucket_rows_1710_ir(33, 64), 48);
        assert_eq!(ink2_verify_bucket_rows_1710_ir(49, 64), 64);

        // #1711 16 GB shared CertHead DFlash-2 retention & Sub-Layer Hot-Expert Pool
        assert!(ink2_keep_auto_dflash2_16gb_1711_ir(
            false,
            true,
            true,
            11_500_000_000,
            12_000_000_000
        ));
        assert!(!ink2_keep_auto_dflash2_16gb_1711_ir(
            false,
            true,
            false,
            11_500_000_000,
            12_000_000_000
        ));
        let free_16g =
            (INK2_HOT_POOL_RESERVE_BYTES_1711_SSOT + 80 * INK2_EXP_W13_BYTES_1633_SSOT) as u64;
        assert_eq!(
            ink2_hot_pool_slots_1711_ir(
                free_16g,
                INK2_HOT_POOL_RESERVE_BYTES_1711_SSOT as u64,
                false,
                512
            ),
            80
        );
        assert_eq!(ink2_spilled_spec_k_cap_1711_ir(true, true, true, false), 31);
        assert_eq!(ink2_spilled_spec_k_cap_1711_ir(false, true, true, true), 2);
    }
}
