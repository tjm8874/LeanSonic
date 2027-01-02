//! `Qwen4-35B-A3B` Safetensors Weight Loading & VramBudgetLedger Placement (`#482`, `#505`, `#510`).
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use crate::cuda_ffi::{
    CudaContextHandle, DeviceArenaPlan, DeviceArenaPool, DeviceBuf, PinnedHostBuf,
    DEVICE_ARENA_DEFAULT_ALIGN,
};
use crate::flist_quant::build_flist_gauss_i8_lut;
use crate::safetensors::ShardedSafeTensors;
use crate::vram_admission::VramBudgetLedger;

use super::dense_quant::{
    load_or_build_quant_cache, resolve_dense_quant_profile, BlockQuantGpu, Q4DenseQuantProfile,
    QuantizedPlaneHost,
};
use super::*;

/// Borrowed `(suffix, dtype, shape, raw_bytes)` view of a single decoder-layer tensor (`#1773`).
pub type LayerTensorSlice<'a> = (&'a str, &'a str, &'a [usize], &'a [u8]);

/// Two-stage exact content-addressed layer weight deduplication (`#1773`):
/// - Stage 1 (`< 1 ms` on non-cloned checkpoints): groups layers by `(is_qsa, has_ple, tensor_count)`
///   and per-tensor `(suffix, dtype, shape, byte_len, edge_samples)` (first/mid/last 64 bytes).
/// - Stage 2 (only on Stage-1 collisions): verifies `100%` byte-for-byte equality across EVERY
///   sorted tensor of layer `l` vs earlier canonical layer `c < l`, gated by Lean 4
///   `can_alias_layer_weights_1773_ir`.
pub fn compute_canonical_weight_layers_from_slices(
    layer_tensors: &[Vec<LayerTensorSlice<'_>>],
    ple_layer_idx: Option<usize>,
    dedup_enabled: bool,
) -> Vec<usize> {
    let n = layer_tensors.len();
    let mut canon: Vec<usize> = (0..n).collect();
    if !dedup_enabled {
        return canon;
    }

    type EdgeSample = ([u8; 64], [u8; 64], [u8; 64]);
    let sample_edges = |data: &[u8]| -> EdgeSample {
        let mut first = [0u8; 64];
        let mut mid = [0u8; 64];
        let mut last = [0u8; 64];
        let len = data.len();
        if len > 0 {
            let f = len.min(64);
            first[..f].copy_from_slice(&data[..f]);
            let mid_start = (len / 2).saturating_sub(32);
            let m = (len - mid_start).min(64);
            mid[..m].copy_from_slice(&data[mid_start..mid_start + m]);
            let last_start = len.saturating_sub(64);
            let la = len - last_start;
            last[..la].copy_from_slice(&data[last_start..]);
        }
        (first, mid, last)
    };

    #[derive(PartialEq, Eq)]
    struct LayerStage1Sig<'a> {
        is_qsa: bool,
        has_ple: bool,
        entries: Vec<(&'a str, &'a str, &'a [usize], usize, EdgeSample)>,
    }

    let mut canonical_sigs: Vec<(usize, LayerStage1Sig<'_>)> = Vec::with_capacity(n);
    for (l, tensors) in layer_tensors.iter().enumerate() {
        let is_qsa = l % 4 == 3;
        let has_ple = ple_layer_idx == Some(l);
        if tensors.is_empty() || has_ple {
            continue;
        }
        let sig = LayerStage1Sig {
            is_qsa,
            has_ple,
            entries: tensors
                .iter()
                .map(|&(suf, dt, sh, data)| (suf, dt, sh, data.len(), sample_edges(data)))
                .collect(),
        };
        let mut matched_canon: Option<usize> = None;
        for &(c, ref csig) in &canonical_sigs {
            if *csig != sig {
                continue;
            }
            let exact_bytes_match = layer_tensors[c].len() == tensors.len()
                && layer_tensors[c]
                    .iter()
                    .zip(tensors.iter())
                    .all(|(a, b)| a.0 == b.0 && a.1 == b.1 && a.2 == b.2 && a.3 == b.3);
            if crate::generated_low_ir::can_alias_layer_weights_1773_ir(
                dedup_enabled,
                l as u64,
                c as u64,
                is_qsa,
                c % 4 == 3,
                has_ple,
                exact_bytes_match,
            ) {
                matched_canon = Some(c);
                break;
            }
        }
        if let Some(c) = matched_canon {
            canon[l] = c;
        } else {
            canonical_sigs.push((l, sig));
        }
    }
    canon
}

fn detect_canonical_weight_layers_1773(
    sharded: &ShardedSafeTensors,
    num_layers: usize,
    dedup_enabled: bool,
) -> Vec<usize> {
    if !dedup_enabled {
        return (0..num_layers).collect();
    }
    let mut per_layer_names: Vec<Vec<(String, String)>> = vec![Vec::new(); num_layers];
    for name in sharded.tensor_names() {
        if name.contains("visual") || name.starts_with("mtp.") {
            continue;
        }
        let rest = if let Some(r) = name.strip_prefix("model.language_model.layers.") {
            r
        } else if let Some(r) = name.strip_prefix("language_model.model.layers.") {
            r
        } else {
            continue;
        };
        let Some((idx_str, suffix)) = rest.split_once('.') else {
            continue;
        };
        let Ok(li) = idx_str.parse::<usize>() else {
            continue;
        };
        if li < num_layers {
            per_layer_names[li].push((suffix.to_string(), name.to_string()));
        }
    }
    for v in &mut per_layer_names {
        v.sort_by(|a, b| a.0.cmp(&b.0));
    }
    let mut views_storage: Vec<Vec<(&str, crate::safetensors::TensorView<'_>)>> =
        Vec::with_capacity(num_layers);
    for names in &per_layer_names {
        let mut lv = Vec::with_capacity(names.len());
        for (suf, full) in names {
            if let Some(tv) = sharded.get(full) {
                lv.push((suf.as_str(), tv));
            }
        }
        views_storage.push(lv);
    }
    let slices: Vec<Vec<LayerTensorSlice<'_>>> = views_storage
        .iter()
        .map(|lv| {
            lv.iter()
                .map(|(suf, tv)| (*suf, tv.dtype, tv.shape, tv.data))
                .collect()
        })
        .collect();
    compute_canonical_weight_layers_from_slices(&slices, Some(1), dedup_enabled)
}

/// Adopted Pareto-optimal default Dense/Shared/HC quantization profile (`#510`, `v2.8.0`):
/// `Preset A` (`Q8_128` GDN+QSA+Shared + `FP8_128` HC: `3.617 -> 1.886 GB/tok` `-47.8%`, `-1.62 GiB` VRAM,
/// `Mean KLD = 0.1334` [`+0.0030` vs BF16, `Top-1 = 83.07% == BF16`], `193.2 tok/s` Solo `+14.8%`,
/// `317–325 tok/s` Real-Code 2K Decode `+17%` over BF16). Override anytime with `--q4-dense-quant bf16`
/// (or `preset-b` / `preset-c`) or `LEANSONIC_Q4_DENSE_QUANT=bf16`.
pub const DEFAULT_AUTO_DENSE_PROFILE: Q4DenseQuantProfile = Q4DenseQuantProfile::preset_a_q8();

pub(crate) fn load_bf16_vram(
    pool: &mut DeviceArenaPool,
    st: &ShardedSafeTensors,
    name: &str,
) -> Result<DeviceBuf, String> {
    let tv = st
        .get(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    pool.from_host_bytes(tv.data)
}

pub(crate) fn load_dense(
    pool: &mut DeviceArenaPool,
    st: &ShardedSafeTensors,
    name: &str,
    use_q8: bool,
) -> Result<DenseWeight, String> {
    let owned_bf16: Option<(usize, usize, Vec<u16>)> = if st.get(name).is_some() {
        None
    } else {
        super::dense_quant::try_read_compressed_nvfp4_as_bf16(st, name)?
    };
    let (rows, cols, u16s, raw_bytes): (usize, usize, &[u16], &[u8]) = if let Some((r, c, ref v)) =
        owned_bf16
    {
        let bytes = unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 2) };
        (r, c, v.as_slice(), bytes)
    } else {
        let tv = st
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        (tv.shape[0], tv.shape[1], tv.as_u16_slice(), tv.data)
    };
    if !crate::generated_low_ir::gdn_qsa_dense_q8_enabled_1650_ir(use_q8) {
        return Ok(DenseWeight::Bf16(pool.from_host_bytes(raw_bytes)?));
    }
    let mut i8_buf = vec![0u8; rows * cols];
    let mut scales = vec![0.0f32; rows];
    let mut r = 0usize;
    while crate::generated_low_ir::gdn_qsa_weight_loop_continue_1650_ir(r as u64, rows as u64) {
        let row = &u16s[r * cols..(r + 1) * cols];
        let mut amax = 0.0f32;
        let mut ci = 0usize;
        while crate::generated_low_ir::gdn_qsa_weight_loop_continue_1650_ir(ci as u64, cols as u64)
        {
            let v = f32::from_bits((row[ci] as u32) << 16).abs();
            if v > amax {
                amax = v;
            }
            ci += 1;
        }
        let sc = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
        let inv = if amax > 1e-12 { 127.0 / amax } else { 0.0 };
        scales[r] = sc;
        let dst = &mut i8_buf[r * cols..(r + 1) * cols];
        let mut j = 0usize;
        while crate::generated_low_ir::gdn_qsa_weight_loop_continue_1650_ir(j as u64, cols as u64) {
            let v = f32::from_bits((row[j] as u32) << 16);
            dst[j] = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
            j += 1;
        }
        r += 1;
    }
    let data = pool.from_host_bytes(&i8_buf)?;
    let sc_bytes = unsafe { core::slice::from_raw_parts(scales.as_ptr().cast(), scales.len() * 4) };
    let scales_dev = pool.from_host_bytes(sc_bytes)?;
    Ok(DenseWeight::Q8 {
        data,
        scales: scales_dev,
    })
}

pub(crate) fn load_dense_profiled(
    pool: &mut DeviceArenaPool,
    st: &ShardedSafeTensors,
    name: &str,
    use_q8_row: bool,
    bq_cache: &BTreeMap<String, QuantizedPlaneHost>,
) -> Result<DenseWeight, String> {
    if let Some(q) = bq_cache.get(name) {
        return Ok(DenseWeight::BlockQuant(BlockQuantGpu::from_host_in_pool(
            pool, q,
        )?));
    }
    load_dense(pool, st, name, use_q8_row)
}

pub(crate) fn load_hc(
    pool: &mut DeviceArenaPool,
    st: &ShardedSafeTensors,
    prefix: &str,
    with_inj: bool,
    bq_cache: &BTreeMap<String, QuantizedPlaneHost>,
) -> Result<HyperConnGpu, String> {
    Ok(HyperConnGpu {
        hc_norm: load_bf16_vram(pool, st, &format!("{prefix}.hc_norm.weight"))?,
        mix_down: load_dense_profiled(
            pool,
            st,
            &format!("{prefix}.input_mix_weight_down.weight"),
            false,
            bq_cache,
        )?,
        mix_up: load_dense_profiled(
            pool,
            st,
            &format!("{prefix}.input_mix_weight_up.weight"),
            false,
            bq_cache,
        )?,
        block_inj: if with_inj {
            Some(load_bf16_vram(
                pool,
                st,
                &format!("{prefix}.block_inject_weight.weight"),
            )?)
        } else {
            None
        },
    })
}

/// Load-time cache of hot-path Qwen4 prefill/decode environment toggles (`#1224`, `#1350`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Q4HotEnv {
    pub pf_hc_bf16: bool,
    pub pf_stage: bool,
    pub pf_pool_coop: bool,
    pub pf_chunk_32g: bool,
    pub pf_w4a4_up_1term: bool,
    pub pf_gdn_bf16: bool,
    pub mtp_step_tau_override: Option<f32>,
    pub mtp_cum_tau_override: Option<f32>,
    pub suffix_burst_enabled: bool,
    pub suffix_batch_max_c: usize,
    pub prefill_early_stop: bool,
    pub qsa_prefetch_u4: bool,
    pub moe_resident_first: bool,
    pub qsa_fp4_tc: bool,
}

impl Q4HotEnv {
    pub fn from_env() -> Self {
        Self {
            pf_hc_bf16: std::env::var("LEANSONIC_Q4_PF_HC_BF16").ok().as_deref() != Some("0"),
            pf_stage: std::env::var("LEANSONIC_Q4_PF_STAGE").ok().as_deref() != Some("0"),
            pf_pool_coop: std::env::var("LEANSONIC_Q4_PF_POOL_COOP").ok().as_deref() != Some("0"),
            pf_chunk_32g: std::env::var("LEANSONIC_Q4_PF_CHUNK_32G").ok().as_deref() != Some("0"),
            pf_w4a4_up_1term: std::env::var("LEANSONIC_Q4_PF_W4A4_UP_1TERM")
                .ok()
                .as_deref()
                == Some("1"),
            pf_gdn_bf16: std::env::var("LEANSONIC_Q4_PF_GDN_BF16").ok().as_deref() != Some("0"),
            mtp_step_tau_override: std::env::var("LEANSONIC_MTP_STEP_TAU")
                .ok()
                .and_then(|s| s.parse::<f32>().ok()),
            mtp_cum_tau_override: std::env::var("LEANSONIC_MTP_TAU")
                .ok()
                .and_then(|s| s.parse::<f32>().ok()),
            suffix_burst_enabled: std::env::var("LEANSONIC_SUFFIX_BURST").ok().as_deref()
                != Some("0"),
            suffix_batch_max_c: std::env::var("LEANSONIC_SUFFIX_BATCH_MAX_C")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(32),
            prefill_early_stop: std::env::var("LEANSONIC_PREFILL_EARLY_STOP")
                .ok()
                .as_deref()
                != Some("0"),
            qsa_prefetch_u4: std::env::var("LEANSONIC_Q4_QSA_PREFETCH_U4")
                .ok()
                .as_deref()
                != Some("0"),
            moe_resident_first: std::env::var("LEANSONIC_Q4_MOE_RESIDENT_FIRST")
                .ok()
                .as_deref()
                != Some("0"),
            qsa_fp4_tc: std::env::var("LEANSONIC_QSA_FP4_TC")
                .map(|v| v != "0")
                .unwrap_or(true),
        }
    }
}

impl Qwen4GpuEngine {
    pub fn load_from_dir_with_cuda(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        force_q8_dense: Option<bool>,
        cuda_src: &str,
    ) -> Result<Self, String> {
        let planned_slots = std::env::var("LEANSONIC_SEQS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(1)
            .max(1);
        Self::load_from_dir_with_cuda_and_slots(
            dir,
            max_ctx,
            force_q8_dense,
            planned_slots,
            true,
            cuda_src,
        )
    }

    pub fn load_from_dir_with_cuda_and_slots(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        force_q8_dense: Option<bool>,
        planned_slots: usize,
        want_drafter: bool,
        cuda_src: &str,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let t0 = Instant::now();
        let ctx = CudaContextHandle::init(0)?;
        let fns = Q4Kernels::compile_from_src(&ctx, cuda_src)?;
        let sharded = ShardedSafeTensors::open_dir(dir)
            .map_err(|e| format!("open_dir {}: {e}", dir.display()))?;

        let kv_mode: i32 = std::env::var("LEANSONIC_KV")
            .ok()
            .map(|v| {
                let s = v.trim();
                if s.eq_ignore_ascii_case("nvfp4") || s.eq_ignore_ascii_case("fp4") {
                    2
                } else if s.eq_ignore_ascii_case("int8") || s.eq_ignore_ascii_case("fp8") {
                    1
                } else {
                    0
                }
            })
            .unwrap_or(0);

        let probe_tv = sharded
            .get("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight")
            .ok_or("missing L0 hc_norm.weight")?;
        let probe_u16 = probe_tv.as_u16_slice();
        let mean_probe: f32 = probe_u16
            .iter()
            .map(|&u| f32::from_bits((u as u32) << 16))
            .sum::<f32>()
            / (probe_u16.len().max(1) as f32);
        let zero_centered = if mean_probe < 0.5 { 1 } else { 0 };

        let num_layers = detect_q4_family_num_layers(dir);
        let dedup_enabled = std::env::var("LEANSONIC_Q4_DEDUP_LAYERS")
            .ok()
            .is_none_or(|v| {
                let s = v.trim();
                !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
            });
        let canonical_weight_layer =
            detect_canonical_weight_layers_1773(&sharded, num_layers, dedup_enabled);
        let unique_weight_layers = (0..num_layers)
            .filter(|&l| canonical_weight_layer[l] == l)
            .count();
        let num_qsa_layers = num_layers / 4;
        let num_gdn_layers = num_layers - num_qsa_layers;
        if !crate::generated_low_ir::gdn_qsa_layer_partition_valid_ir(
            num_layers as u64,
            num_gdn_layers as u64,
            num_qsa_layers as u64,
        ) {
            return Err(format!(
                "unsupported GDN+QSA layer partition: layers={num_layers} gdn={num_gdn_layers} qsa={num_qsa_layers}"
            ));
        }

        let is_flist = sharded
            .get("language_model.model.layers.0.mlp.switch_mlp.w13_weight.flist_v1.codes")
            .is_some();
        let is_compressed_nvfp4 = !is_flist
            && sharded
                .get("model.language_model.layers.0.mlp.experts.gate_up_proj.weight_packed")
                .is_some();
        let is_nvfp4 = is_compressed_nvfp4
            || (!is_flist
                && sharded
                    .get("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2")
                    .is_some());
        let is_fp8 = !is_flist
            && !is_nvfp4
            && sharded
                .get("model.language_model.layers.0.mlp.experts.0.gate_proj.weight")
                .is_some();
        let is_flist_3bpw = is_flist && {
            let mut sum_w13 = 0usize;
            let mut cnt_w13 = 0usize;
            for l in 0..num_layers {
                if let Some(tv) = sharded.get(&format!(
                    "language_model.model.layers.{l}.mlp.switch_mlp.w13_weight.flist_v1.codes"
                )) {
                    sum_w13 += tv.data.len();
                    cnt_w13 += 1;
                }
            }
            cnt_w13 > 0 && (sum_w13 / cnt_w13) < 250_000_000
        };
        // Auto-enable Q8 dense weights (`-2.14 GiB` VRAM, 2x faster INT8 dp4a/TC dense!) on 16 GB GPUs
        // AND for the `3.0 bpw` FLIST tier (`11.6 GiB` MoE + `2.35 GiB` Q8 dense = `13.95 GiB` base VRAM).
        // Issue #703 Track 1: On `<= 20 GiB` GPUs (`RTX 5070 Ti 16 GB` / `RTX 5060 Ti 16 GB`),
        // unify `Official NVFP4` onto `PresetA` (`Q8_128` Dense/Shared + `FP8_128` HC) + `Q8` `lm_head`
        // (`-509 MiB` VRAM, `Mean KLD < BF16`, native INT8 TC prefill).
        let (_, total_vram_start) = ctx.mem_info()?;
        let is_16gb_tier = total_vram_start <= 20 * (1024 * 1024 * 1024);
        let auto_profile = if is_nvfp4 {
            Q4DenseQuantProfile::preset_b_q8()
        } else {
            DEFAULT_AUTO_DENSE_PROFILE
        };
        let dense_quant_profile = match force_q8_dense {
            Some(_) => Q4DenseQuantProfile::bf16(),
            None => resolve_dense_quant_profile(auto_profile)?,
        };
        let use_q8_dense = force_q8_dense
            .unwrap_or((is_16gb_tier && is_nvfp4) || (is_flist && (is_flist_3bpw || is_16gb_tier)));
        let t_quant = Instant::now();
        let (bq_cache, bq_cache_hit) =
            load_or_build_quant_cache(dir, &sharded, dense_quant_profile, num_layers)?;
        let quant_secs = t_quant.elapsed().as_secs_f64();

        // Place embed_tokens (~970 MiB) in VRAM on >= 30 GiB GPUs (cutting Host RSS by -0.95 GiB
        // and removing PCIe latency on embed_hc4 / MTP / DFlash2), or HostPinned on <= 24 GiB GPUs.
        let embed_tv = sharded
            .get("model.language_model.embed_tokens.weight")
            .ok_or("missing embed_tokens.weight")?;
        let embed_in_vram = total_vram_start >= 30 * (1024 * 1024 * 1024);
        let embed_tokens = load_tier_buf(&ctx, embed_tv.data, embed_in_vram)?;

        let mut static_pool = DeviceArenaPool::new(&ctx);

        let final_hc = load_hc(
            &mut static_pool,
            &sharded,
            "model.language_model.hyper_connection_mixer",
            false,
            &bq_cache,
        )?;
        let lm_head = load_dense(&mut static_pool, &sharded, "lm_head.weight", use_q8_dense)?;

        let inv_f: Vec<f32> = (0..32)
            .map(|i| 10_000_000.0_f64.powf(-(2.0 * (i as f64)) / 64.0) as f32)
            .collect();
        let inv_freq32 = static_pool.from_host_bytes(unsafe {
            core::slice::from_raw_parts(inv_f.as_ptr().cast(), inv_f.len() * 4)
        })?;
        let lut_i8 = build_flist_gauss_i8_lut();
        let flist_lut = static_pool
            .from_host_bytes(unsafe { core::slice::from_raw_parts(lut_i8.as_ptr().cast(), 256) })?;

        // Compute exact per-layer MoE sizes (FLIST layers 0..3 are ~318 MiB while layers 4..39 are ~292 MiB;
        // using L0 for all 40 layers over-estimated VRAM by ~820 MiB and falsely spilled 1-2 layers on 16 GB GPUs!).
        let layer_moe_bytes: Vec<usize> = if is_flist {
            (0..num_layers)
                .map(|l| {
                    let p = format!("language_model.model.layers.{l}.mlp.switch_mlp");
                    sharded
                        .get(&format!("{p}.w13_weight.flist_v1.codes"))
                        .map(|v| v.data.len())
                        .unwrap_or(0)
                        + sharded
                            .get(&format!("{p}.w13_weight.flist_v1.shifts"))
                            .map(|v| v.data.len())
                            .unwrap_or(0)
                        + sharded
                            .get(&format!("{p}.w13_weight.flist_v1.scales"))
                            .map(|v| v.data.len())
                            .unwrap_or(0)
                        + sharded
                            .get(&format!("{p}.w2_weight.flist_v1.codes"))
                            .map(|v| v.data.len())
                            .unwrap_or(0)
                        + sharded
                            .get(&format!("{p}.w2_weight.flist_v1.shifts"))
                            .map(|v| v.data.len())
                            .unwrap_or(0)
                        + sharded
                            .get(&format!("{p}.w2_weight.flist_v1.scales"))
                            .map(|v| v.data.len())
                            .unwrap_or(0)
                })
                .collect()
        } else if is_nvfp4 {
            // 256 experts x (1024x1024 + 2048x256) U8 E2M1x2 + (1024x128 + 2048x32) U8 E4M3 + F32 sc2
            let per = Q4_EXP * (2 * Q4_MOE_FF * (Q4_D / 2) + Q4_D * (Q4_MOE_FF / 2))
                + Q4_EXP * (2 * Q4_MOE_FF * (Q4_D / 16) + Q4_D * (Q4_MOE_FF / 16))
                + Q4_EXP * 3 * 4;
            vec![per; num_layers]
        } else if is_fp8 {
            // 256 experts x (1024x2048 + 2048x512) U8 E4M3 + F32 128x128 block scales
            let per =
                Q4_EXP * (2 * Q4_MOE_FF * Q4_D + Q4_D * Q4_MOE_FF) + Q4_EXP * (8 * 16 + 16 * 4) * 4;
            vec![per; num_layers]
        } else {
            let p = "model.language_model.layers.0.mlp.experts";
            let per = sharded
                .get(&format!("{p}.gate_up_proj"))
                .map(|v| v.data.len())
                .unwrap_or(0)
                + sharded
                    .get(&format!("{p}.down_proj"))
                    .map(|v| v.data.len())
                    .unwrap_or(0);
            vec![per; num_layers]
        };
        let avg_moe_bytes = layer_moe_bytes
            .iter()
            .copied()
            .sum::<usize>()
            .div_ceil(num_layers);

        // Load non-MoE layer weights + KV caches first so `free_vram` reflects exact remaining VRAM.
        // Pre-plan all 10 QSA `idx_block_k` (`1.004 MiB` at `16K` ctx) + any `> 1 MiB` non-2MiB
        // `index_qk_proj` (`1.25 MiB` Q8 / `2.50 MiB` BF16) in ONE exact 2-pass `DeviceArenaPlan`
        // (zero tail slack, #772).
        let bkv_cfg = bounded_kv::resolve_qwen4_bounded_kv(max_ctx)?;
        let qsa_kv_cap = bkv_cfg.map_or(max_ctx, |(_, cap)| cap);
        let max_idx_blocks_qsa = (qsa_kv_cap >> 2) + 16;
        let idx_block_k_bytes = max_idx_blocks_qsa * 128 * 2;
        // Decide once, before any graph capture or device upload. Never keep a
        // second copy for verification. Unsupported opt-ins fail at load time.
        let shared_q6 = std::env::var("LEANSONIC_Q4_ADAPTIVE_Q6").as_deref() == Ok("1");
        let mut share_plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let mut share_ids = BTreeMap::new();
        if shared_q6 {
            if !matches!(kv_mode, 1 | 2) || ctx.compute_capability().is_none_or(|(maj, _)| maj < 12)
            {
                return Err("adaptive Q6 requires Blackwell sm_120+ and INT8/NVFP4 KV".into());
            }
            for (name, q) in bq_cache.iter() {
                if q.fmt != dense_quant::Q4DenseFmt::Q6
                    || !(name.contains(".linear_attn.") || name.contains(".self_attn."))
                {
                    continue;
                }
                let input = q.cols == 2048 && matches!(q.rows, 512 | 640 | 4096 | 8192);
                let output = q.cols == 4096 && q.rows == 2048;
                if input || output {
                    share_ids.insert(
                        name.clone(),
                        share_plan.reserve(q.rows * (q.cols / 128) * 98)?,
                    );
                }
            }
            if share_ids.len() != 140 {
                return Err(format!("unexpected Q6 plane count {}", share_ids.len()));
            }
        }
        let mut share_arena = share_plan.build_zeroed(&ctx)?;
        let mut qsa_idx_plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let mut qsa_idx_ids = Vec::with_capacity(num_qsa_layers);
        let mut qsa_idx_proj_ids: Vec<Option<crate::cuda_ffi::ArenaSliceId>> =
            vec![None; num_layers];
        let use_vmm_cow = bkv_cfg.is_none()
            && std::env::var("LEANSONIC_VMM_COW_KV").ok().as_deref() != Some("0")
            && ctx.vmm_granule_bytes().is_some();
        let vmm_gran = if use_vmm_cow {
            ctx.vmm_granule_bytes()
        } else {
            None
        };
        let qsa_q8_1567_active = bkv_cfg.is_none()
            && qsa_kv_cap >= crate::generated_spec::QSA_DEC_Q8_MIN_BLOCKS_1567_SSOT * 4;
        let vmm_idx_block_k =
            !qsa_q8_1567_active && vmm_gran.is_some_and(|g| idx_block_k_bytes >= g);
        for (l, proj_slot) in qsa_idx_proj_ids.iter_mut().enumerate() {
            if l % 4 != 3 {
                continue;
            }
            if !vmm_idx_block_k && !qsa_q8_1567_active {
                qsa_idx_ids.push(qsa_idx_plan.reserve(idx_block_k_bytes)?);
            }
            if canonical_weight_layer[l] < l {
                continue;
            }
            let idx_proj_name =
                format!("model.language_model.layers.{l}.self_attn.indexer.index_qk_proj.weight");
            if share_ids.contains_key(&idx_proj_name) {
                continue;
            }
            if let Some(q) = bq_cache.get(&idx_proj_name) {
                if q.main.len() > crate::cuda_ffi::CUDA_DRIVER_SUBALLOC_MAX_BYTES
                    && !q
                        .main
                        .len()
                        .is_multiple_of(crate::cuda_ffi::CUDA_PHYS_GRANULE_BYTES)
                {
                    *proj_slot = Some(qsa_idx_plan.reserve(q.main.len())?);
                }
            } else if let Some(tv) = sharded.get(&idx_proj_name) {
                let sz = if use_q8_dense {
                    tv.shape[0] * tv.shape[1]
                } else {
                    tv.data.len()
                };
                if sz > crate::cuda_ffi::CUDA_DRIVER_SUBALLOC_MAX_BYTES
                    && !sz.is_multiple_of(crate::cuda_ffi::CUDA_PHYS_GRANULE_BYTES)
                {
                    *proj_slot = Some(qsa_idx_plan.reserve(sz)?);
                }
            }
        }
        let mut qsa_idx_arena = qsa_idx_plan.build_zeroed(&ctx)?;
        let mut qsa_idx_iter = qsa_idx_ids.into_iter();

        let mut attn_hcs: Vec<HyperConnGpu> = Vec::with_capacity(num_layers);
        let mut mlp_hcs: Vec<HyperConnGpu> = Vec::with_capacity(num_layers);
        let mut ples: Vec<Option<PleGpu>> = Vec::with_capacity(num_layers);
        let mut attns: Vec<AttnLayerGpu> = Vec::with_capacity(num_layers);
        let mut routers: Vec<DeviceBuf> = Vec::with_capacity(num_layers);
        let mut sh_gs: Vec<DenseWeight> = Vec::with_capacity(num_layers);
        let mut sh_us: Vec<DenseWeight> = Vec::with_capacity(num_layers);
        let mut sh_ds: Vec<DenseWeight> = Vec::with_capacity(num_layers);
        let mut sh_gates: Vec<DeviceBuf> = Vec::with_capacity(num_layers);

        for (l, qsa_proj_slot) in qsa_idx_proj_ids.iter_mut().enumerate() {
            let c = canonical_weight_layer[l];
            if c < l {
                // Issue `#1773`: Zero-copy read-only weight aliasing from canonical layer `c < l`
                // while allocating strictly disjoint mutable recurrent/KV states for logical layer `l`!
                let ahc = attn_hcs[c].alias_readonly_shared()?;
                attn_hcs.push(ahc);
                let mhc = mlp_hcs[c].alias_readonly_shared()?;
                mlp_hcs.push(mhc);
                ples.push(None);
                if l % 4 != 3 {
                    let AttnLayerGpu::Gdn {
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_a,
                        in_proj_b,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                        ..
                    } = &mut attns[c]
                    else {
                        return Err(format!("layer dedup GDN/QSA mismatch: l={l}, c={c}"));
                    };
                    let gdn_alias = AttnLayerGpu::Gdn {
                        in_proj_qkv: in_proj_qkv.alias_readonly_shared()?,
                        in_proj_z: in_proj_z.alias_readonly_shared()?,
                        in_proj_a: in_proj_a.alias_readonly_shared()?,
                        in_proj_b: in_proj_b.alias_readonly_shared()?,
                        conv_w: conv_w.alias_readonly_shared()?,
                        a_log: a_log.alias_readonly_shared()?,
                        dt_bias: dt_bias.alias_readonly_shared()?,
                        norm_w: norm_w.alias_readonly_shared()?,
                        out_proj: out_proj.alias_readonly_shared()?,
                        conv_state: static_pool.alloc_zeroed(4 * 8192 * 4)?,
                        ssm_state: static_pool.alloc_zeroed(32 * 128 * 128 * 4)?,
                    };
                    attns.push(gdn_alias);
                } else {
                    let kv_bytes = match kv_mode {
                        2 => qsa_kv_cap * 2 * 128,
                        1 => qsa_kv_cap * 2 * 256,
                        _ => qsa_kv_cap * 2 * 256 * 2,
                    };
                    let alloc_qsa_kv =
                        |pool: &mut DeviceArenaPool, bytes: usize| -> Result<DeviceBuf, String> {
                            if use_vmm_cow && vmm_gran.is_some_and(|g| bytes >= g) {
                                DeviceBuf::alloc_vmm_cow_reserved(&ctx, bytes)
                            } else {
                                pool.alloc_zeroed(bytes)
                            }
                        };
                    let (k_scales, v_scales) = match kv_mode {
                        2 => (
                            Some(alloc_qsa_kv(&mut static_pool, qsa_kv_cap * 2 * 8 * 2)?),
                            Some(alloc_qsa_kv(&mut static_pool, qsa_kv_cap * 2 * 8 * 2)?),
                        ),
                        1 => (
                            Some(alloc_qsa_kv(&mut static_pool, qsa_kv_cap * 2 * 2)?),
                            Some(alloc_qsa_kv(&mut static_pool, qsa_kv_cap * 2 * 2)?),
                        ),
                        _ => (None, None),
                    };
                    let AttnLayerGpu::Qsa {
                        q_proj,
                        k_proj,
                        v_proj,
                        q_norm,
                        k_norm,
                        o_proj,
                        index_qk_proj,
                        idx_q_norm,
                        idx_k_norm,
                        ..
                    } = &mut attns[c]
                    else {
                        return Err(format!("layer dedup QSA/GDN mismatch: l={l}, c={c}"));
                    };
                    let qsa_alias = AttnLayerGpu::Qsa {
                        q_proj: q_proj.alias_readonly_shared()?,
                        k_proj: k_proj.alias_readonly_shared()?,
                        v_proj: v_proj.alias_readonly_shared()?,
                        q_norm: q_norm.alias_readonly_shared()?,
                        k_norm: k_norm.alias_readonly_shared()?,
                        o_proj: o_proj.alias_readonly_shared()?,
                        k_cache: alloc_qsa_kv(&mut static_pool, kv_bytes)?,
                        v_cache: alloc_qsa_kv(&mut static_pool, kv_bytes)?,
                        k_scales,
                        v_scales,
                        index_qk_proj: index_qk_proj
                            .as_mut()
                            .map(DenseWeight::alias_readonly_shared)
                            .transpose()?,
                        idx_q_norm: idx_q_norm
                            .as_mut()
                            .map(DeviceBuf::alias_readonly_shared)
                            .transpose()?,
                        idx_k_norm: idx_k_norm
                            .as_mut()
                            .map(DeviceBuf::alias_readonly_shared)
                            .transpose()?,
                        idx_raw_k_ring: static_pool.alloc_zeroed(4 * 128 * 4)?,
                        idx_block_k: if qsa_q8_1567_active {
                            DeviceBuf::alloc_host_mapped_zeroed(&ctx, idx_block_k_bytes)?
                        } else if vmm_idx_block_k {
                            DeviceBuf::alloc_vmm_cow_reserved(&ctx, idx_block_k_bytes)?
                        } else {
                            qsa_idx_arena.take(qsa_idx_iter.next().expect("QSA layers"))
                        },
                    };
                    attns.push(qsa_alias);
                }
                let r = routers[c].alias_readonly_shared()?;
                routers.push(r);
                let sg = sh_gs[c].alias_readonly_shared()?;
                sh_gs.push(sg);
                let su = sh_us[c].alias_readonly_shared()?;
                sh_us.push(su);
                let sd = sh_ds[c].alias_readonly_shared()?;
                sh_ds.push(sd);
                let sgt = sh_gates[c].alias_readonly_shared()?;
                sh_gates.push(sgt);
                continue;
            }
            let lp = format!("model.language_model.layers.{l}");
            attn_hcs.push(load_hc(
                &mut static_pool,
                &sharded,
                &format!("{lp}.attn_hyper_connection"),
                true,
                &bq_cache,
            )?);
            mlp_hcs.push(load_hc(
                &mut static_pool,
                &sharded,
                &format!("{lp}.mlp_hyper_connection"),
                true,
                &bq_cache,
            )?);

            if l == 1 {
                let pp = format!("{lp}.ple");
                let mult_v = sharded
                    .require(
                        &format!("{pp}.ple_embedding.layer_multipliers"),
                        "I64",
                        &[3],
                    )
                    .to_i64_vec();
                let sizes_v = sharded
                    .require(
                        &format!("{pp}.ple_embedding.ngram_heads_vocab_sizes"),
                        "I64",
                        &[16],
                    )
                    .to_i64_vec();
                let offs_v = sharded
                    .require(
                        &format!("{pp}.ple_embedding.ngram_heads_offsets"),
                        "I64",
                        &[16],
                    )
                    .to_i64_vec();
                let mut multipliers = [0i64; 3];
                let mut head_sizes = [0i64; 16];
                let mut head_offsets = [0i64; 16];
                multipliers.copy_from_slice(&mult_v);
                head_sizes.copy_from_slice(&sizes_v);
                head_offsets.copy_from_slice(&offs_v);
                let ngram_scale = sharded
                    .get(&format!("{pp}.ple_embedding.ngram_embedding.weight_scale"))
                    .map(|tv| match tv.dtype {
                        "BF16" => {
                            let bits = u16::from_le_bytes([tv.data[0], tv.data[1]]);
                            f32::from_bits((bits as u32) << 16)
                        }
                        "F32" => {
                            f32::from_le_bytes([tv.data[0], tv.data[1], tv.data[2], tv.data[3]])
                        }
                        _ => 1.0f32,
                    })
                    .unwrap_or(1.0f32);
                let shard_keys: Vec<String> = (0..Q4_PLE_SHARDS)
                    .map(|s| {
                        format!(
                            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
                        )
                    })
                    .collect();
                let mut fp8_lut = [0.0f32; 256];
                for (b, slot) in fp8_lut.iter_mut().enumerate() {
                    *slot = fp8_e4m3_to_f32(b as u8) * ngram_scale;
                }
                let ssd_cfg = crate::engram_ssd::EngramSsdConfig::from_env_checked()?;
                if ssd_cfg.source_dir.is_some() && !ssd_cfg.enabled {
                    return Err(
                        "LEANSONIC_ENGRAM_SSD_SOURCE / --engram-ssd-source requires --engram-ssd"
                            .to_string(),
                    );
                }
                let ssd_store = if ssd_cfg.enabled {
                    let mut specs = Vec::with_capacity(shard_keys.len());
                    let external_source = ssd_cfg.source_dir.is_some();
                    if let Some(ref src_dir) = ssd_cfg.source_dir {
                        // Fail-closed metadata parity check against main model when metadata keys
                        // exist in the external Engram source directory (#838).
                        let check_i64_meta = |meta_key: &str,
                                              expected: &[i64]|
                         -> Result<(), String> {
                            if let Some((dtype, shape, raw)) =
                                crate::safetensors::read_small_tensor_from_dir(src_dir, meta_key)
                                    .map_err(|e| {
                                        format!(
                                            "failed reading `{meta_key}` from --engram-ssd-source {}: {e}",
                                            src_dir.display()
                                        )
                                    })?
                            {
                                if dtype != "I64" || shape != [expected.len()] || raw.len() != expected.len() * 8 {
                                    return Err(format!(
                                        "--engram-ssd-source `{meta_key}` shape/dtype mismatch: got ({dtype}, {shape:?}), expected (I64, [{}])",
                                        expected.len()
                                    ));
                                }
                                let actual: Vec<i64> = raw
                                    .chunks_exact(8)
                                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                                    .collect();
                                if actual.as_slice() != expected {
                                    return Err(format!(
                                        "--engram-ssd-source `{meta_key}` values differ from main weights"
                                    ));
                                }
                            }
                            Ok(())
                        };
                        check_i64_meta(
                            &format!("{pp}.ple_embedding.layer_multipliers"),
                            &multipliers,
                        )?;
                        check_i64_meta(
                            &format!("{pp}.ple_embedding.ngram_heads_vocab_sizes"),
                            &head_sizes,
                        )?;
                        check_i64_meta(
                            &format!("{pp}.ple_embedding.ngram_heads_offsets"),
                            &head_offsets,
                        )?;

                        let locs = crate::safetensors::resolve_tensor_locations_from_dir(
                            src_dir,
                            &shard_keys,
                        )
                        .map_err(|e| {
                            format!(
                                "failed resolving Engram shards in --engram-ssd-source {}: {e}",
                                src_dir.display()
                            )
                        })?;
                        for (idx, loc) in locs.into_iter().enumerate() {
                            let is_fp8 = match loc.dtype.as_str() {
                                "F8_E4M3" => true,
                                "BF16" => false,
                                other => {
                                    return Err(format!(
                                        "--engram-ssd-source shard {idx} unsupported dtype `{other}` (expected BF16 or F8_E4M3)"
                                    ));
                                }
                            };
                            if loc.shape != [Q4_PLE_SHARD_ROWS as usize, 128] {
                                return Err(format!(
                                    "--engram-ssd-source shard {idx} shape {:?} != [{}, 128]",
                                    loc.shape, Q4_PLE_SHARD_ROWS
                                ));
                            }
                            specs.push(crate::engram_ssd::EngramShardSpec {
                                path: loc.path,
                                tensor_file_offset: loc.file_offset,
                                tensor_byte_len: loc.byte_len,
                                row_bytes: if is_fp8 { 128 } else { 256 },
                                is_fp8,
                            });
                        }
                        crate::engram_ssd::validate_engram_shard_specs(
                            &specs,
                            Q4_PLE_SHARDS,
                            Q4_PLE_SHARD_ROWS as usize,
                        )?;
                        // If the external source itself is FP8 with its own `weight_scale`, refresh `fp8_lut`.
                        if specs[0].is_fp8 {
                            if let Some((dtype, _shape, raw)) =
                                crate::safetensors::read_small_tensor_from_dir(
                                    src_dir,
                                    &format!("{pp}.ple_embedding.ngram_embedding.weight_scale"),
                                )
                                .map_err(|e| format!("read external weight_scale: {e}"))?
                            {
                                let ext_scale = match dtype.as_str() {
                                    "BF16" if raw.len() >= 2 => {
                                        let bits = u16::from_le_bytes([raw[0], raw[1]]);
                                        f32::from_bits((bits as u32) << 16)
                                    }
                                    "F32" if raw.len() >= 4 => {
                                        f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
                                    }
                                    _ => ngram_scale,
                                };
                                for (b, slot) in fp8_lut.iter_mut().enumerate() {
                                    *slot = fp8_e4m3_to_f32(b as u8) * ext_scale;
                                }
                            }
                        }
                    } else {
                        for k in &shard_keys {
                            let (path, off, len, dtype) = sharded
                                .tensor_file_location(k)
                                .ok_or_else(|| format!("missing Engram shard location for {k}"))?;
                            let is_fp8 = dtype == "F8_E4M3";
                            specs.push(crate::engram_ssd::EngramShardSpec {
                                path,
                                tensor_file_offset: off,
                                tensor_byte_len: len,
                                row_bytes: if is_fp8 { 128 } else { 256 },
                                is_fp8,
                            });
                        }
                        crate::engram_ssd::validate_engram_shard_specs(
                            &specs,
                            Q4_PLE_SHARDS,
                            Q4_PLE_SHARD_ROWS as usize,
                        )?;
                    }
                    let dtype_label = if specs[0].is_fp8 { "F8_E4M3" } else { "BF16" };
                    let store = crate::engram_ssd::EngramSsdStore::open(specs, ssd_cfg.cache_mib)?;
                    eprintln!(
                        "[Qwen4EngramSSD] Enabled --engram-ssd (O_DIRECT={}, cache_mib={} MiB, row_bytes={} B, dtype={}, shards={}, external_source={})",
                        store.any_odirect_active(),
                        ssd_cfg.cache_mib,
                        store.row_bytes(),
                        dtype_label,
                        shard_keys.len(),
                        external_source
                    );
                    Some(store)
                } else {
                    None
                };
                ples.push(Some(PleGpu {
                    key_proj: load_bf16_vram(
                        &mut static_pool,
                        &sharded,
                        &format!("{pp}.key_proj.weight"),
                    )?,
                    value_proj: load_bf16_vram(
                        &mut static_pool,
                        &sharded,
                        &format!("{pp}.value_proj.weight"),
                    )?,
                    norm_key: load_bf16_vram(
                        &mut static_pool,
                        &sharded,
                        &format!("{pp}.norm_key.weight"),
                    )?,
                    norm_query: load_bf16_vram(
                        &mut static_pool,
                        &sharded,
                        &format!("{pp}.norm_query.weight"),
                    )?,
                    norm_conv: load_bf16_vram(
                        &mut static_pool,
                        &sharded,
                        &format!("{pp}.norm_conv.weight"),
                    )?,
                    conv_w: load_bf16_vram(
                        &mut static_pool,
                        &sharded,
                        &format!("{pp}.conv1d.weight"),
                    )?,
                    conv_hist4: static_pool.alloc_zeroed(4 * Q4_HC_D * 4)?,
                    multipliers,
                    head_sizes,
                    head_offsets,
                    shard_keys,
                    fp8_lut,
                    ssd_store,
                    quant_table: None,
                }));
            } else {
                ples.push(None);
            }

            let mut load_attn = |pool: &mut DeviceArenaPool,
                                 st: &ShardedSafeTensors,
                                 name: &str,
                                 use_q8: bool,
                                 cache: &BTreeMap<String, QuantizedPlaneHost>|
             -> Result<DenseWeight, String> {
                if let Some(id) = share_ids.remove(name) {
                    let q = &cache[name];

                    let packed = dense_quant::reorder_q6(q);
                    let owner = std::sync::Arc::new(share_arena.take(id));
                    owner.copy_from_host_bytes(&packed)?;
                    let n = q.main.len() + q.aux.len();
                    let main = DeviceBuf::subslice(&owner, 0, n)?;
                    let scales_f16 = DeviceBuf::subslice(&owner, n, q.scales_f16.len() * 2)?;
                    return Ok(DenseWeight::BlockQuant(BlockQuantGpu {
                        shared_q6: true,
                        fmt: q.fmt,
                        main,
                        aux: None,
                        scales_f16,
                    }));
                }
                load_dense_profiled(pool, st, name, use_q8, cache)
            };
            if l % 4 != 3 {
                let ap = format!("{lp}.linear_attn");
                attns.push(AttnLayerGpu::Gdn {
                    in_proj_qkv: load_attn(
                        &mut static_pool,
                        &sharded,
                        &format!("{ap}.in_proj_qkv.weight"),
                        use_q8_dense,
                        &bq_cache,
                    )?,
                    in_proj_z: load_attn(
                        &mut static_pool,
                        &sharded,
                        &format!("{ap}.in_proj_z.weight"),
                        use_q8_dense,
                        &bq_cache,
                    )?,
                    in_proj_a: load_bf16_vram(
                        &mut static_pool,
                        &sharded,
                        &format!("{ap}.in_proj_a.weight"),
                    )?,
                    in_proj_b: load_bf16_vram(
                        &mut static_pool,
                        &sharded,
                        &format!("{ap}.in_proj_b.weight"),
                    )?,
                    conv_w: load_bf16_vram(
                        &mut static_pool,
                        &sharded,
                        &format!("{ap}.conv1d.weight"),
                    )?,
                    a_log: load_bf16_vram(&mut static_pool, &sharded, &format!("{ap}.A_log"))?,
                    dt_bias: load_bf16_vram(&mut static_pool, &sharded, &format!("{ap}.dt_bias"))?,
                    norm_w: load_bf16_vram(
                        &mut static_pool,
                        &sharded,
                        &format!("{ap}.norm.weight"),
                    )?,
                    out_proj: load_attn(
                        &mut static_pool,
                        &sharded,
                        &format!("{ap}.out_proj.weight"),
                        use_q8_dense,
                        &bq_cache,
                    )?,
                    conv_state: static_pool.alloc_zeroed(4 * 8192 * 4)?,
                    ssm_state: static_pool.alloc_zeroed(32 * 128 * 128 * 4)?,
                });
            } else {
                let sp = format!("{lp}.self_attn");
                let kv_bytes = match kv_mode {
                    2 => qsa_kv_cap * 2 * 128,
                    1 => qsa_kv_cap * 2 * 256,
                    _ => qsa_kv_cap * 2 * 256 * 2,
                };
                let alloc_qsa_kv =
                    |pool: &mut DeviceArenaPool, bytes: usize| -> Result<DeviceBuf, String> {
                        if use_vmm_cow && vmm_gran.is_some_and(|g| bytes >= g) {
                            DeviceBuf::alloc_vmm_cow_reserved(&ctx, bytes)
                        } else {
                            pool.alloc_zeroed(bytes)
                        }
                    };
                let (k_scales, v_scales) = match kv_mode {
                    2 => (
                        Some(alloc_qsa_kv(&mut static_pool, qsa_kv_cap * 2 * 8 * 2)?),
                        Some(alloc_qsa_kv(&mut static_pool, qsa_kv_cap * 2 * 8 * 2)?),
                    ),
                    1 => (
                        Some(alloc_qsa_kv(&mut static_pool, qsa_kv_cap * 2 * 2)?),
                        Some(alloc_qsa_kv(&mut static_pool, qsa_kv_cap * 2 * 2)?),
                    ),
                    _ => (None, None),
                };
                let idx_proj_name = format!("{sp}.indexer.index_qk_proj.weight");
                let (index_qk_proj, idx_q_norm, idx_k_norm) =
                    if sharded.get(&idx_proj_name).is_some() {
                        let proj = if let Some(main_id) = qsa_proj_slot.take() {
                            if let Some(q) = bq_cache.get(&idx_proj_name) {
                                let main = qsa_idx_arena.take(main_id);
                                main.copy_from_host_bytes(&q.main)?;
                                let aux = if q.aux.is_empty() {
                                    None
                                } else {
                                    Some(static_pool.from_host_bytes(&q.aux)?)
                                };
                                let sc_bytes = unsafe {
                                    core::slice::from_raw_parts(
                                        q.scales_f16.as_ptr().cast::<u8>(),
                                        q.scales_f16.len() * 2,
                                    )
                                };
                                let scales_f16 = static_pool.from_host_bytes(sc_bytes)?;
                                DenseWeight::BlockQuant(BlockQuantGpu {
                                    shared_q6: false,
                                    fmt: q.fmt,
                                    main,
                                    aux,
                                    scales_f16,
                                })
                            } else {
                                let main = qsa_idx_arena.take(main_id);
                                let tv = sharded.get(&idx_proj_name).unwrap();
                                if !use_q8_dense {
                                    main.copy_from_host_bytes(tv.data)?;
                                    DenseWeight::Bf16(main)
                                } else {
                                    drop(main);
                                    load_dense(&mut static_pool, &sharded, &idx_proj_name, true)?
                                }
                            }
                        } else {
                            load_attn(
                                &mut static_pool,
                                &sharded,
                                &idx_proj_name,
                                use_q8_dense,
                                &bq_cache,
                            )?
                        };
                        (
                            Some(proj),
                            Some(load_bf16_vram(
                                &mut static_pool,
                                &sharded,
                                &format!("{sp}.indexer.q_layernorm.weight"),
                            )?),
                            Some(load_bf16_vram(
                                &mut static_pool,
                                &sharded,
                                &format!("{sp}.indexer.k_layernorm.weight"),
                            )?),
                        )
                    } else {
                        (None, None, None)
                    };
                let _max_idx_blocks = (max_ctx >> 2) + 16;
                attns.push(AttnLayerGpu::Qsa {
                    q_proj: load_attn(
                        &mut static_pool,
                        &sharded,
                        &format!("{sp}.q_proj.weight"),
                        use_q8_dense,
                        &bq_cache,
                    )?,
                    k_proj: load_attn(
                        &mut static_pool,
                        &sharded,
                        &format!("{sp}.k_proj.weight"),
                        use_q8_dense,
                        &bq_cache,
                    )?,
                    v_proj: load_attn(
                        &mut static_pool,
                        &sharded,
                        &format!("{sp}.v_proj.weight"),
                        use_q8_dense,
                        &bq_cache,
                    )?,
                    q_norm: load_bf16_vram(
                        &mut static_pool,
                        &sharded,
                        &format!("{sp}.q_norm.weight"),
                    )?,
                    k_norm: load_bf16_vram(
                        &mut static_pool,
                        &sharded,
                        &format!("{sp}.k_norm.weight"),
                    )?,
                    o_proj: load_attn(
                        &mut static_pool,
                        &sharded,
                        &format!("{sp}.o_proj.weight"),
                        use_q8_dense,
                        &bq_cache,
                    )?,
                    k_cache: alloc_qsa_kv(&mut static_pool, kv_bytes)?,
                    v_cache: alloc_qsa_kv(&mut static_pool, kv_bytes)?,
                    k_scales,
                    v_scales,
                    index_qk_proj,
                    idx_q_norm,
                    idx_k_norm,
                    idx_raw_k_ring: static_pool.alloc_zeroed(4 * 128 * 4)?,
                    idx_block_k: if qsa_q8_1567_active {
                        DeviceBuf::alloc_host_mapped_zeroed(&ctx, idx_block_k_bytes)?
                    } else if vmm_idx_block_k {
                        DeviceBuf::alloc_vmm_cow_reserved(&ctx, idx_block_k_bytes)?
                    } else {
                        qsa_idx_arena.take(qsa_idx_iter.next().expect("10 QSA layers"))
                    },
                });
            }

            routers.push(load_bf16_vram(
                &mut static_pool,
                &sharded,
                &format!("{lp}.mlp.gate.weight"),
            )?);
            sh_gs.push(load_dense_profiled(
                &mut static_pool,
                &sharded,
                &format!("{lp}.mlp.shared_expert.gate_proj.weight"),
                use_q8_dense,
                &bq_cache,
            )?);
            sh_us.push(load_dense_profiled(
                &mut static_pool,
                &sharded,
                &format!("{lp}.mlp.shared_expert.up_proj.weight"),
                use_q8_dense,
                &bq_cache,
            )?);
            sh_ds.push(load_dense_profiled(
                &mut static_pool,
                &sharded,
                &format!("{lp}.mlp.shared_expert.down_proj.weight"),
                use_q8_dense,
                &bq_cache,
            )?);
            sh_gates.push(load_bf16_vram(
                &mut static_pool,
                &sharded,
                &format!("{lp}.mlp.shared_expert_gate.weight"),
            )?);
        }

        // Load optional Looped-Qwen4 sidecar (`--loop` / `LEANSONIC_LOOP_ADAPTER`) BEFORE VRAM residency solving
        // so `free_vram` accounts for the ~24 MB BF16/FP32 adapter + Pass-1/2 GDN & QSA KV state pools (`#522`).
        let loop_adapter = match std::env::var("LEANSONIC_LOOP_ADAPTER") {
            Ok(lp) if !lp.trim().is_empty() => {
                let mode = crate::loop_adapter::q4::Qwen4LoopPassesMode::from_env()?;
                Some(crate::loop_adapter::q4::Qwen4LoopAdapterGpu::load(
                    &ctx,
                    Path::new(lp.trim()),
                    mode,
                    max_ctx,
                    kv_mode,
                )?)
            }
            _ => None,
        };

        // Solve Lean 4 VramAdmission for the 40 MoE expert layers!
        let (raw_free_vram, raw_total_vram) = ctx.mem_info()?;
        let vram_budget_override = std::env::var("LEANSONIC_VRAM_BUDGET_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|mib| mib.saturating_mul(1024 * 1024));
        let total_vram = vram_budget_override.map_or(raw_total_vram, |b| raw_total_vram.min(b));
        let used_before_moe = raw_total_vram.saturating_sub(raw_free_vram);
        let free_vram = vram_budget_override.map_or(raw_free_vram, |b| {
            raw_free_vram.min(b.saturating_sub(used_before_moe))
        });
        let reserve = crate::generated_low_ir::q4_16gb_moe_reserve_bytes_1660_ir(
            u64::from(is_16gb_tier),
            u64::from(is_nvfp4),
            planned_slots.max(1) as u64,
            max_ctx as u64,
            kv_mode.max(0) as u64,
            u64::from(want_drafter),
        ) as usize;
        let eff_moe_layers = crate::generated_low_ir::dedup_effective_moe_layers_1773_ir(
            num_layers as u64,
            unique_weight_layers as u64,
        ) as usize;
        let target_resident = solve_qwen4_moe_residency(
            free_vram,
            reserve,
            avg_moe_bytes,
            is_flist,
            kv_mode,
            eff_moe_layers,
        );
        let mut ledger = VramBudgetLedger::new(free_vram.saturating_sub(reserve));

        let mut layers: Vec<Q4LayerGpu> = Vec::with_capacity(num_layers);
        let mut resident_layers = 0usize;
        let mut unique_resident_layers = 0usize;
        let mut spilled_layers = 0usize;

        // Pre-decide VRAM residency per layer via `VramBudgetLedger` so VRAM-resident FLIST
        // layers can be packed into contiguous 10-layer exact `DeviceArenaPlan` groups (#772),
        // eliminating per-tensor AND per-layer CUDA 2 MiB physical granule rounding waste!
        let mut layer_use_vram = vec![false; num_layers];
        let unified_env_mode: u64 = match std::env::var("LEANSONIC_NVFP4_UNIFIED_CACHE")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("0" | "off" | "false") => 0,
            Some("1" | "on" | "true") => 2,
            _ => 1,
        };
        let host_avail_mib: u64 = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines().find_map(|line| {
                    let rest = line.strip_prefix("MemAvailable:")?;
                    let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                    Some(kib / 1024)
                })
            })
            .unwrap_or(65_536);
        let unified_nvfp4_opt = crate::generated_low_ir::q4_16gb_unified_pool_admit_1753_ir(
            is_nvfp4,
            target_resident as u64,
            unified_env_mode,
            planned_slots.max(1) as u64,
            (free_vram / (1024 * 1024)) as u64,
            host_avail_mib,
        );
        if unified_nvfp4_opt {
            spilled_layers = num_layers;
        } else {
            for l in 0..num_layers {
                let c = canonical_weight_layer[l];
                let use_vram = if c < l {
                    // Cloned layer aliases canonical layer `c` at 0 B marginal VRAM cost (#1773).
                    layer_use_vram[c]
                } else {
                    unique_resident_layers < target_resident
                        && ledger
                            .try_reserve("q4_moe_layer", layer_moe_bytes[l])
                            .is_ok()
                };
                layer_use_vram[l] = use_vram;
                if use_vram {
                    resident_layers += 1;
                    if c == l {
                        unique_resident_layers += 1;
                    }
                } else {
                    spilled_layers += 1;
                }
            }
        }
        // Build 10-layer contiguous exact arenas for VRAM-resident FLIST layers.
        let mut flist_group_arenas: Vec<
            Option<(
                crate::cuda_ffi::DeviceArena,
                Vec<[crate::cuda_ffi::ArenaSliceId; 9]>,
            )>,
        > = Vec::new();
        if is_flist {
            const FLIST_ARENA_GROUP: usize = crate::generated_spec::Q4_FLIST_ARENA_GROUP_1336_SSOT;
            for g0 in (0..num_layers).step_by(FLIST_ARENA_GROUP) {
                let g1 = crate::generated_low_ir::q4_weights_flist_group_end_1336_ir(
                    g0 as u64,
                    num_layers as u64,
                ) as usize;
                let res_in_group: Vec<usize> = (g0..g1).filter(|&l| layer_use_vram[l]).collect();
                if res_in_group.is_empty() {
                    flist_group_arenas.push(None);
                    continue;
                }
                let mut plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
                let mut ids_per_layer = Vec::with_capacity(res_in_group.len());
                for &l in &res_in_group {
                    let p = format!("language_model.model.layers.{l}.mlp.switch_mlp");
                    let len_of = |suf: &str| -> Result<usize, String> {
                        Ok(sharded
                            .get(&format!("{p}.{suf}"))
                            .ok_or_else(|| format!("missing {p}.{suf}"))?
                            .data
                            .len())
                    };
                    ids_per_layer.push([
                        plan.reserve(len_of("w13_weight.flist_v1.codes")?)?,
                        plan.reserve(len_of("w13_weight.flist_v1.shifts")?)?,
                        plan.reserve(len_of("w13_weight.flist_v1.scales")?)?,
                        plan.reserve(len_of("w13_weight.flist_v1.offsets")?)?,
                        plan.reserve(len_of("w2_weight.flist_v1.codes")?)?,
                        plan.reserve(len_of("w2_weight.flist_v1.shifts")?)?,
                        plan.reserve(len_of("w2_weight.flist_v1.scales")?)?,
                        plan.reserve(len_of("w2_weight.flist_v1.offsets")?)?,
                        plan.reserve(len_of("w13_weight.flist_v1.half_bpw")?)?,
                    ]);
                }
                let arena = plan.build_uninit(&ctx)?;
                flist_group_arenas.push(Some((arena, ids_per_layer)));
            }
        }
        let mut flist_group_cursor = [0usize; 4];

        for (
            l,
            (
                (
                    (
                        (((((attn_hc, mlp_hc), ple), attn), router_gate), shared_gate_proj),
                        shared_up_proj,
                    ),
                    shared_down_proj,
                ),
                shared_gate,
            ),
        ) in attn_hcs
            .into_iter()
            .zip(mlp_hcs)
            .zip(ples)
            .zip(attns)
            .zip(routers)
            .zip(sh_gs)
            .zip(sh_us)
            .zip(sh_ds)
            .zip(sh_gates)
            .enumerate()
        {
            let use_vram = layer_use_vram[l];
            let canon_l = canonical_weight_layer[l];

            let moe = if canon_l < l {
                // Zero-copy read-only alias to canonical layer MoE weights (0 B VRAM, #1773).
                layers[canon_l].moe.alias_readonly_shared()?
            } else if is_flist {
                let p = format!("language_model.model.layers.{l}.mlp.switch_mlp");
                let req = |suf: &str| -> Result<&[u8], String> {
                    Ok(sharded
                        .get(&format!("{p}.{suf}"))
                        .ok_or_else(|| format!("missing {p}.{suf}"))?
                        .data)
                };
                let b_w13_c = req("w13_weight.flist_v1.codes")?;
                let b_w13_sh = req("w13_weight.flist_v1.shifts")?;
                let b_w13_sc = req("w13_weight.flist_v1.scales")?;
                let b_w13_off = req("w13_weight.flist_v1.offsets")?;
                let b_w2_c = req("w2_weight.flist_v1.codes")?;
                let b_w2_sh = req("w2_weight.flist_v1.shifts")?;
                let b_w2_sc = req("w2_weight.flist_v1.scales")?;
                let b_w2_off = req("w2_weight.flist_v1.offsets")?;
                let b_hbpw = req("w13_weight.flist_v1.half_bpw")?;
                if use_vram {
                    let g = l / 10;
                    let idx = flist_group_cursor[g];
                    flist_group_cursor[g] += 1;
                    let (arena, ids_vec) = flist_group_arenas[g]
                        .as_mut()
                        .expect("FLIST group arena initialized");
                    let ids = ids_vec[idx];
                    let upload = |buf: DeviceBuf, src: &[u8]| -> Result<DeviceBuf, String> {
                        buf.copy_from_host_bytes(src)?;
                        Ok(buf)
                    };
                    MoeWeightsGpu::Flist {
                        w13_codes: TierBuf::Vram(upload(arena.take(ids[0]), b_w13_c)?),
                        w13_u8_scales: TierBuf::Vram(upload(arena.take(ids[1]), b_w13_sh)?),
                        w13_row_scales: TierBuf::Vram(upload(arena.take(ids[2]), b_w13_sc)?),
                        w13_offsets: upload(arena.take(ids[3]), b_w13_off)?,
                        w2_codes: TierBuf::Vram(upload(arena.take(ids[4]), b_w2_c)?),
                        w2_u8_scales: TierBuf::Vram(upload(arena.take(ids[5]), b_w2_sh)?),
                        w2_row_scales: TierBuf::Vram(upload(arena.take(ids[6]), b_w2_sc)?),
                        w2_offsets: upload(arena.take(ids[7]), b_w2_off)?,
                        half_bpws: upload(arena.take(ids[8]), b_hbpw)?,
                    }
                } else {
                    MoeWeightsGpu::Flist {
                        w13_codes: load_tier_buf(&ctx, b_w13_c, false)?,
                        w13_u8_scales: load_tier_buf(&ctx, b_w13_sh, false)?,
                        w13_row_scales: load_tier_buf(&ctx, b_w13_sc, false)?,
                        w13_offsets: static_pool.from_host_bytes(b_w13_off)?,
                        w2_codes: load_tier_buf(&ctx, b_w2_c, false)?,
                        w2_u8_scales: load_tier_buf(&ctx, b_w2_sh, false)?,
                        w2_row_scales: load_tier_buf(&ctx, b_w2_sc, false)?,
                        w2_offsets: static_pool.from_host_bytes(b_w2_off)?,
                        half_bpws: static_pool.from_host_bytes(b_hbpw)?,
                    }
                }
            } else if is_compressed_nvfp4 {
                // `compressed-tensors` fused 3D NVFP4 MoE layout (`Agnes-3.1-Flash-NVFP4`):
                // `gate_up_proj.weight_packed` `[256, 1024, 1024]`, `weight_scale` `[256, 1024, 128]`,
                // `weight_global_scale` `[256, 2]` (reciprocal: `scale_2 = 1.0 / global_scale`);
                // `down_proj.weight_packed` `[256, 2048, 256]`, `weight_scale` `[256, 2048, 32]`,
                // `weight_global_scale` `[256]`. Zero-copy direct upload!
                let ep = format!("model.language_model.layers.{l}.mlp.experts");
                let gu_w = sharded
                    .get(&format!("{ep}.gate_up_proj.weight_packed"))
                    .ok_or("missing compressed nvfp4 gate_up_proj.weight_packed")?
                    .data;
                let gu_s = sharded
                    .get(&format!("{ep}.gate_up_proj.weight_scale"))
                    .ok_or("missing compressed nvfp4 gate_up_proj.weight_scale")?
                    .data;
                let gu_gs = sharded
                    .get(&format!("{ep}.gate_up_proj.weight_global_scale"))
                    .ok_or("missing compressed nvfp4 gate_up_proj.weight_global_scale")?
                    .as_f32_slice();
                let dn_w = sharded
                    .get(&format!("{ep}.down_proj.weight_packed"))
                    .ok_or("missing compressed nvfp4 down_proj.weight_packed")?
                    .data;
                let dn_s = sharded
                    .get(&format!("{ep}.down_proj.weight_scale"))
                    .ok_or("missing compressed nvfp4 down_proj.weight_scale")?
                    .data;
                let dn_gs = sharded
                    .get(&format!("{ep}.down_proj.weight_global_scale"))
                    .ok_or("missing compressed nvfp4 down_proj.weight_global_scale")?
                    .as_f32_slice();
                if !crate::generated_low_ir::compressed_nvfp4_dims_valid_ir(
                    (Q4_EXP * 2 * Q4_MOE_FF) as u64,
                    Q4_D as u64,
                    gu_w.len() as u64,
                    gu_s.len() as u64,
                ) || !crate::generated_low_ir::compressed_nvfp4_dims_valid_ir(
                    (Q4_EXP * Q4_D) as u64,
                    Q4_MOE_FF as u64,
                    dn_w.len() as u64,
                    dn_s.len() as u64,
                ) {
                    return Err(format!(
                        "compressed nvfp4 MoE shape mismatch at layer {l}: gu=({},{}) dn=({},{})",
                        gu_w.len(),
                        gu_s.len(),
                        dn_w.len(),
                        dn_s.len()
                    ));
                }
                let mut gu_sc2 = vec![0.0f32; Q4_EXP * 2];
                for e in 0..Q4_EXP {
                    if gu_gs.len() == Q4_EXP * 2 {
                        gu_sc2[e * 2] = 1.0f32 / gu_gs[e * 2];
                        gu_sc2[e * 2 + 1] = 1.0f32 / gu_gs[e * 2 + 1];
                    } else {
                        let s2 = 1.0f32 / gu_gs[e.min(gu_gs.len() - 1)];
                        gu_sc2[e * 2] = s2;
                        gu_sc2[e * 2 + 1] = s2;
                    }
                }
                let mut dn_sc2 = vec![0.0f32; Q4_EXP];
                for e in 0..Q4_EXP {
                    dn_sc2[e] = 1.0f32 / dn_gs[e.min(dn_gs.len() - 1)];
                }
                let gu_sc2_b = unsafe {
                    core::slice::from_raw_parts(gu_sc2.as_ptr().cast(), gu_sc2.len() * 4)
                };
                let dn_sc2_b = unsafe {
                    core::slice::from_raw_parts(dn_sc2.as_ptr().cast(), dn_sc2.len() * 4)
                };
                MoeWeightsGpu::Nvfp4 {
                    gate_up: load_tier_buf(&ctx, gu_w, use_vram)?,
                    gate_up_sc: load_tier_buf(&ctx, gu_s, use_vram)?,
                    gate_up_sc2: if use_vram {
                        TierBuf::Vram(static_pool.from_host_bytes(gu_sc2_b)?)
                    } else {
                        load_tier_buf(&ctx, gu_sc2_b, false)?
                    },
                    down: load_tier_buf(&ctx, dn_w, use_vram)?,
                    down_sc: load_tier_buf(&ctx, dn_s, use_vram)?,
                    down_sc2: if use_vram {
                        TierBuf::Vram(static_pool.from_host_bytes(dn_sc2_b)?)
                    } else {
                        load_tier_buf(&ctx, dn_sc2_b, false)?
                    },
                }
            } else if is_nvfp4 {
                let mut gu_bytes = vec![0u8; Q4_EXP * 2 * Q4_MOE_FF * (Q4_D / 2)];
                let mut gu_sc = vec![0u8; Q4_EXP * 2 * Q4_MOE_FF * (Q4_D / 16)];
                let mut gu_sc2 = vec![0.0f32; Q4_EXP * 2];
                let mut dn_bytes = vec![0u8; Q4_EXP * Q4_D * (Q4_MOE_FF / 2)];
                let mut dn_sc = vec![0u8; Q4_EXP * Q4_D * (Q4_MOE_FF / 16)];
                let mut dn_sc2 = vec![0.0f32; Q4_EXP];
                for e in 0..Q4_EXP {
                    let ep = format!("model.language_model.layers.{l}.mlp.experts.{e}");
                    let g_w = sharded
                        .get(&format!("{ep}.gate_proj.weight"))
                        .ok_or("missing nvfp4 gate_proj")?
                        .data;
                    let u_w = sharded
                        .get(&format!("{ep}.up_proj.weight"))
                        .ok_or("missing nvfp4 up_proj")?
                        .data;
                    let d_w = sharded
                        .get(&format!("{ep}.down_proj.weight"))
                        .ok_or("missing nvfp4 down_proj")?
                        .data;
                    let g_s = sharded
                        .get(&format!("{ep}.gate_proj.weight_scale"))
                        .ok_or("missing nvfp4 gate_sc")?
                        .data;
                    let u_s = sharded
                        .get(&format!("{ep}.up_proj.weight_scale"))
                        .ok_or("missing nvfp4 up_sc")?
                        .data;
                    let d_s = sharded
                        .get(&format!("{ep}.down_proj.weight_scale"))
                        .ok_or("missing nvfp4 down_sc")?
                        .data;
                    let g_s2 = sharded
                        .get(&format!("{ep}.gate_proj.weight_scale_2"))
                        .ok_or("missing nvfp4 gate_sc2")?
                        .as_f32_slice()[0];
                    let u_s2 = sharded
                        .get(&format!("{ep}.up_proj.weight_scale_2"))
                        .ok_or("missing nvfp4 up_sc2")?
                        .as_f32_slice()[0];
                    let d_s2 = sharded
                        .get(&format!("{ep}.down_proj.weight_scale_2"))
                        .ok_or("missing nvfp4 down_sc2")?
                        .as_f32_slice()[0];
                    let gu_off = e * 2 * Q4_MOE_FF * (Q4_D / 2);
                    gu_bytes[gu_off..gu_off + Q4_MOE_FF * (Q4_D / 2)].copy_from_slice(g_w);
                    gu_bytes[gu_off + Q4_MOE_FF * (Q4_D / 2)..gu_off + 2 * Q4_MOE_FF * (Q4_D / 2)]
                        .copy_from_slice(u_w);
                    let gsc_off = e * 2 * Q4_MOE_FF * (Q4_D / 16);
                    gu_sc[gsc_off..gsc_off + Q4_MOE_FF * (Q4_D / 16)].copy_from_slice(g_s);
                    gu_sc[gsc_off + Q4_MOE_FF * (Q4_D / 16)..gsc_off + 2 * Q4_MOE_FF * (Q4_D / 16)]
                        .copy_from_slice(u_s);
                    gu_sc2[e * 2] = g_s2;
                    gu_sc2[e * 2 + 1] = u_s2;
                    let dn_off = e * Q4_D * (Q4_MOE_FF / 2);
                    dn_bytes[dn_off..dn_off + Q4_D * (Q4_MOE_FF / 2)].copy_from_slice(d_w);
                    let dsc_off = e * Q4_D * (Q4_MOE_FF / 16);
                    dn_sc[dsc_off..dsc_off + Q4_D * (Q4_MOE_FF / 16)].copy_from_slice(d_s);
                    dn_sc2[e] = d_s2;
                }
                let gu_sc2_b = unsafe {
                    core::slice::from_raw_parts(gu_sc2.as_ptr().cast(), gu_sc2.len() * 4)
                };
                let dn_sc2_b = unsafe {
                    core::slice::from_raw_parts(dn_sc2.as_ptr().cast(), dn_sc2.len() * 4)
                };
                MoeWeightsGpu::Nvfp4 {
                    gate_up: load_tier_buf(&ctx, &gu_bytes, use_vram)?,
                    gate_up_sc: load_tier_buf(&ctx, &gu_sc, use_vram)?,
                    gate_up_sc2: if use_vram {
                        TierBuf::Vram(static_pool.from_host_bytes(gu_sc2_b)?)
                    } else {
                        load_tier_buf(&ctx, gu_sc2_b, false)?
                    },
                    down: load_tier_buf(&ctx, &dn_bytes, use_vram)?,
                    down_sc: load_tier_buf(&ctx, &dn_sc, use_vram)?,
                    down_sc2: if use_vram {
                        TierBuf::Vram(static_pool.from_host_bytes(dn_sc2_b)?)
                    } else {
                        load_tier_buf(&ctx, dn_sc2_b, false)?
                    },
                }
            } else if is_fp8 {
                let mut gu_bytes = vec![0u8; Q4_EXP * 2 * Q4_MOE_FF * Q4_D];
                let mut gu_sc = vec![0.0f32; Q4_EXP * 8 * 16];
                let mut dn_bytes = vec![0u8; Q4_EXP * Q4_D * Q4_MOE_FF];
                let mut dn_sc = vec![0.0f32; Q4_EXP * 16 * 4];
                for e in 0..Q4_EXP {
                    let ep = format!("model.language_model.layers.{l}.mlp.experts.{e}");
                    let g_w = sharded
                        .get(&format!("{ep}.gate_proj.weight"))
                        .ok_or("missing fp8 gate_proj.weight")?
                        .data;
                    let u_w = sharded
                        .get(&format!("{ep}.up_proj.weight"))
                        .ok_or("missing fp8 up_proj.weight")?
                        .data;
                    let d_w = sharded
                        .get(&format!("{ep}.down_proj.weight"))
                        .ok_or("missing fp8 down_proj.weight")?
                        .data;
                    let g_s = sharded
                        .get(&format!("{ep}.gate_proj.weight_scale_inv"))
                        .ok_or("missing fp8 gate_proj.weight_scale_inv")?
                        .as_f32_slice();
                    let u_s = sharded
                        .get(&format!("{ep}.up_proj.weight_scale_inv"))
                        .ok_or("missing fp8 up_proj.weight_scale_inv")?
                        .as_f32_slice();
                    let d_s = sharded
                        .get(&format!("{ep}.down_proj.weight_scale_inv"))
                        .ok_or("missing fp8 down_proj.weight_scale_inv")?
                        .as_f32_slice();
                    let gu_off = e * 2 * Q4_MOE_FF * Q4_D;
                    gu_bytes[gu_off..gu_off + Q4_MOE_FF * Q4_D].copy_from_slice(g_w);
                    gu_bytes[gu_off + Q4_MOE_FF * Q4_D..gu_off + 2 * Q4_MOE_FF * Q4_D]
                        .copy_from_slice(u_w);
                    let gsc_off = e * 8 * 16;
                    gu_sc[gsc_off..gsc_off + 4 * 16].copy_from_slice(g_s);
                    gu_sc[gsc_off + 4 * 16..gsc_off + 8 * 16].copy_from_slice(u_s);
                    let dn_off = e * Q4_D * Q4_MOE_FF;
                    dn_bytes[dn_off..dn_off + Q4_D * Q4_MOE_FF].copy_from_slice(d_w);
                    let dsc_off = e * 16 * 4;
                    dn_sc[dsc_off..dsc_off + 16 * 4].copy_from_slice(d_s);
                }
                let gu_sc_b =
                    unsafe { core::slice::from_raw_parts(gu_sc.as_ptr().cast(), gu_sc.len() * 4) };
                let dn_sc_b =
                    unsafe { core::slice::from_raw_parts(dn_sc.as_ptr().cast(), dn_sc.len() * 4) };
                MoeWeightsGpu::Fp8 {
                    gate_up: load_tier_buf(&ctx, &gu_bytes, use_vram)?,
                    gate_up_sc: load_tier_buf(&ctx, gu_sc_b, use_vram)?,
                    down: load_tier_buf(&ctx, &dn_bytes, use_vram)?,
                    down_sc: load_tier_buf(&ctx, dn_sc_b, use_vram)?,
                }
            } else {
                let p = format!("model.language_model.layers.{l}.mlp.experts");
                let gu = sharded
                    .get(&format!("{p}.gate_up_proj"))
                    .ok_or("missing gate_up_proj")?
                    .data;
                let dn = sharded
                    .get(&format!("{p}.down_proj"))
                    .ok_or("missing down_proj")?
                    .data;
                MoeWeightsGpu::Bf16 {
                    gate_up: load_tier_buf(&ctx, gu, use_vram)?,
                    down: load_tier_buf(&ctx, dn, use_vram)?,
                }
            };

            layers.push(Q4LayerGpu {
                attn_hc,
                mlp_hc,
                ple,
                attn,
                router_gate,
                shared_gate_proj,
                shared_up_proj,
                shared_down_proj,
                shared_gate,
                moe,
            });
            if crate::engram_ssd::EngramSsdConfig::from_env().enabled
                || crate::ple_quant::PleQuantMode::from_env()?.is_4bit()
            {
                sharded.release_mmap_pages();
            }
        }

        if !share_ids.is_empty() {
            return Err("unused Q6 planes".into());
        }
        let (raw_free_after, _) = ctx.mem_info()?;
        let used_after_moe = raw_total_vram.saturating_sub(raw_free_after);
        let free_after = vram_budget_override.map_or(raw_free_after, |b| {
            raw_free_after.min(b.saturating_sub(used_after_moe))
        });
        let sm_count = ctx
            .device_attr(crate::cuda_ffi::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .unwrap_or(110)
            .max(1) as u32;
        let l2_cache_bytes = ctx
            .device_attr(crate::cuda_ffi::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
            .unwrap_or(64 * 1024 * 1024)
            .max(4 * 1024 * 1024) as usize;

        // Materialize fused `W8A8` (`FP8 mxf8f6f4` `581.8 TOP/s` default on `sm_120+`, or `INT8` fallback)
        // prefill planes (`~1.66 GiB`) when >= 8 GiB VRAM remains free (`0 B` on 16 GB Spilled tier!).
        let prefill_dense_nvfp4 = PrefillDenseNvfp4Mode::from_env();
        let mut pf_layer_w8: Vec<Option<Q4LayerPfW8>> = Vec::with_capacity(num_layers);
        let mut pf_layer_nvfp4: Vec<Option<Q4LayerPfNvfp4>> = Vec::with_capacity(num_layers);
        let mut pf_final_hc_w8: Option<(bool, Q4HcPfW8)> = None;
        let exact_cross_sku_parity = std::env::var("LEANSONIC_EXACT_CROSS_SKU_PARITY")
            .ok()
            .as_deref()
            == Some("1");
        let pf_w8_disabled = std::env::var("LEANSONIC_Q4_PF_W8").ok().as_deref() == Some("0")
            || exact_cross_sku_parity;
        let build_pf_w8 =
            !pf_w8_disabled && spilled_layers == 0 && free_after >= 8usize * 1024 * 1024 * 1024;
        let want_pf_fp8 = build_pf_w8
            && force_q8_dense.is_none()
            && ctx.compute_capability().is_some_and(|(maj, _)| maj >= 12)
            && std::env::var("LEANSONIC_Q4_PF_FP8").ok().as_deref() != Some("0");
        if shared_q6 && (!want_pf_fp8 || prefill_dense_nvfp4.is_enabled()) {
            return Err(
                "adaptive Q6 requires resident FP8 prefill without spill or NVFP4 prefill".into(),
            );
        }
        let launch_unpack = |bq: &dense_quant::BlockQuantGpu,
                             dst_i8: CUdeviceptr,
                             dst_sc: CUdeviceptr,
                             rows: usize,
                             cols: usize|
         -> Result<(), String> {
            let mut wm = bq.main.ptr;
            let mut wa = bq.aux.as_ref().map_or(0, |b| b.ptr);
            let mut ws = bq.scales_f16.ptr;
            let mut wi = dst_i8;
            let mut wo = dst_sc;
            let mut rv = rows as i32;
            let mut cv = cols as i32;
            let mut sv = (cols / 128) as i32;
            let mut fv = bq.fmt.as_kernel_fmt().unwrap_or(0);
            let mut args: [*mut core::ffi::c_void; 9] = [
                (&mut wm as *mut CUdeviceptr).cast(),
                (&mut wa as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut wi as *mut CUdeviceptr).cast(),
                (&mut wo as *mut CUdeviceptr).cast(),
                (&mut rv as *mut i32).cast(),
                (&mut cv as *mut i32).cast(),
                (&mut sv as *mut i32).cast(),
                (&mut fv as *mut i32).cast(),
            ];
            let (kernel, gx, gy) = if bq.shared_q6 {
                (fns.share_unpack, (rows * cols / 8192) as u32, 1)
            } else {
                (
                    fns.pf_unpack_bq_to_i8,
                    (cols / 128) as u32,
                    rows.div_ceil(8) as u32,
                )
            };
            let _contract = kernel.build_contract((gx, gy, 1), 256, 0, false)?;
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        kernel.func,
                        gx,
                        gy,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "q4_pf_unpack_bq_to_i8",
                )
            }
        };
        if build_pf_w8 {
            use super::dense_quant::Q4DenseFmt;
            // Short-lived 32 MiB staging buffer stays directly allocated so `drop(tmp_bf16)`
            // immediately returns its VRAM; long-lived prefill planes share `static_pool`.
            let tmp_bf16 = if want_pf_fp8 {
                Some(DeviceBuf::alloc_zeroed(&ctx, 8192 * Q4_D * 2)?)
            } else {
                None
            };
            let has_dense_mat_for_fp8 = |key: &str, rows: usize, cols: usize| -> bool {
                if sharded
                    .get(key)
                    .is_some_and(|t| t.dtype == "BF16" && t.data.len() == rows * cols * 2)
                {
                    return true;
                }
                if let Some(base) = key.strip_suffix(".weight") {
                    if let (Some(pk), Some(sc), Some(_gs)) = (
                        sharded.get(&format!("{base}.weight_packed")),
                        sharded.get(&format!("{base}.weight_scale")),
                        sharded.get(&format!("{base}.weight_global_scale")),
                    ) {
                        return crate::generated_low_ir::compressed_nvfp4_dims_valid_ir(
                            rows as u64,
                            cols as u64,
                            pk.data.len() as u64,
                            sc.data.len() as u64,
                        );
                    }
                }
                false
            };
            let quant_sharded_e4m3 = |key: &str,
                                      dst_w: CUdeviceptr,
                                      dst_sc: CUdeviceptr,
                                      rows: usize,
                                      cols: usize,
                                      sc_stride: usize|
             -> Result<bool, String> {
                let Some(stg) = tmp_bf16.as_ref() else {
                    return Ok(false);
                };
                if let Some(tv) = sharded.get(key) {
                    if tv.dtype != "BF16" || tv.data.len() != rows * cols * 2 {
                        return Ok(false);
                    }
                    unsafe {
                        check_cu(
                            (ctx.api.cuMemcpyHtoDAsync_v2)(
                                stg.ptr,
                                tv.data.as_ptr().cast(),
                                tv.data.len(),
                                ctx.compute_stream,
                            ),
                            "cuMemcpyHtoDAsync(pf_fp8_stg)",
                        )?;
                    }
                } else if let Some((r, c, bf16)) =
                    super::dense_quant::try_read_compressed_nvfp4_as_bf16(&sharded, key)?
                {
                    if r != rows || c != cols {
                        return Ok(false);
                    }
                    unsafe {
                        check_cu(
                            (ctx.api.cuMemcpyHtoDAsync_v2)(
                                stg.ptr,
                                bf16.as_ptr().cast(),
                                bf16.len() * 2,
                                ctx.compute_stream,
                            ),
                            "cuMemcpyHtoDAsync(pf_fp8_stg_cnvfp4)",
                        )?;
                    }
                    ctx.sync_compute()?;
                } else {
                    return Ok(false);
                }
                let mut wb = stg.ptr;
                let mut we = dst_w;
                let mut ws = dst_sc;
                let mut rv = rows as i32;
                let mut cv = cols as i32;
                let mut sv = sc_stride as i32;
                let mut args: [*mut core::ffi::c_void; 6] = [
                    (&mut wb as *mut CUdeviceptr).cast(),
                    (&mut we as *mut CUdeviceptr).cast(),
                    (&mut ws as *mut CUdeviceptr).cast(),
                    (&mut rv as *mut i32).cast(),
                    (&mut cv as *mut i32).cast(),
                    (&mut sv as *mut i32).cast(),
                ];
                let _contract = fns.pf_quant_bf16_to_e4m3.build_contract(
                    ((cols / 128) as u32, rows.div_ceil(8) as u32, 1),
                    256,
                    0,
                    false,
                )?;
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.pf_quant_bf16_to_e4m3.func,
                            (cols / 128) as u32,
                            rows.div_ceil(8) as u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            args.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "q4_pf_quant_bf16_to_e4m3",
                    )?;
                }
                Ok(true)
            };
            let build_hc_fp8 = |pool: &mut DeviceArenaPool,
                                prefix: &str|
             -> Result<Option<Q4HcPfW8>, String> {
                let kd = format!("{prefix}.input_mix_weight_down.weight");
                let ku = format!("{prefix}.input_mix_weight_up.weight");
                let has_both = sharded
                    .get(&kd)
                    .is_some_and(|t| t.dtype == "BF16" && t.data.len() == Q4_HC_LOW * Q4_HC_D * 2)
                    && sharded.get(&ku).is_some_and(|t| {
                        t.dtype == "BF16" && t.data.len() == Q4_HC_D * Q4_HC_LOW * 2
                    });
                if !has_both {
                    return Ok(None);
                }
                let md_w = pool.alloc_zeroed(Q4_HC_LOW * Q4_HC_D)?;
                let md_sc = pool.alloc_zeroed(Q4_HC_LOW * (Q4_HC_D / 128) * 2)?;
                let mu_w = pool.alloc_zeroed(Q4_HC_D * Q4_HC_LOW)?;
                let mu_sc = pool.alloc_zeroed(Q4_HC_D * (Q4_HC_LOW / 128) * 2)?;
                quant_sharded_e4m3(&kd, md_w.ptr, md_sc.ptr, Q4_HC_LOW, Q4_HC_D, Q4_HC_D / 128)?;
                quant_sharded_e4m3(
                    &ku,
                    mu_w.ptr,
                    mu_sc.ptr,
                    Q4_HC_D,
                    Q4_HC_LOW,
                    Q4_HC_LOW / 128,
                )?;
                Ok(Some(Q4HcPfW8 {
                    md_w,
                    md_sc,
                    mu_w,
                    mu_sc,
                }))
            };
            let build_shared_fp8 =
                |pool: &mut DeviceArenaPool, lp: &str| -> Result<Option<Q4SharedPfW8>, String> {
                    let kg = format!("{lp}.mlp.shared_expert.gate_proj.weight");
                    let ku = format!("{lp}.mlp.shared_expert.up_proj.weight");
                    let kd = format!("{lp}.mlp.shared_expert.down_proj.weight");
                    let ok =
                        sharded.get(&kg).is_some_and(|t| {
                            t.dtype == "BF16" && t.data.len() == Q4_MOE_FF * Q4_D * 2
                        }) && sharded.get(&ku).is_some_and(|t| {
                            t.dtype == "BF16" && t.data.len() == Q4_MOE_FF * Q4_D * 2
                        }) && sharded.get(&kd).is_some_and(|t| {
                            t.dtype == "BF16" && t.data.len() == Q4_D * Q4_MOE_FF * 2
                        });
                    if !ok {
                        return Ok(None);
                    }
                    let g_w = pool.alloc_zeroed(Q4_MOE_FF * Q4_D)?;
                    let g_sc = pool.alloc_zeroed(Q4_MOE_FF * (Q4_D / 128) * 2)?;
                    let u_w = pool.alloc_zeroed(Q4_MOE_FF * Q4_D)?;
                    let u_sc = pool.alloc_zeroed(Q4_MOE_FF * (Q4_D / 128) * 2)?;
                    let d_w = pool.alloc_zeroed(Q4_D * Q4_MOE_FF)?;
                    let d_sc = pool.alloc_zeroed(Q4_D * (Q4_MOE_FF / 128) * 2)?;
                    quant_sharded_e4m3(&kg, g_w.ptr, g_sc.ptr, Q4_MOE_FF, Q4_D, Q4_D / 128)?;
                    quant_sharded_e4m3(&ku, u_w.ptr, u_sc.ptr, Q4_MOE_FF, Q4_D, Q4_D / 128)?;
                    quant_sharded_e4m3(&kd, d_w.ptr, d_sc.ptr, Q4_D, Q4_MOE_FF, Q4_MOE_FF / 128)?;
                    Ok(Some(Q4SharedPfW8 {
                        g_w,
                        g_sc,
                        u_w,
                        u_sc,
                        d_w,
                        d_sc,
                    }))
                };
            let quant_bf16_slice_nvfp4 = |pool: &mut DeviceArenaPool,
                                          data: &[u8],
                                          rows: usize,
                                          cols: usize|
             -> Result<Option<Q4Nvfp4Mat>, String> {
                let Some(stg) = tmp_bf16.as_ref() else {
                    return Ok(None);
                };
                if data.len() != rows * cols * 2 || data.len() > stg.byte_len {
                    return Ok(None);
                }
                let codes = pool.alloc_zeroed(rows * (cols / 2))?;
                let scales = pool.alloc_zeroed(rows * (cols / 16))?;
                let gs = pool.alloc_zeroed(rows * 4)?;
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyHtoDAsync_v2)(
                            stg.ptr,
                            data.as_ptr().cast(),
                            data.len(),
                            ctx.compute_stream,
                        ),
                        "cuMemcpyHtoDAsync(pf_nvfp4_stg)",
                    )?;
                }
                let mut sp = stg.ptr;
                let mut oc = codes.ptr;
                let mut os = scales.ptr;
                let mut og = gs.ptr;
                let mut nr = rows as i32;
                let mut cl = cols as i32;
                let mut bf = 1i32;
                let mut args: [*mut core::ffi::c_void; 7] = [
                    (&mut sp as *mut CUdeviceptr).cast(),
                    (&mut oc as *mut CUdeviceptr).cast(),
                    (&mut os as *mut CUdeviceptr).cast(),
                    (&mut og as *mut CUdeviceptr).cast(),
                    (&mut nr as *mut i32).cast(),
                    (&mut cl as *mut i32).cast(),
                    (&mut bf as *mut i32).cast(),
                ];
                let gx = if cols == 512 {
                    rows.div_ceil(4) as u32
                } else {
                    rows as u32
                };
                let _contract =
                    fns.pf_quant_nvfp4_1term
                        .build_contract((gx, 1, 1), 128, 0, false)?;
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.pf_quant_nvfp4_1term.func,
                            gx,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            args.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "q4_pf_quant_nvfp4_1term(dense_w)",
                    )?;
                }
                Ok(Some(Q4Nvfp4Mat { codes, scales, gs }))
            };
            let quant_pair_bf16_nvfp4 = |pool: &mut DeviceArenaPool,
                                         data_a: &[u8],
                                         rows_a: usize,
                                         data_b: &[u8],
                                         rows_b: usize,
                                         cols: usize|
             -> Result<Option<Q4Nvfp4Mat>, String> {
                let Some(stg) = tmp_bf16.as_ref() else {
                    return Ok(None);
                };
                let tot_rows = rows_a + rows_b;
                let tot_bytes = tot_rows * cols * 2;
                if data_a.len() != rows_a * cols * 2
                    || data_b.len() != rows_b * cols * 2
                    || tot_bytes > stg.byte_len
                {
                    return Ok(None);
                }
                let codes = pool.alloc_zeroed(tot_rows * (cols / 2))?;
                let scales = pool.alloc_zeroed(tot_rows * (cols / 16))?;
                let gs = pool.alloc_zeroed(tot_rows * 4)?;
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyHtoDAsync_v2)(
                            stg.ptr,
                            data_a.as_ptr().cast(),
                            data_a.len(),
                            ctx.compute_stream,
                        ),
                        "cuMemcpyHtoDAsync(pf_nvfp4_pair_a)",
                    )?;
                    check_cu(
                        (ctx.api.cuMemcpyHtoDAsync_v2)(
                            stg.ptr + data_a.len() as u64,
                            data_b.as_ptr().cast(),
                            data_b.len(),
                            ctx.compute_stream,
                        ),
                        "cuMemcpyHtoDAsync(pf_nvfp4_pair_b)",
                    )?;
                }
                let mut sp = stg.ptr;
                let mut oc = codes.ptr;
                let mut os = scales.ptr;
                let mut og = gs.ptr;
                let mut nr = tot_rows as i32;
                let mut cl = cols as i32;
                let mut bf = 1i32;
                let mut args: [*mut core::ffi::c_void; 7] = [
                    (&mut sp as *mut CUdeviceptr).cast(),
                    (&mut oc as *mut CUdeviceptr).cast(),
                    (&mut os as *mut CUdeviceptr).cast(),
                    (&mut og as *mut CUdeviceptr).cast(),
                    (&mut nr as *mut i32).cast(),
                    (&mut cl as *mut i32).cast(),
                    (&mut bf as *mut i32).cast(),
                ];
                let _contract = fns.pf_quant_nvfp4_1term.build_contract(
                    (tot_rows as u32, 1, 1),
                    128,
                    0,
                    false,
                )?;
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.pf_quant_nvfp4_1term.func,
                            tot_rows as u32,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            args.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "q4_pf_quant_nvfp4_1term(dense_pair)",
                    )?;
                }
                Ok(Some(Q4Nvfp4Mat { codes, scales, gs }))
            };
            let want_pf_nvfp4 = want_pf_fp8 && prefill_dense_nvfp4.is_enabled();
            // Pre-plan all 10 QSA `attn_in_i8` (`19.25 MiB` each when indexer present -> wastes
            // `0.75 MiB × 10 = 7.5 MiB` individually!) in ONE exact 2-pass `DeviceArenaPlan` (#772).
            let mut pf_qsa_plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
            let mut pf_qsa_ids: Vec<Option<crate::cuda_ffi::ArenaSliceId>> = vec![None; num_layers];
            for (l, layer) in layers.iter().enumerate() {
                if l % 4 != 3 || canonical_weight_layer[l] < l {
                    continue;
                }
                let lp = format!("model.language_model.layers.{l}");
                let sp = format!("{lp}.self_attn");
                let k_idx = format!("{sp}.indexer.index_qk_proj.weight");
                let n3 = if want_pf_fp8
                    && sharded
                        .get(&k_idx)
                        .is_some_and(|t| t.dtype == "BF16" && t.data.len() == 640 * Q4_D * 2)
                {
                    640usize
                } else if !want_pf_fp8 {
                    match &layer.attn {
                        AttnLayerGpu::Qsa {
                            index_qk_proj: Some(DenseWeight::BlockQuant(bqi)),
                            ..
                        } if bqi.fmt != Q4DenseFmt::Fp8 => 640usize,
                        _ => 0usize,
                    }
                } else {
                    0usize
                };
                if n3 > 0 {
                    pf_qsa_ids[l] = Some(pf_qsa_plan.reserve((8192 + 512 + 512 + n3) * Q4_D)?);
                }
            }
            let mut pf_scale_ids = vec![None; num_layers];
            if shared_q6 && want_pf_fp8 && pf_qsa_ids.iter().flatten().count() == num_qsa_layers {
                // 10 * 19.25 MiB rounded to 194 MiB. Ten 128 KiB scale planes fit the tail.
                for (l, id) in pf_qsa_ids.iter().enumerate() {
                    if id.is_some() {
                        pf_scale_ids[l] = Some(pf_qsa_plan.reserve(Q4_D * 32 * 2)?);
                    }
                }
            }
            let mut pf_qsa_arena = pf_qsa_plan.build_zeroed(&ctx)?;
            for (l, layer) in layers.iter().enumerate() {
                let c = canonical_weight_layer[l];
                if c < l {
                    let nv_alias = pf_layer_nvfp4[c]
                        .as_mut()
                        .map(Q4LayerPfNvfp4::alias_readonly_shared)
                        .transpose()?;
                    let w8_alias = pf_layer_w8[c]
                        .as_mut()
                        .map(Q4LayerPfW8::alias_readonly_shared)
                        .transpose()?;
                    pf_layer_nvfp4.push(nv_alias);
                    pf_layer_w8.push(w8_alias);
                    continue;
                }
                let lp = format!("model.language_model.layers.{l}");
                let nvfp4_entry = if want_pf_nvfp4 {
                    let attn_in_vz = if l % 4 != 3 {
                        let ap = format!("{lp}.linear_attn");
                        let k_qkv = format!("{ap}.in_proj_qkv.weight");
                        let k_z = format!("{ap}.in_proj_z.weight");
                        match (sharded.get(&k_qkv), sharded.get(&k_z)) {
                            (Some(tqkv), Some(tz))
                                if tqkv.dtype == "BF16"
                                    && tqkv.data.len() == 8192 * Q4_D * 2
                                    && tz.dtype == "BF16"
                                    && tz.data.len() == 4096 * Q4_D * 2 =>
                            {
                                // Slice rows [4096..8192) = V only (Q+K rows [0..4096) remain FP8!)
                                let v_slice = &tqkv.data[4096 * Q4_D * 2..];
                                quant_pair_bf16_nvfp4(
                                    &mut static_pool,
                                    v_slice,
                                    4096,
                                    tz.data,
                                    4096,
                                    Q4_D,
                                )?
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let attn_out = if l % 4 != 3 {
                        let k_out = format!("{lp}.linear_attn.out_proj.weight");
                        match sharded.get(&k_out) {
                            Some(t) if t.dtype == "BF16" && t.data.len() == Q4_D * 4096 * 2 => {
                                quant_bf16_slice_nvfp4(&mut static_pool, t.data, Q4_D, 4096)?
                            }
                            _ => None,
                        }
                    } else {
                        let k_o = format!("{lp}.self_attn.o_proj.weight");
                        match sharded.get(&k_o) {
                            Some(t) if t.dtype == "BF16" && t.data.len() == Q4_D * 4096 * 2 => {
                                quant_bf16_slice_nvfp4(&mut static_pool, t.data, Q4_D, 4096)?
                            }
                            _ => None,
                        }
                    };
                    let kg = format!("{lp}.mlp.shared_expert.gate_proj.weight");
                    let ku = format!("{lp}.mlp.shared_expert.up_proj.weight");
                    let kd = format!("{lp}.mlp.shared_expert.down_proj.weight");
                    let sh_gu = match (sharded.get(&kg), sharded.get(&ku)) {
                        (Some(tg), Some(tu))
                            if tg.dtype == "BF16"
                                && tg.data.len() == Q4_MOE_FF * Q4_D * 2
                                && tu.dtype == "BF16"
                                && tu.data.len() == Q4_MOE_FF * Q4_D * 2 =>
                        {
                            quant_pair_bf16_nvfp4(
                                &mut static_pool,
                                tg.data,
                                Q4_MOE_FF,
                                tu.data,
                                Q4_MOE_FF,
                                Q4_D,
                            )?
                        }
                        _ => None,
                    };
                    let sh_d = match sharded.get(&kd) {
                        Some(td) if td.dtype == "BF16" && td.data.len() == Q4_D * Q4_MOE_FF * 2 => {
                            quant_bf16_slice_nvfp4(&mut static_pool, td.data, Q4_D, Q4_MOE_FF)?
                        }
                        _ => None,
                    };
                    if attn_in_vz.is_some()
                        || attn_out.is_some()
                        || (sh_gu.is_some() && sh_d.is_some())
                    {
                        Some(Q4LayerPfNvfp4 {
                            attn_in_vz,
                            attn_out,
                            sh_gu,
                            sh_d,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };
                pf_layer_nvfp4.push(nvfp4_entry);
                let fp8_entry = if want_pf_fp8 {
                    if l % 4 != 3 {
                        let ap = format!("{lp}.linear_attn");
                        let k_qkv = format!("{ap}.in_proj_qkv.weight");
                        let k_z = format!("{ap}.in_proj_z.weight");
                        let k_out = format!("{ap}.out_proj.weight");
                        let has_bf16 = has_dense_mat_for_fp8(&k_qkv, 8192, Q4_D)
                            && has_dense_mat_for_fp8(&k_z, 4096, Q4_D)
                            && has_dense_mat_for_fp8(&k_out, Q4_D, 4096);
                        if has_bf16 {
                            let n_in = 8192usize + 4096usize;
                            let attn_in_i8 = static_pool.alloc_zeroed(n_in * Q4_D)?;
                            let attn_in_sc = static_pool.alloc_zeroed(n_in * 16 * 2)?;
                            quant_sharded_e4m3(
                                &k_qkv,
                                attn_in_i8.ptr,
                                attn_in_sc.ptr,
                                8192,
                                Q4_D,
                                16,
                            )?;
                            quant_sharded_e4m3(
                                &k_z,
                                attn_in_i8.ptr + (8192 * Q4_D) as u64,
                                attn_in_sc.ptr + (8192 * 16 * 2) as u64,
                                4096,
                                Q4_D,
                                16,
                            )?;
                            let oi = static_pool.alloc_zeroed(Q4_D * 4096)?;
                            let os = if let Some(id) = pf_scale_ids[l].take() {
                                pf_qsa_arena.take(id)
                            } else {
                                static_pool.alloc_zeroed(Q4_D * 32 * 2)?
                            };
                            quant_sharded_e4m3(&k_out, oi.ptr, os.ptr, Q4_D, 4096, 32)?;
                            Some(Q4LayerPfW8 {
                                is_fp8: true,
                                attn_in_i8,
                                attn_in_sc,
                                attn_in_n: (8192, 4096, 0, 0),
                                attn_out_i8: Some((oi, os)),
                                attn_hc: build_hc_fp8(
                                    &mut static_pool,
                                    &format!("{lp}.attn_hyper_connection"),
                                )?,
                                mlp_hc: build_hc_fp8(
                                    &mut static_pool,
                                    &format!("{lp}.mlp_hyper_connection"),
                                )?,
                                shared: build_shared_fp8(&mut static_pool, &lp)?,
                            })
                        } else {
                            None
                        }
                    } else {
                        let sp = format!("{lp}.self_attn");
                        let k_q = format!("{sp}.q_proj.weight");
                        let k_k = format!("{sp}.k_proj.weight");
                        let k_v = format!("{sp}.v_proj.weight");
                        let k_o = format!("{sp}.o_proj.weight");
                        let k_idx = format!("{sp}.indexer.index_qk_proj.weight");
                        let has_idx = sharded
                            .get(&k_idx)
                            .is_some_and(|t| t.dtype == "BF16" && t.data.len() == 640 * Q4_D * 2);
                        let has_bf16 = has_dense_mat_for_fp8(&k_q, 8192, Q4_D)
                            && has_dense_mat_for_fp8(&k_k, 512, Q4_D)
                            && has_dense_mat_for_fp8(&k_v, 512, Q4_D)
                            && has_dense_mat_for_fp8(&k_o, Q4_D, 4096);
                        if has_bf16 {
                            let n3 = if has_idx { 640usize } else { 0usize };
                            let n_in = 8192 + 512 + 512 + n3;
                            let attn_in_i8 = if let Some(id) = pf_qsa_ids[l].take() {
                                pf_qsa_arena.take(id)
                            } else {
                                static_pool.alloc_zeroed(n_in * Q4_D)?
                            };
                            let attn_in_sc = static_pool.alloc_zeroed(n_in * 16 * 2)?;
                            quant_sharded_e4m3(
                                &k_q,
                                attn_in_i8.ptr,
                                attn_in_sc.ptr,
                                8192,
                                Q4_D,
                                16,
                            )?;
                            quant_sharded_e4m3(
                                &k_k,
                                attn_in_i8.ptr + (8192 * Q4_D) as u64,
                                attn_in_sc.ptr + (8192 * 16 * 2) as u64,
                                512,
                                Q4_D,
                                16,
                            )?;
                            quant_sharded_e4m3(
                                &k_v,
                                attn_in_i8.ptr + (8704 * Q4_D) as u64,
                                attn_in_sc.ptr + (8704 * 16 * 2) as u64,
                                512,
                                Q4_D,
                                16,
                            )?;
                            if has_idx {
                                quant_sharded_e4m3(
                                    &k_idx,
                                    attn_in_i8.ptr + (9216 * Q4_D) as u64,
                                    attn_in_sc.ptr + (9216 * 16 * 2) as u64,
                                    640,
                                    Q4_D,
                                    16,
                                )?;
                            }
                            let oi = static_pool.alloc_zeroed(Q4_D * 4096)?;
                            let os = if let Some(id) = pf_scale_ids[l].take() {
                                pf_qsa_arena.take(id)
                            } else {
                                static_pool.alloc_zeroed(Q4_D * 32 * 2)?
                            };
                            quant_sharded_e4m3(&k_o, oi.ptr, os.ptr, Q4_D, 4096, 32)?;
                            Some(Q4LayerPfW8 {
                                is_fp8: true,
                                attn_in_i8,
                                attn_in_sc,
                                attn_in_n: (8192, 512, 512, n3 as i32),
                                attn_out_i8: Some((oi, os)),
                                attn_hc: build_hc_fp8(
                                    &mut static_pool,
                                    &format!("{lp}.attn_hyper_connection"),
                                )?,
                                mlp_hc: build_hc_fp8(
                                    &mut static_pool,
                                    &format!("{lp}.mlp_hyper_connection"),
                                )?,
                                shared: build_shared_fp8(&mut static_pool, &lp)?,
                            })
                        } else {
                            None
                        }
                    }
                } else {
                    None
                };
                if let Some(e) = fp8_entry {
                    pf_layer_w8.push(Some(e));
                    continue;
                }
                let entry = match &layer.attn {
                    AttnLayerGpu::Gdn {
                        in_proj_qkv: DenseWeight::BlockQuant(bq_qkv),
                        in_proj_z: DenseWeight::BlockQuant(bq_z),
                        out_proj: DenseWeight::BlockQuant(bq_out),
                        ..
                    } if bq_qkv.fmt != Q4DenseFmt::Fp8
                        && bq_z.fmt != Q4DenseFmt::Fp8
                        && bq_out.fmt != Q4DenseFmt::Fp8 =>
                    {
                        let n_in = 8192usize + 4096usize;
                        let attn_in_i8 = static_pool.alloc_zeroed(n_in * Q4_D)?;
                        let attn_in_sc = static_pool.alloc_zeroed(n_in * 16 * 2)?;
                        launch_unpack(bq_qkv, attn_in_i8.ptr, attn_in_sc.ptr, 8192, Q4_D)?;
                        launch_unpack(
                            bq_z,
                            attn_in_i8.ptr + (8192 * Q4_D) as u64,
                            attn_in_sc.ptr + (8192 * 16 * 2) as u64,
                            4096,
                            Q4_D,
                        )?;
                        let oi = static_pool.alloc_zeroed(Q4_D * 4096)?;
                        let os = static_pool.alloc_zeroed(Q4_D * 32 * 2)?;
                        launch_unpack(bq_out, oi.ptr, os.ptr, Q4_D, 4096)?;
                        Some(Q4LayerPfW8 {
                            is_fp8: false,
                            attn_in_i8,
                            attn_in_sc,
                            attn_in_n: (8192, 4096, 0, 0),
                            attn_out_i8: Some((oi, os)),
                            attn_hc: None,
                            mlp_hc: None,
                            shared: None,
                        })
                    }
                    AttnLayerGpu::Qsa {
                        q_proj: DenseWeight::BlockQuant(bq_q),
                        k_proj: DenseWeight::BlockQuant(bq_k),
                        v_proj: DenseWeight::BlockQuant(bq_v),
                        o_proj: DenseWeight::BlockQuant(bq_o),
                        index_qk_proj,
                        ..
                    } if bq_q.fmt != Q4DenseFmt::Fp8
                        && bq_k.fmt != Q4DenseFmt::Fp8
                        && bq_v.fmt != Q4DenseFmt::Fp8
                        && bq_o.fmt != Q4DenseFmt::Fp8 =>
                    {
                        let bq_idx_opt = match index_qk_proj {
                            Some(DenseWeight::BlockQuant(bqi)) if bqi.fmt != Q4DenseFmt::Fp8 => {
                                Some(bqi)
                            }
                            _ => None,
                        };
                        let n3 = if bq_idx_opt.is_some() {
                            640usize
                        } else {
                            0usize
                        };
                        let n_in = 8192 + 512 + 512 + n3;
                        let attn_in_i8 = if let Some(id) = pf_qsa_ids[l].take() {
                            pf_qsa_arena.take(id)
                        } else {
                            static_pool.alloc_zeroed(n_in * Q4_D)?
                        };
                        let attn_in_sc = static_pool.alloc_zeroed(n_in * 16 * 2)?;
                        launch_unpack(bq_q, attn_in_i8.ptr, attn_in_sc.ptr, 8192, Q4_D)?;
                        launch_unpack(
                            bq_k,
                            attn_in_i8.ptr + (8192 * Q4_D) as u64,
                            attn_in_sc.ptr + (8192 * 16 * 2) as u64,
                            512,
                            Q4_D,
                        )?;
                        launch_unpack(
                            bq_v,
                            attn_in_i8.ptr + (8704 * Q4_D) as u64,
                            attn_in_sc.ptr + (8704 * 16 * 2) as u64,
                            512,
                            Q4_D,
                        )?;
                        if let Some(bqi) = bq_idx_opt {
                            launch_unpack(
                                bqi,
                                attn_in_i8.ptr + (9216 * Q4_D) as u64,
                                attn_in_sc.ptr + (9216 * 16 * 2) as u64,
                                640,
                                Q4_D,
                            )?;
                        }
                        let oi = static_pool.alloc_zeroed(Q4_D * 4096)?;
                        let os = static_pool.alloc_zeroed(Q4_D * 32 * 2)?;
                        launch_unpack(bq_o, oi.ptr, os.ptr, Q4_D, 4096)?;
                        Some(Q4LayerPfW8 {
                            is_fp8: false,
                            attn_in_i8,
                            attn_in_sc,
                            attn_in_n: (8192, 512, 512, n3 as i32),
                            attn_out_i8: Some((oi, os)),
                            attn_hc: None,
                            mlp_hc: None,
                            shared: None,
                        })
                    }
                    _ => None,
                };
                pf_layer_w8.push(entry);
            }
            if want_pf_fp8 {
                pf_final_hc_w8 = build_hc_fp8(
                    &mut static_pool,
                    "model.language_model.hyper_connection_mixer",
                )?
                .map(|h| (true, h));
            }
            ctx.sync_compute()?;
            drop(tmp_bf16);
        } else {
            for _ in 0..num_layers {
                pf_layer_w8.push(None);
                pf_layer_nvfp4.push(None);
            }
        }
        if shared_q6
            && (pf_layer_w8.iter().flatten().filter(|w| w.is_fp8).count() != num_layers
                || pf_layer_nvfp4.iter().any(Option::is_some))
        {
            return Err("adaptive Q6 requires resident FP8 prefill for every layer".into());
        }
        // Pack all single-token decode scratch buffers into one exact contiguous arena (`#772`).
        let mut dec_plan = DeviceArenaPlan::new(DEVICE_ARENA_DEFAULT_ALIGN)?;
        let id_d_hc = dec_plan.reserve(Q4_HC_D * 4)?;
        let id_d_hc_norm = dec_plan.reserve(Q4_HC_D * 4)?;
        let id_d_hc_low = dec_plan.reserve((8 * Q4_HC_LOW + 64) * 4)?;
        let id_d_hc_inj = dec_plan.reserve(4 * 4)?;
        let id_d_x = dec_plan.reserve(Q4_D * 4)?;
        let id_d_branch = dec_plan.reserve(Q4_D * 4)?;
        let id_d_ple_emb = dec_plan.reserve(Q4_D * 4)?;
        let id_d_ple_key = dec_plan.reserve(Q4_HC_D * 4)?;
        let id_d_ple_val = dec_plan.reserve(Q4_D * 4)?;
        let id_d_qkv = dec_plan.reserve(8192 * 4)?;
        let id_d_z = dec_plan.reserve(4096 * 4)?;
        let id_d_a = dec_plan.reserve(32 * 4)?;
        let id_d_b = dec_plan.reserve(32 * 4)?;
        let id_d_attn_out = dec_plan.reserve(4096 * 4)?;
        let id_d_q_rot = dec_plan.reserve(4096 * 4)?;
        let id_d_q_gate = dec_plan.reserve(4096 * 4)?;
        let id_d_qsa_split_out = dec_plan.reserve(32 * 16 * 256 * 4)?;
        let id_d_qsa_split_ml = dec_plan.reserve(32 * 16 * 2 * 4)?;
        let id_d_k_tmp = dec_plan.reserve(512 * 4)?;
        let id_d_v_tmp = dec_plan.reserve(512 * 4)?;
        let id_d_idx_proj = dec_plan.reserve(640 * 4)?;
        let id_d_idx_q = dec_plan.reserve(4 * 128 * 4)?;
        let id_d_idx_scores = dec_plan.reserve(((max_ctx >> 2) + 16) * 4)?;
        let id_d_sel_blocks = dec_plan.reserve(512 * 4)?;
        let id_d_router_logits = dec_plan.reserve(Q4_EXP * 4)?;
        let id_d_top8_ids = dec_plan.reserve(Q4_TOP_K * 4)?;
        let id_d_top8_w = dec_plan.reserve(Q4_TOP_K * 4)?;
        let id_d_moe_mid = dec_plan.reserve(Q4_TOP_K * Q4_MOE_FF * 4)?;
        let id_d_solo_exp_offsets = dec_plan.reserve(8192 * 4)?;
        let id_d_solo_exp_tok = dec_plan.reserve(Q4_TOP_K * 4)?;
        let id_d_solo_exp_slot = dec_plan.reserve(Q4_TOP_K * 4)?;
        let id_d_solo_moe_down_out = dec_plan.reserve(Q4_TOP_K * Q4_D * 4)?;
        let id_d_flist_xq = dec_plan.reserve(Q4_TOP_K * 512 * 4)?;
        let id_d_flist_xsc = dec_plan.reserve(Q4_TOP_K * 16 * 4)?;
        let id_d_sh_g = dec_plan.reserve(Q4_MOE_FF * 4)?;
        let id_d_sh_u = dec_plan.reserve(Q4_MOE_FF * 4)?;
        let id_d_sh_mid = dec_plan.reserve(Q4_MOE_FF * 4)?;
        let id_d_sh_out = dec_plan.reserve(Q4_D * 4)?;
        let id_d_sh_gate = dec_plan.reserve(4)?;
        let id_d_logits = dec_plan.reserve(Q4_VOCAB * 4)?;
        let id_d_last_logits_x = dec_plan.reserve(Q4_D * 4)?;
        let id_d_argmax = dec_plan.reserve(4)?;
        let id_d_step_meta = dec_plan.reserve(8)?;
        let id_d_sample_part = dec_plan.reserve(16 * 64 * 16)?;
        let mut dec_arena = dec_plan.build_zeroed(&ctx)?;
        drop(static_pool);
        let (raw_free_after, _) = ctx.mem_info()?;
        let used_after_pf = raw_total_vram.saturating_sub(raw_free_after);
        let free_after = vram_budget_override.map_or(raw_free_after, |b| {
            raw_free_after.min(b.saturating_sub(used_after_pf))
        });
        let used_gib = (total_vram.saturating_sub(free_after)) as f64 / (1u64 << 30) as f64;
        let tot_gib = total_vram as f64 / (1u64 << 30) as f64;
        let mode_str = if is_flist {
            if use_q8_dense {
                "FLIST-v2+Q8Dense"
            } else {
                "FLIST-v2"
            }
        } else if is_nvfp4 {
            "NVFP4"
        } else if is_fp8 {
            "FP8-Official"
        } else {
            "BF16-Ref"
        };
        let dedup_note = if unique_weight_layers < num_layers {
            format!(
                " | Dedup: {}/{} unique (-{} cloned)",
                unique_weight_layers,
                num_layers,
                num_layers - unique_weight_layers
            )
        } else {
            String::new()
        };
        eprintln!(
            "[Qwen4GpuEngine] Loaded {} (mode={}, dense_hc={} [{:.3} GB/tok, cache_hit={}, {:.2}s], kv={}, max_ctx={}, zero_norm={}) on {} in {:.2}s | VRAM {:.2}/{:.2} GiB | MoE: {}/{} VRAM + {}/{} HostPinned{}",
            dir.display(),
            mode_str,
            dense_quant_profile.short_name(),
            dense_quant_profile.dense_shared_hc_gb_per_tok(),
            bq_cache_hit,
            quant_secs,
            match kv_mode {
                2 => "NVFP4",
                1 => "INT8",
                _ => "FP16",
            },
            max_ctx,
            zero_centered == 1,
            ctx.device_name,
            t0.elapsed().as_secs_f64(),
            used_gib,
            tot_gib,
            resident_layers,
            num_layers,
            spilled_layers,
            num_layers,
            dedup_note,
        );

        let use_wy_fp8_prefill = gdn_wy_fp8_allowed(
            ctx.compute_capability(),
            exact_cross_sku_parity,
            prefill_dense_nvfp4.is_enabled()
                || (is_flist
                    && std::env::var("LEANSONIC_Q4_PF_WY_FP8").ok().as_deref() != Some("0")),
        );
        let hc_bf16_env_allowed =
            std::env::var("LEANSONIC_Q4_PF_HC_BF16").ok().as_deref() != Some("0");
        let pf_scratch = if free_after >= 2usize * 1024 * 1024 * 1024
            && !unified_nvfp4_opt
            && !(is_16gb_tier && planned_slots > 1)
        {
            let all_hc_bq = !matches!(final_hc.mix_down, DenseWeight::Bf16(_))
                && layers.iter().all(|layer| {
                    matches!(
                        (&layer.attn_hc.mix_down, &layer.attn_hc.mix_up),
                        (DenseWeight::BlockQuant(_), DenseWeight::BlockQuant(_))
                    ) && matches!(
                        (&layer.mlp_hc.mix_down, &layer.mlp_hc.mix_up),
                        (DenseWeight::BlockQuant(_), DenseWeight::BlockQuant(_))
                    )
                });
            let compact_16gb = compact_16gb_allowed(
                is_flist,
                all_hc_bq,
                use_wy_fp8_prefill,
                hc_bf16_env_allowed,
                false,
            );
            Some(Q4PrefillScratch::alloc_with_mode(&ctx, compact_16gb)?)
        } else {
            None
        };

        let h_step_meta = PinnedHostBuf::alloc_zeroed(&ctx, 16)?;
        unsafe {
            let meta_u32 = core::slice::from_raw_parts_mut(h_step_meta.host_ptr as *mut u32, 4);
            meta_u32[2] = f32::NEG_INFINITY.to_bits();
        }
        let cert_head = match &lm_head {
            DenseWeight::Bf16(w_buf) => super::cert_head::Q4CertHeadGpu::try_new(
                &ctx,
                fns._module,
                w_buf.ptr,
                final_hc.hc_norm.ptr,
                zero_centered,
                spilled_layers,
            )?,
            _ => None,
        };
        drop(bq_cache);
        let ple_quant_mode = crate::ple_quant::PleQuantMode::from_env()?;
        let engram_ssd_on = crate::engram_ssd::EngramSsdConfig::from_env().enabled;
        if engram_ssd_on || ple_quant_mode.is_4bit() {
            sharded.release_mmap_pages();
        }
        if !engram_ssd_on && ple_quant_mode.is_4bit() {
            if let Some(ple) = layers.get_mut(1).and_then(|ly| ly.ple.as_mut()) {
                let t_pq = Instant::now();
                let mut specs = Vec::with_capacity(ple.shard_keys.len());
                for k in &ple.shard_keys {
                    let (path, off, len, dtype) = sharded
                        .tensor_file_location(k)
                        .ok_or_else(|| format!("missing PLE shard location for {k}"))?;
                    specs.push(crate::ple_quant::PleSourceShard {
                        path,
                        file_offset: off,
                        byte_len: len as usize,
                        is_fp8: dtype == "F8_E4M3",
                    });
                }
                let threads = std::thread::available_parallelism()
                    .map(|n| n.get().min(16))
                    .unwrap_or(8);
                let qt = crate::ple_quant::PleQuantTable::load_streaming(
                    ple_quant_mode,
                    &specs,
                    &ple.fp8_lut,
                    threads,
                )?;
                eprintln!(
                    "[Qwen4PleQuant] Enabled --ple-quant {} ({:.2} GiB THP host RAM, thp={}/{}, 0B SSD I/O, quantized in {:.2}s)",
                    qt.mode().as_str(),
                    qt.total_bytes() as f64 / (1u64 << 30) as f64,
                    qt.thp_shards(),
                    qt.num_shards(),
                    t_pq.elapsed().as_secs_f64()
                );
                ple.quant_table = Some(qt);
            }
        }
        // Issue #655 Track 2: Evict OS page-cache pages (`POSIX_FADV_DONTNEED`) for all
        // VRAM-resident weights after upload, preserving any Host-mmap-backed PLE/Engram tensors.
        let keep_ple_keys: std::collections::HashSet<&str> = layers
            .iter()
            .filter_map(|l| l.ple.as_ref())
            .filter(|p| p.quant_table.is_none() && p.ssd_store.is_none())
            .flat_map(|p| p.shard_keys.iter().map(String::as_str))
            .collect();
        let t_evict = std::time::Instant::now();
        let (evicted_bytes, evict_syscalls) =
            sharded.evict_vram_resident_pages(|name| keep_ple_keys.contains(name));
        if evicted_bytes > 0 {
            eprintln!(
                "[Qwen4GpuEngine] Evicted {:.2} GiB VRAM-weight OS page cache ({} syscalls, {:.2} ms)",
                evicted_bytes as f64 / (1u64 << 30) as f64,
                evict_syscalls,
                t_evict.elapsed().as_secs_f64() * 1000.0,
            );
        }
        let mut sh_stream: crate::cuda_ffi::CUstream = core::ptr::null_mut();
        let mut ev_sh_fork: crate::cuda_ffi::CUevent = core::ptr::null_mut();
        let mut ev_sh_join: crate::cuda_ffi::CUevent = core::ptr::null_mut();
        let sh_ok = unsafe {
            let rc_s = (ctx.api.cuStreamCreate)(&mut sh_stream, 1); // CU_STREAM_NON_BLOCKING
            let rc_f = (ctx.api.cuEventCreate)(&mut ev_sh_fork, 2); // CU_EVENT_DISABLE_TIMING
            let rc_j = (ctx.api.cuEventCreate)(&mut ev_sh_join, 2); // CU_EVENT_DISABLE_TIMING
            if rc_s != 0 || rc_f != 0 || rc_j != 0 {
                if !ev_sh_fork.is_null() {
                    let _ = (ctx.api.cuEventDestroy_v2)(ev_sh_fork);
                    ev_sh_fork = core::ptr::null_mut();
                }
                if !ev_sh_join.is_null() {
                    let _ = (ctx.api.cuEventDestroy_v2)(ev_sh_join);
                    ev_sh_join = core::ptr::null_mut();
                }
                if !sh_stream.is_null() {
                    if let Some(destroy) = ctx.api.cuStreamDestroy_v2 {
                        let _ = destroy(sh_stream);
                    }
                    sh_stream = core::ptr::null_mut();
                }
                eprintln!(
                    "[qwen4] shared-expert overlap disabled (stream={rc_s}, fork={rc_f}, join={rc_j})"
                );
                false
            } else {
                true
            }
        };
        let use_sh_overlap = sh_ok
            && !sh_stream.is_null()
            && !ev_sh_fork.is_null()
            && !ev_sh_join.is_null()
            && std::env::var("LEANSONIC_Q4_SH_OVERLAP").ok().as_deref() != Some("0");
        let hot_env = Q4HotEnv::from_env();
        let init_bevy_cache =
            if unified_nvfp4_opt && hot_env.pf_pool_coop && ctx.vmm_granule_bytes().is_some() {
                super::bevy_scheduler::BevyExpertCache::alloc_for_engine_with_headroom_and_cap(
                    &ctx,
                    &layers,
                    spilled_layers,
                    5_056,
                    Some(crate::generated_spec::Q4_PF_16K_BASE_POOL_SLOTS_1664B_SSOT),
                )?
            } else {
                None
            };
        Ok(Self {
            d_hc: dec_arena.take(id_d_hc),
            d_hc_norm: dec_arena.take(id_d_hc_norm),
            d_hc_low: dec_arena.take(id_d_hc_low),
            d_hc_inj: dec_arena.take(id_d_hc_inj),
            d_x: dec_arena.take(id_d_x),
            d_branch: dec_arena.take(id_d_branch),
            d_ple_emb: dec_arena.take(id_d_ple_emb),
            d_ple_key: dec_arena.take(id_d_ple_key),
            d_ple_val: dec_arena.take(id_d_ple_val),
            d_qkv: dec_arena.take(id_d_qkv),
            d_z: dec_arena.take(id_d_z),
            d_a: dec_arena.take(id_d_a),
            d_b: dec_arena.take(id_d_b),
            d_attn_out: dec_arena.take(id_d_attn_out),
            d_q_rot: dec_arena.take(id_d_q_rot),
            d_q_gate: dec_arena.take(id_d_q_gate),
            d_qsa_split_out: dec_arena.take(id_d_qsa_split_out),
            d_qsa_split_ml: dec_arena.take(id_d_qsa_split_ml),
            d_k_tmp: dec_arena.take(id_d_k_tmp),
            d_v_tmp: dec_arena.take(id_d_v_tmp),
            d_idx_proj: dec_arena.take(id_d_idx_proj),
            d_idx_q: dec_arena.take(id_d_idx_q),
            d_idx_scores: dec_arena.take(id_d_idx_scores),
            d_sel_blocks: dec_arena.take(id_d_sel_blocks),
            d_router_logits: dec_arena.take(id_d_router_logits),
            d_top8_ids: dec_arena.take(id_d_top8_ids),
            d_top8_w: dec_arena.take(id_d_top8_w),
            d_moe_mid: dec_arena.take(id_d_moe_mid),
            d_solo_exp_offsets: dec_arena.take(id_d_solo_exp_offsets),
            d_solo_exp_tok: dec_arena.take(id_d_solo_exp_tok),
            d_solo_exp_slot: dec_arena.take(id_d_solo_exp_slot),
            d_solo_moe_down_out: dec_arena.take(id_d_solo_moe_down_out),
            d_flist_xq: dec_arena.take(id_d_flist_xq),
            d_flist_xsc: dec_arena.take(id_d_flist_xsc),
            d_sh_g: dec_arena.take(id_d_sh_g),
            d_sh_u: dec_arena.take(id_d_sh_u),
            d_sh_mid: dec_arena.take(id_d_sh_mid),
            d_sh_out: dec_arena.take(id_d_sh_out),
            d_sh_gate: dec_arena.take(id_d_sh_gate),
            d_logits: dec_arena.take(id_d_logits),
            d_last_logits_x: dec_arena.take(id_d_last_logits_x),
            logits_dirty: core::cell::Cell::new(false),
            logits_dirty_forbid: core::cell::Cell::new(false),
            logits_dirty_allow_bitset: core::cell::Cell::new(false),
            cert_head,
            d_argmax: dec_arena.take(id_d_argmax),
            d_step_meta: dec_arena.take(id_d_step_meta),
            h_ple_emb: PinnedHostBuf::alloc_zeroed(&ctx, Q4_D * 4)?,
            h_step_meta,
            decode_graph_logits: [None, None],
            decode_graph_nologits: [None, None],
            decode_prefix_graph: [None, None],
            graph_capture_failed: false,
            pf_scratch,
            extra_slots: Vec::new(),
            active_slot: 0,
            d_logits_c4: None,
            d_argmax_c4: None,
            ms_decode_scratch: None,
            ms_verify_snap: None,
            shared_prefix: None,
            model_dir: dir.to_path_buf(),
            mtp: None,
            dflash2: None,
            verify_snap: None,
            loop_adapter,
            bkv_fns: bounded_kv::Q4BoundedKvFns::try_load(&ctx, fns._module),
            bounded_kv: if let Some((frame, phys_cap)) = bkv_cfg {
                let rt = bounded_kv::Q4BoundedKvRuntime::alloc(&ctx, frame, phys_cap, &layers)?;
                eprintln!(
                    "[Qwen4BoundedKV] Opt-in Cosine KV Merge active (#871): frame={}+{}+{}+{}={} (phys_cap={}, logical max_ctx={})",
                    frame.sinks, frame.summary_slots, frame.recent_window, frame.headroom, frame.capacity(), phys_cap, max_ctx
                );
                Some(rt)
            } else {
                None
            },
            d_allow_bitset: None,
            d_logits_dirty_allow_bitset: None,
            allow_bitset_active: false,
            slot_masks: slot_masks_897::Q4SlotMaskBank::new(),
            suffix_cursors: crate::spec_curvek::Q4SlotSuffixBank::new(),
            use_mxf4_moe_prefill: ctx.compute_capability().is_some_and(|(maj, _)| maj == 12)
                && std::env::var("LEANSONIC_Q4_NVFP4_PREFILL").ok().as_deref() != Some("bf16"),
            use_w4a4_1term_prefill: ctx.compute_capability().is_some_and(|(maj, _)| maj == 12)
                && std::env::var("LEANSONIC_Q4_PF_W4A4_1TERM").ok().as_deref() != Some("0"),
            sm_count,
            l2_cache_bytes,
            pf_layer_w8,
            pf_layer_nvfp4,
            pf_final_hc_w8,
            prefill_dense_nvfp4,
            use_wy_fp8_prefill,
            use_mxf4_moe_decode: ctx.compute_capability().is_some_and(|(maj, _)| maj == 12)
                && std::env::var("LEANSONIC_Q4_TC_MOE")
                    .ok()
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
            sh_stream,
            ev_sh_fork,
            ev_sh_join,
            use_sh_overlap,
            ssm_parity: 0,
            decode_sparse_active: false,
            decode_qsa_cluster_active: false,
            qsa_idx_q8_1567: if qsa_q8_1567_active {
                Some(QsaIdxQ8State1567::alloc(
                    &ctx,
                    max_idx_blocks_qsa,
                    1,
                    num_qsa_layers,
                )?)
            } else {
                None
            },
            qsa_q8_enabled_1567: true,
            qsa_q8_delta_scale_1567: 1.0,
            decode_qsa_q8_active_1567: false,
            hot_env,
            verify_sparse_active: false,
            sampling_temp: 0.0,
            sampling_top_p: 1.0,
            sampling_top_k: crate::certified_head::resolve_sampling_top_k_from_env()?,
            cert_head_topk: std::env::var("LEANSONIC_CERT_HEAD_TOPK")
                .ok()
                .is_some_and(|v| {
                    let s = v.trim();
                    s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
                }),
            #[cfg(test)]
            force_dense_sample: false,
            #[cfg(test)]
            exact_cpu_topk_ref: false,
            sampling_seed: 42,
            d_sample_part: dec_arena.take(id_d_sample_part),
            h_sample_out: PinnedHostBuf::alloc_zeroed(&ctx, 16 * 65 * 8)?,
            last_mtp_q_pmfs: Vec::new(),
            has_multilingual_tok: core::cell::Cell::new(false),
            d_cert_round_stats: DeviceBuf::alloc_zeroed(&ctx, 24)?,
            ctx,
            fns,
            sharded,
            embed_tokens,
            final_hc,
            lm_head,
            inv_freq32,
            flist_lut,
            layers,
            num_layers,
            num_gdn_layers,
            num_qsa_layers,
            canonical_weight_layer,
            unique_weight_layers,
            zero_centered,
            kv_mode,
            max_ctx,
            pos: 0,
            has_decode_tokens: false,
            align64_snap: None,
            align64_snap_meta: None,
            resident_layers,
            spilled_layers,
            is_flist,
            dense_quant_profile,
            forbid_thinking: false,
            qsa_int_base2_max: std::env::var("LEANSONIC_QSA_INT_MAX")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
            qsa_fused_verify: std::env::var("LEANSONIC_Q4_QSA_FUSED_VERIFY")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
            certified_rounding: std::env::var("LEANSONIC_CERTIFIED_ROUNDING")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
            tree_spec_enabled: false,
            weaver_tree_enabled: true,
            linear_dmtp_mode_1663: 0,
            ultra_high_ema_decline_suffix_1663: true,
            pctree: weaver_tree::PcTreeConfig::from_env(),
            taps_budget_max: None,
            tree_spec_tau: None,
            adaptive_q6: shared_q6,
            online_spec: None,
            spec_windows: 0,
            mtp_tree_fires: 0,
            mtp_tree_rescues: 0,
            suffix_copy_streak: 0,
            suffix_copy_cooldown: 0,
            weaver_rb_free_hits: 0,
            weaver_rb_total: 0,
            bevy_enabled: true,
            bevy_cache: std::cell::RefCell::new(init_bevy_cache),
            qsa_score_mode_1696: 2,
            moe_calib_capture: std::cell::RefCell::new(None),
            ple_prev1: Q4_PLE_EOS_ID,
            ple_prev2: Q4_PLE_EOS_ID,
        })
    }
}
