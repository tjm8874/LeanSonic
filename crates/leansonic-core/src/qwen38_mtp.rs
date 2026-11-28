//! Qwen3.8-Flash-Next built-in MTP drafter (`language_model.mtp.*`, 76 tensors, #248 Track 3).
//!
//! The MTP head is one full-attention decoder layer that sees the target's hyper-connection
//! state after its last layer (`hc_hidden`, `[4, 2560]`, before the output mixer) together with
//! the next token:
//!
//! ```text
//! e      = fc_embedding(GemmaRMSNorm_2560(embed(tok_{t+1})))
//! h      = GemmaRMSNorm_10240(hc_hidden_t)            (all four streams together)
//! hc_s   = fc_hidden(h_s) + e                          (s = 0..3)
//! hc     = layer(hc, pos)                              (QSA attention + 512-expert MoE)
//! logits = lm_head(hyper_connection_mixer(hc))         (no final norm, shared lm_head)
//! ```
//!
//! and drafts `tok_{t+2}`. The layer reuses the `kernels/qwen38_sm120.cu` kernels through the same
//! C ABI; only the input fusion lives in `kernels/qwen38_mtp_sm120.cu`. The drafter keeps its own
//! KV cache and position, and borrows the target's embedding table and LM head (`Q4Ref`), which
//! must live in the same CUDA context.
//!
//! `spec_decode_tokens_auto` (`--spec auto`, #297) mixes this drafter with the zero-weight
//! [`crate::qwen38_suffix_drafter::SuffixDrafter`] under an online
//! [`crate::qwen38_suffix_drafter::DraftPolicy`].
//!
//! Attribution: the hybrid suffix + MTP draft/verify design is a clean-room reimplementation
//! of ideas learned from Basalt (<https://github.com/jesdga95/basalt>, MIT License,
//! Copyright (c) jesdga95 and contributors) and Strata (<https://github.com/Niko1221/Strata>,
//! MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors). No code was copied;
//! see `CREDITS.md`.

use core::ffi::c_void;
use std::ffi::CString;
use std::sync::Arc;

use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUfunction, CUmodule, CUstream, CudaContextHandle, DeviceBuf,
    PinnedHostBuf,
};
use crate::qwen38_gpu::{
    Q38_D, Q38_EXP, Q38_HC, Q38_HC_D, Q38_HC_LOW, Q38_MOE_FF, Q38_TOP_K, Q38_VOCAB,
};
use crate::safetensors::ShardedSafeTensors;

macro_rules! kargs {
    ($($arg:ident),+ $(,)?) => {
        [ $(core::ptr::from_mut(&mut $arg).cast::<c_void>()),+ ]
    };
}

const MTP: &str = "language_model.mtp";

/// Target-owned group-32 weight planes. For affine Q4, `bi` points to the BF16
/// biases and `w` packs eight nibbles per word. Symmetric Q8 has no biases
/// (`bi == 0`) and stores one signed code per byte. Both store BF16 scales.
#[derive(Clone, Copy, Debug)]
pub struct Group32Ref {
    pub w: CUdeviceptr,
    pub sc: CUdeviceptr,
    pub bi: CUdeviceptr,
    pub rows: i32,
    pub cols: i32,
}

/// Source-compatible name for the existing public matrix handle.
pub type Q4Ref = Group32Ref;

struct Q4 {
    w: DeviceBuf,
    sc: DeviceBuf,
    bi: DeviceBuf,
    rows: i32,
    cols: i32,
}

impl Q4 {
    fn load(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        parts: &[(&str, usize)],
        cols: usize,
    ) -> Result<Self, String> {
        let (mut w, mut sc, mut bi, mut rows) = (Vec::new(), Vec::new(), Vec::new(), 0usize);
        for &(prefix, r) in parts {
            w.extend_from_slice(
                st.require(&format!("{prefix}.weight"), "U32", &[r, cols / 8])
                    .data,
            );
            sc.extend_from_slice(
                st.require(&format!("{prefix}.scales"), "BF16", &[r, cols / 32])
                    .data,
            );
            bi.extend_from_slice(
                st.require(&format!("{prefix}.biases"), "BF16", &[r, cols / 32])
                    .data,
            );
            rows += r;
        }
        Ok(Self {
            w: DeviceBuf::from_host_bytes(ctx, &w)?,
            sc: DeviceBuf::from_host_bytes(ctx, &sc)?,
            bi: DeviceBuf::from_host_bytes(ctx, &bi)?,
            rows: rows as i32,
            cols: cols as i32,
        })
    }

    fn r(&self) -> Q4Ref {
        Q4Ref {
            w: self.w.ptr,
            sc: self.sc.ptr,
            bi: self.bi.ptr,
            rows: self.rows,
            cols: self.cols,
        }
    }
}

fn f32_norm(
    ctx: &Arc<CudaContextHandle>,
    st: &ShardedSafeTensors,
    name: &str,
    n: usize,
    add_one: bool,
) -> Result<DeviceBuf, String> {
    let tensor = st.require(name, "BF16", &[n]);
    let off = crate::qwen38_norm::offset(name, tensor.data, add_one);
    let v: Vec<u8> = tensor
        .to_u16_vec()
        .into_iter()
        .flat_map(|u| (off + f32::from_bits(u32::from(u) << 16)).to_le_bytes())
        .collect();
    DeviceBuf::from_host_bytes(ctx, &v)
}

struct Hc {
    norm: DeviceBuf,
    down: Q4,
    up: Q4,
    inject: Option<Q4>,
}

fn load_hc(
    ctx: &Arc<CudaContextHandle>,
    st: &ShardedSafeTensors,
    p: &str,
    zero_centered: bool,
    inject: bool,
) -> Result<Hc, String> {
    Ok(Hc {
        norm: f32_norm(
            ctx,
            st,
            &format!("{p}.hc_norm.weight"),
            Q38_HC_D,
            zero_centered,
        )?,
        down: Q4::load(
            ctx,
            st,
            &[(&format!("{p}.input_mix_weight_down"), Q38_HC_LOW)],
            Q38_HC_D,
        )?,
        up: Q4::load(
            ctx,
            st,
            &[(&format!("{p}.input_mix_weight_up"), Q38_HC_D)],
            Q38_HC_LOW,
        )?,
        inject: if inject {
            Some(Q4::load(
                ctx,
                st,
                &[(&format!("{p}.block_inject_weight"), Q38_HC)],
                Q38_HC_D,
            )?)
        } else {
            None
        },
    })
}

/// Byte layout of one `switch_mlp` slab, supporting `0-ULP` Z24 (`1,425 MiB`) or BF16 (`1,500 MiB`).
const SW_W: usize = Q38_EXP * Q38_MOE_FF * Q38_D / 2; // 400 MiB
const SW_SB: usize = SW_W / 8; // 50 MiB
const SW_PROJ: usize = SW_W + 2 * SW_SB;
const SW_LAYER: usize = 3 * SW_PROJ;
const SW_GROUPS: usize = 26_214_400;
const SW_Z24_LO: usize = SW_GROUPS * 2; // 50 MiB
const SW_Z24_HI: usize = SW_GROUPS; // 25 MiB
const SW_Z24_PROJ: usize = SW_W + SW_Z24_LO + SW_Z24_HI; // 475 MiB
const SW_Z24_LAYER: usize = 3 * SW_Z24_PROJ; // 1,425 MiB

enum Slab {
    Vram(DeviceBuf),
    Pinned(PinnedHostBuf),
}

impl Slab {
    fn ptr(&self) -> CUdeviceptr {
        match self {
            Slab::Vram(b) => b.ptr,
            Slab::Pinned(b) => b.dev_ptr,
        }
    }
}

struct Fns {
    _q38: CUmodule,
    _mtp: CUmodule,
    embed: CUfunction,
    embed_q8: Option<CUfunction>,
    head_q8: Option<CUfunction>,
    q4: CUfunction,
    q4_2560: CUfunction,
    q4_10k: CUfunction,
    hc_norm4: CUfunction,
    hc_down_inj_10k: CUfunction,
    hc_up_mix4: CUfunction,
    hc_inject4_vec: CUfunction,
    qsa_prep: CUfunction,
    qsa_score: CUfunction,
    qsa_select: CUfunction,
    qsa_attn: CUfunction,
    router: CUfunction,
    topk: CUfunction,
    moe_up: CUfunction,
    moe_up_z24: CUfunction,
    moe_down: CUfunction,
    moe_down_z24: CUfunction,
    argmax: CUfunction,
    rmsnorm: CUfunction,
    add_bcast4: CUfunction,
}

fn discover_cubin(env: &str, filename: &str) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var(env) {
        let pb = std::path::PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in [
                std::path::PathBuf::from(filename),
                std::path::PathBuf::from(format!("../../build/{filename}")),
                std::path::PathBuf::from(format!("../build/{filename}")),
            ] {
                let cand = dir.join(rel);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    let cwd = std::path::PathBuf::from(format!("build/{filename}"));
    if cwd.is_file() {
        return Some(cwd);
    }
    None
}

pub(crate) fn load_module(
    ctx: &Arc<CudaContextHandle>,
    env: &str,
    filename: &str,
    src: &str,
) -> Result<CUmodule, String> {
    let image = match discover_cubin(env, filename) {
        Some(p) => {
            let mut raw = std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
            raw.push(0);
            raw
        }
        None => crate::cuda_ffi::compile_cuda_to_ptx_nvrtc(
            &src.replace(
                "#include \"include/leansonic_verified.cuh\"",
                &include_str!("../../../kernels/include/leansonic_verified.cuh")
                    .replace("#include <stdint.h>", ""),
            ),
            "compute_120a",
        )?,
    };
    let mut m: CUmodule = core::ptr::null_mut();
    unsafe {
        check_cu(
            (ctx.api.cuModuleLoadData)(&mut m, image.as_ptr().cast()),
            env,
        )?
    };
    Ok(m)
}

fn get(ctx: &Arc<CudaContextHandle>, m: CUmodule, name: &str) -> Result<CUfunction, String> {
    let c = CString::new(name).unwrap();
    let mut f: CUfunction = core::ptr::null_mut();
    unsafe { check_cu((ctx.api.cuModuleGetFunction)(&mut f, m, c.as_ptr()), name)? };
    Ok(f)
}

/// The MTP drafter (one decoder layer + its own KV cache and position).
pub struct Qwen38MtpDrafter {
    ctx: Arc<CudaContextHandle>,
    fns: Fns,
    max_ctx: usize,
    pos: usize,
    // Input fusion.
    norm_emb: DeviceBuf,
    norm_hid: DeviceBuf,
    fc_emb: Q4,
    fc_hid: Q4,
    // Layer.
    attn_hc: Hc,
    mlp_hc: Hc,
    qkv_idx: Q4,
    o_proj: Q4,
    q_norm: DeviceBuf,
    k_norm: DeviceBuf,
    iq_norm: DeviceBuf,
    ik_norm: DeviceBuf,
    k_cache: DeviceBuf,
    v_cache: DeviceBuf,
    idx_raw_k: DeviceBuf,
    idx_block_k: DeviceBuf,
    router: DeviceBuf,
    sh_gu: Q4,
    sh_down: Q4,
    switch: Slab,
    z24_bases: Option<(u32, u32)>,
    mixer: Hc,
    inv_freq32: DeviceBuf,
    // Scratch.
    d_tok: DeviceBuf,
    d_pos: DeviceBuf,
    d_out_tok: DeviceBuf,
    d_embed_hc: DeviceBuf,
    d_e: DeviceBuf,
    d_e_proj: DeviceBuf,
    d_h: DeviceBuf,
    d_hc: DeviceBuf,
    d_hc_normed: DeviceBuf,
    d_hc_low: DeviceBuf,
    d_hc_inj4: DeviceBuf,
    d_mixed: DeviceBuf,
    d_branch: DeviceBuf,
    d_qsa_proj: DeviceBuf,
    d_q_rot: DeviceBuf,
    d_q_gate: DeviceBuf,
    d_idx_q: DeviceBuf,
    d_scores: DeviceBuf,
    d_mask: DeviceBuf,
    d_attn_out: DeviceBuf,
    d_router_logits: DeviceBuf,
    d_sel_ids: DeviceBuf,
    d_sel_wts: DeviceBuf,
    d_act11: DeviceBuf,
    d_logits: DeviceBuf,
    /// Whether the 1.43 GiB MoE slab is in VRAM (`false`: pinned host memory).
    pub moe_in_vram: bool,
}

unsafe impl Send for Qwen38MtpDrafter {}

impl Qwen38MtpDrafter {
    /// Returns `true` when the checkpoint contains the built-in `language_model.mtp.*` head.
    pub fn has_mtp_weights(eng: &crate::qwen38_gpu::Qwen38GpuEngine) -> bool {
        eng.sharded_safetensors()
            .get(&format!("{MTP}.pre_fc_norm_embedding.weight"))
            .is_some()
    }

    /// Borrows `(embed, lm_head)` `Q4Ref` handles from a loaded [`crate::qwen38_gpu::Qwen38GpuEngine`].
    pub fn target_q4_refs(eng: &crate::qwen38_gpu::Qwen38GpuEngine) -> (Q4Ref, Q4Ref) {
        let (ew, esc, ebi) = eng.embed_ptrs();
        let (lw, lsc, lbi, lrows, lcols) = eng.lm_head_ptrs();
        (
            Q4Ref {
                w: ew,
                sc: esc,
                bi: ebi,
                rows: Q38_VOCAB as i32,
                cols: Q38_D as i32,
            },
            Q4Ref {
                w: lw,
                sc: lsc,
                bi: lbi,
                rows: lrows,
                cols: lcols,
            },
        )
    }

    /// Convenience constructor loading `language_model.mtp.*` directly from a loaded [`crate::qwen38_gpu::Qwen38GpuEngine`].
    pub fn load_for_engine(eng: &crate::qwen38_gpu::Qwen38GpuEngine) -> Result<Self, String> {
        let mtp = Self::load(
            eng.cuda_ctx(),
            eng.sharded_safetensors(),
            eng.max_ctx,
            eng.zero_centered_norms(),
            128 << 20,
        )?;
        eprintln!(
            "[Qwen38MtpDrafter] Loaded 1-layer QSA+MoE MTP drafter (z24={}, moe_in_vram={})",
            mtp.z24_bases.is_some(),
            mtp.moe_in_vram
        );
        Ok(mtp)
    }

    /// Loads `language_model.mtp.*` from the target's shards into `ctx` (the target engine's
    /// context). `zero_centered` must match the target (`1 + w` RMSNorm weights). The MoE slab
    /// goes to VRAM when `vram_reserve` bytes stay free after it, else to pinned host memory.
    pub fn load(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        max_ctx: usize,
        zero_centered: bool,
        vram_reserve: usize,
    ) -> Result<Self, String> {
        ctx.bind_current()?;
        let q38 = load_module(
            ctx,
            "LEANSONIC_QWEN38_CUBIN_PATH",
            "qwen38_sm120a.cubin",
            include_str!("../../../kernels/qwen38_sm120.cu"),
        )?;
        let mtp = load_module(
            ctx,
            "LEANSONIC_QWEN38_MTP_CUBIN_PATH",
            "qwen38_mtp_sm120a.cubin",
            include_str!("../../../kernels/qwen38_mtp_sm120.cu"),
        )?;
        let fns = Fns {
            embed: get(ctx, q38, "q38_embed_init_hc4")?,
            embed_q8: get(ctx, q38, "q38_embed_q8_hc4").ok(),
            head_q8: get(ctx, q38, "q38_dense_q8_gemv").ok(),
            q4: get(ctx, q38, "q38_q4_gemv")?,
            q4_2560: get(ctx, q38, "q38_q4_gemv_2560")?,
            q4_10k: get(ctx, q38, "q38_q4_gemv_10k")?,
            hc_norm4: get(ctx, q38, "q38_hc_norm4")?,
            hc_down_inj_10k: get(ctx, q38, "q38_hc_down_inj_10k")?,
            hc_up_mix4: get(ctx, q38, "q38_hc_up_mix4")?,
            hc_inject4_vec: get(ctx, q38, "q38_hc_inject4_vec")?,
            qsa_prep: get(ctx, q38, "q38_qsa_prep_and_cache")?,
            qsa_score: get(ctx, q38, "q38_qsa_score_blocks")?,
            qsa_select: get(ctx, q38, "q38_qsa_select_top512")?,
            qsa_attn: get(ctx, q38, "q38_qsa_attn")?,
            router: get(ctx, q38, "q38_bf16_router_512")?,
            topk: get(ctx, q38, "q38_softmax_topk10")?,
            moe_up: get(ctx, q38, "q38_moe_up_swiglu11")?,
            moe_up_z24: get(ctx, q38, "q38_moe_up_swiglu11_z24")?,
            moe_down: get(ctx, q38, "q38_moe_down_combine11")?,
            moe_down_z24: get(ctx, q38, "q38_moe_down_combine11_z24")?,
            argmax: get(ctx, q38, "q38_argmax_fast")?,
            rmsnorm: get(ctx, mtp, "q38_mtp_rmsnorm")?,
            add_bcast4: get(ctx, mtp, "q38_mtp_add_bcast4")?,
            _q38: q38,
            _mtp: mtp,
        };
        let z = zero_centered;
        let lp = format!("{MTP}.layers.0");
        let sp = format!("{lp}.self_attn");
        let max_blocks = max_ctx / 4 + 16;
        let zeros = |n: usize| DeviceBuf::alloc_zeroed(ctx, n);

        // `switch_mlp`: attempt `0-ULP` lossless Z24 (`1,425 MiB`) first, falling back to BF16 (`1,500 MiB`).
        let swp = format!("{lp}.mlp.switch_mlp");
        let gw = st
            .require(&format!("{swp}.gate_proj.weight"), "U32", &[512, 640, 320])
            .data;
        let gsc = st
            .require(&format!("{swp}.gate_proj.scales"), "BF16", &[512, 640, 80])
            .data;
        let gbi = st
            .require(&format!("{swp}.gate_proj.biases"), "BF16", &[512, 640, 80])
            .data;
        let uw = st
            .require(&format!("{swp}.up_proj.weight"), "U32", &[512, 640, 320])
            .data;
        let usc = st
            .require(&format!("{swp}.up_proj.scales"), "BF16", &[512, 640, 80])
            .data;
        let ubi = st
            .require(&format!("{swp}.up_proj.biases"), "BF16", &[512, 640, 80])
            .data;
        let dw = st
            .require(&format!("{swp}.down_proj.weight"), "U32", &[512, 2560, 80])
            .data;
        let dsc = st
            .require(&format!("{swp}.down_proj.scales"), "BF16", &[512, 2560, 20])
            .data;
        let dbi = st
            .require(&format!("{swp}.down_proj.biases"), "BF16", &[512, 2560, 20])
            .data;

        let mut lo_g = vec![0u32; SW_GROUPS / 2];
        let mut hi_g = vec![0u32; SW_GROUPS / 4];
        let mut lo_u = vec![0u32; SW_GROUPS / 2];
        let mut hi_u = vec![0u32; SW_GROUPS / 4];
        let mut lo_d = vec![0u32; SW_GROUPS / 2];
        let mut hi_d = vec![0u32; SW_GROUPS / 4];

        let z24_fit = crate::qwen38_gpu::pack_z24_sb_slice(gsc, gbi, &mut lo_g, &mut hi_g)
            .zip(crate::qwen38_gpu::pack_z24_sb_slice(
                usc, ubi, &mut lo_u, &mut hi_u,
            ))
            .zip(crate::qwen38_gpu::pack_z24_sb_slice(
                dsc, dbi, &mut lo_d, &mut hi_d,
            ));

        let (free, _) = ctx.mem_info()?;
        let (switch, z24_bases, moe_in_vram) =
            if let Some((((g_sc, g_bi), (u_sc, u_bi)), (d_sc, d_bi))) = z24_fit {
                let in_vram = free > SW_Z24_LAYER + vram_reserve;
                let slab = if in_vram {
                    Slab::Vram(DeviceBuf::alloc_uninit(ctx, SW_Z24_LAYER)?)
                } else {
                    Slab::Pinned(PinnedHostBuf::alloc_uninit(ctx, SW_Z24_LAYER)?)
                };
                let u32_bytes = |s: &[u32]| unsafe {
                    core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len() * 4)
                };
                for (proj_i, (w, lo, hi)) in [
                    (gw, u32_bytes(&lo_g), u32_bytes(&hi_g)),
                    (uw, u32_bytes(&lo_u), u32_bytes(&hi_u)),
                    (dw, u32_bytes(&lo_d), u32_bytes(&hi_d)),
                ]
                .into_iter()
                .enumerate()
                {
                    let base = proj_i * SW_Z24_PROJ;
                    for (off, bytes) in
                        [(base, w), (base + SW_W, lo), (base + SW_W + SW_Z24_LO, hi)]
                    {
                        match &slab {
                            Slab::Vram(b) => b.copy_from_host_at(off, bytes)?,
                            Slab::Pinned(b) => unsafe {
                                core::ptr::copy_nonoverlapping(
                                    bytes.as_ptr(),
                                    b.host_ptr.add(off),
                                    bytes.len(),
                                )
                            },
                        }
                    }
                }
                let up_m1 = (g_sc as u32)
                    | ((g_bi as u32) << 8)
                    | ((u_sc as u32) << 16)
                    | ((u_bi as u32) << 24);
                let dn_m1 = (d_sc as u32) | ((d_bi as u32) << 8);
                (slab, Some((up_m1, dn_m1)), in_vram)
            } else {
                let in_vram = free > SW_LAYER + vram_reserve;
                let slab = if in_vram {
                    Slab::Vram(zeros(SW_LAYER)?)
                } else {
                    Slab::Pinned(PinnedHostBuf::alloc_uninit(ctx, SW_LAYER)?)
                };
                for (i, (w, sc, bi)) in [(gw, gsc, gbi), (uw, usc, ubi), (dw, dsc, dbi)]
                    .into_iter()
                    .enumerate()
                {
                    let base = i * SW_PROJ;
                    for (off, bytes) in [(base, w), (base + SW_W, sc), (base + SW_W + SW_SB, bi)] {
                        match &slab {
                            Slab::Vram(b) => b.copy_from_host_at(off, bytes)?,
                            Slab::Pinned(b) => unsafe {
                                core::ptr::copy_nonoverlapping(
                                    bytes.as_ptr(),
                                    b.host_ptr.add(off),
                                    bytes.len(),
                                )
                            },
                        }
                    }
                }
                (slab, None, in_vram)
            };

        let inv_f: Vec<u8> = (0..32)
            .flat_map(|i| (10_000_000.0_f64.powf(-(2.0 * (i as f64)) / 64.0) as f32).to_le_bytes())
            .collect();
        Ok(Self {
            norm_emb: f32_norm(
                ctx,
                st,
                &format!("{MTP}.pre_fc_norm_embedding.weight"),
                Q38_D,
                z,
            )?,
            norm_hid: f32_norm(
                ctx,
                st,
                &format!("{MTP}.pre_fc_norm_hidden.weight"),
                Q38_HC_D,
                z,
            )?,
            fc_emb: Q4::load(ctx, st, &[(&format!("{MTP}.fc_embedding"), Q38_D)], Q38_D)?,
            fc_hid: Q4::load(ctx, st, &[(&format!("{MTP}.fc_hidden"), Q38_D)], Q38_D)?,
            attn_hc: load_hc(ctx, st, &format!("{lp}.attn_hyper_connection"), z, true)?,
            mlp_hc: load_hc(ctx, st, &format!("{lp}.mlp_hyper_connection"), z, true)?,
            qkv_idx: Q4::load(
                ctx,
                st,
                &[
                    (&format!("{sp}.q_proj"), 12_288),
                    (&format!("{sp}.k_proj"), 512),
                    (&format!("{sp}.v_proj"), 512),
                    (&format!("{sp}.indexer.index_qk_proj"), 640),
                ],
                Q38_D,
            )?,
            o_proj: Q4::load(ctx, st, &[(&format!("{sp}.o_proj"), Q38_D)], 6_144)?,
            q_norm: f32_norm(ctx, st, &format!("{sp}.q_norm.weight"), 256, z)?,
            k_norm: f32_norm(ctx, st, &format!("{sp}.k_norm.weight"), 256, z)?,
            iq_norm: f32_norm(ctx, st, &format!("{sp}.indexer.q_layernorm.weight"), 128, z)?,
            ik_norm: f32_norm(ctx, st, &format!("{sp}.indexer.k_layernorm.weight"), 128, z)?,
            k_cache: zeros(max_ctx * 512 * 2)?,
            v_cache: zeros(max_ctx * 512 * 2)?,
            idx_raw_k: zeros(max_ctx * 128 * 4)?,
            idx_block_k: zeros(max_blocks * 128 * 4)?,
            router: DeviceBuf::from_host_bytes(
                ctx,
                st.require(&format!("{lp}.mlp.gate.weight"), "BF16", &[Q38_EXP, Q38_D])
                    .data,
            )?,
            sh_gu: Q4::load(
                ctx,
                st,
                &[
                    (&format!("{lp}.mlp.shared_expert.gate_proj"), Q38_MOE_FF),
                    (&format!("{lp}.mlp.shared_expert.up_proj"), Q38_MOE_FF),
                    (&format!("{lp}.mlp.shared_expert_gate"), 1),
                ],
                Q38_D,
            )?,
            sh_down: Q4::load(
                ctx,
                st,
                &[(&format!("{lp}.mlp.shared_expert.down_proj"), Q38_D)],
                Q38_MOE_FF,
            )?,
            switch,
            z24_bases,
            mixer: load_hc(ctx, st, &format!("{MTP}.hyper_connection_mixer"), z, false)?,
            inv_freq32: DeviceBuf::from_host_bytes(ctx, &inv_f)?,
            d_tok: zeros(16)?,
            d_pos: zeros(16)?,
            d_out_tok: zeros(16)?,
            d_embed_hc: zeros(Q38_HC_D * 4)?,
            d_e: zeros(Q38_D * 4)?,
            d_e_proj: zeros(Q38_D * 4)?,
            d_h: zeros(Q38_HC_D * 4)?,
            d_hc: zeros(Q38_HC_D * 4)?,
            d_hc_normed: zeros(Q38_HC_D * 4)?,
            d_hc_low: zeros(Q38_HC_LOW * 4)?,
            d_hc_inj4: zeros(16)?,
            d_mixed: zeros(Q38_D * 4)?,
            d_branch: zeros(Q38_D * 4)?,
            d_qsa_proj: zeros(13_952 * 4)?,
            d_q_rot: zeros(6_144 * 4)?,
            d_q_gate: zeros(6_144 * 4)?,
            d_idx_q: zeros(512 * 4)?,
            d_scores: zeros(max_blocks * 4)?,
            d_mask: zeros(max_blocks * 4)?,
            d_attn_out: zeros(6_144 * 4)?,
            d_router_logits: zeros(Q38_EXP * 4)?,
            d_sel_ids: zeros(Q38_TOP_K * 4)?,
            d_sel_wts: zeros((Q38_TOP_K + 1) * 4)?,
            d_act11: zeros((Q38_TOP_K + 1) * Q38_MOE_FF * 4)?,
            d_logits: zeros(Q38_VOCAB * 4)?,
            moe_in_vram,
            ctx: Arc::clone(ctx),
            fns,
            max_ctx,
            pos: 0,
        })
    }

    /// The drafter's own `[4, 2560]` HC output of the last `step` (before its mixer). Passing it
    /// back as `hc_hidden` chains the drafter for `K > 1`.
    pub fn hc_out(&self) -> CUdeviceptr {
        self.d_hc.ptr
    }

    /// MTP positions consumed so far (one per `step`).
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Restarts the drafter's own context (KV cache contents are overwritten as positions
    /// are re-fed).
    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Rewinds to `pos` (`<= position()`): later KV rows are simply rewritten.
    pub fn rewind(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }

    fn launch(
        &self,
        stream: CUstream,
        f: CUfunction,
        grid: (u32, u32),
        block: u32,
        args: &mut [*mut c_void],
        name: &str,
    ) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    f,
                    grid.0,
                    grid.1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                name,
            )
        }
    }

    fn q4(
        &self,
        s: CUstream,
        m: Q4Ref,
        x: CUdeviceptr,
        y: CUdeviceptr,
        mode: i32,
    ) -> Result<(), String> {
        let (mut w, mut sc, mut bi, mut px, mut py) = (m.w, m.sc, m.bi, x, y);
        let (mut rows, mut cols, mut md) = (m.rows, m.cols, mode);
        let grid = ((m.rows as u32).div_ceil(8), 1);
        if m.cols == Q38_D as i32 {
            self.launch(
                s,
                self.fns.q4_2560,
                grid,
                256,
                &mut kargs![w, sc, bi, px, py, rows, md],
                "q38_q4_gemv_2560",
            )
        } else if m.cols == Q38_HC_D as i32 {
            self.launch(
                s,
                self.fns.q4_10k,
                grid,
                256,
                &mut kargs![w, sc, bi, px, py, rows, md],
                "q38_q4_gemv_10k",
            )
        } else {
            self.launch(
                s,
                self.fns.q4,
                grid,
                256,
                &mut kargs![w, sc, bi, px, py, rows, cols, md],
                "q38_q4_gemv",
            )
        }
    }

    fn hc_pre(&self, s: CUstream, hc: &Hc) -> Result<(), String> {
        let (mut hin, mut gam, mut nrm) = (self.d_hc.ptr, hc.norm.ptr, self.d_hc_normed.ptr);
        self.launch(
            s,
            self.fns.hc_norm4,
            (4, 1),
            256,
            &mut kargs![hin, gam, nrm],
            "q38_hc_norm4",
        )?;
        let (mut dw, mut dsc, mut dbi) = (hc.down.w.ptr, hc.down.sc.ptr, hc.down.bi.ptr);
        let (mut iw, mut isc, mut ibi, mut has_inj) = if let Some(inj) = &hc.inject {
            (inj.w.ptr, inj.sc.ptr, inj.bi.ptr, 1i32)
        } else {
            (0u64, 0u64, 0u64, 0i32)
        };
        let (mut low, mut inj4) = (self.d_hc_low.ptr, self.d_hc_inj4.ptr);
        let grid_di = if has_inj == 1 { 81u32 } else { 80u32 };
        self.launch(
            s,
            self.fns.hc_down_inj_10k,
            (grid_di, 1),
            256,
            &mut kargs![dw, dsc, dbi, iw, isc, ibi, nrm, low, inj4, has_inj],
            "q38_hc_down_inj_10k",
        )?;
        let (mut uw, mut usc, mut ubi, mut mixed) =
            (hc.up.w.ptr, hc.up.sc.ptr, hc.up.bi.ptr, self.d_mixed.ptr);
        self.launch(
            s,
            self.fns.hc_up_mix4,
            (320, 1),
            256,
            &mut kargs![uw, usc, ubi, low, nrm, mixed],
            "q38_hc_up_mix4",
        )
    }

    fn hc_post(&self, s: CUstream) -> Result<(), String> {
        let (mut hc, mut br, mut inj) = (self.d_hc.ptr, self.d_branch.ptr, self.d_hc_inj4.ptr);
        self.launch(
            s,
            self.fns.hc_inject4_vec,
            (3, 1),
            256,
            &mut kargs![hc, br, inj],
            "q38_hc_inject4_vec",
        )
    }

    /// One MTP step at the drafter's next position: fuses `hc_hidden` (the target's `[4, 2560]`
    /// state after its last layer for position `t`) with `next_tok` (`tok_{t+1}`), runs the layer
    /// and the output head, and returns the greedy draft for `tok_{t+2}`.
    pub fn step(
        &mut self,
        hc_hidden: CUdeviceptr,
        next_tok: u32,
        embed: Q4Ref,
        lm_head: Q4Ref,
    ) -> Result<u32, String> {
        self.step_impl(hc_hidden, next_tok, embed, lm_head, false)
    }

    /// Like [`Self::step`], but only writes this position's KV / indexer rows and returns no
    /// draft. Draft extend uses it for accepted positions whose draft is already known.
    pub fn step_kv_only(
        &mut self,
        hc_hidden: CUdeviceptr,
        next_tok: u32,
        embed: Q4Ref,
        lm_head: Q4Ref,
    ) -> Result<(), String> {
        self.step_impl(hc_hidden, next_tok, embed, lm_head, true)
            .map(|_| ())
    }

    fn step_impl(
        &mut self,
        hc_hidden: CUdeviceptr,
        next_tok: u32,
        embed: Q4Ref,
        lm_head: Q4Ref,
        kv_only: bool,
    ) -> Result<u32, String> {
        if self.pos >= self.max_ctx {
            return Err(format!("MTP drafter reached max_ctx {}", self.max_ctx));
        }
        self.ctx.bind_current()?;
        let s = self.ctx.compute_stream;
        let tok = next_tok as i32;
        let pos = self.pos as i32;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_tok.ptr,
                    (&tok as *const i32).cast(),
                    4,
                    s,
                ),
                "HtoD(mtp tok)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_pos.ptr,
                    (&pos as *const i32).cast(),
                    4,
                    s,
                ),
                "HtoD(mtp pos)",
            )?;
        }
        // Input fusion. `q38_embed_init_hc4` tiles the embedding into four streams; stream 0 is
        // `embed(tok)`.
        let (mut ew, mut esc, mut ebi, mut ptok, mut pehc) = (
            embed.w,
            embed.sc,
            embed.bi,
            self.d_tok.ptr,
            self.d_embed_hc.ptr,
        );
        self.launch(
            s,
            if embed.bi == 0 {
                self.fns
                    .embed_q8
                    .ok_or("Q8 embedding missing from target cubin")?
            } else {
                self.fns.embed
            },
            (10, 1),
            256,
            &mut kargs![ew, esc, ebi, ptok, pehc],
            "q38_embed_init_hc4",
        )?;
        let (mut x, mut w, mut n, mut out) = (
            self.d_embed_hc.ptr,
            self.norm_emb.ptr,
            Q38_D as i32,
            self.d_e.ptr,
        );
        self.launch(
            s,
            self.fns.rmsnorm,
            (1, 1),
            256,
            &mut kargs![x, w, n, out],
            "q38_mtp_rmsnorm(emb)",
        )?;
        self.q4(s, self.fc_emb.r(), self.d_e.ptr, self.d_e_proj.ptr, 0)?;
        let (mut x, mut w, mut n, mut out) =
            (hc_hidden, self.norm_hid.ptr, Q38_HC_D as i32, self.d_h.ptr);
        self.launch(
            s,
            self.fns.rmsnorm,
            (1, 1),
            256,
            &mut kargs![x, w, n, out],
            "q38_mtp_rmsnorm(hid)",
        )?;
        for st in 0..Q38_HC {
            let off = (st * Q38_D * 4) as u64;
            self.q4(
                s,
                self.fc_hid.r(),
                self.d_h.ptr + off,
                self.d_hc.ptr + off,
                0,
            )?;
        }
        let (mut hc, mut e) = (self.d_hc.ptr, self.d_e_proj.ptr);
        self.launch(
            s,
            self.fns.add_bcast4,
            (40, 1),
            256,
            &mut kargs![hc, e],
            "q38_mtp_add_bcast4",
        )?;

        // Attention branch (full attention with the QSA indexer), as a target QSA layer.
        self.hc_pre(s, &self.attn_hc)?;
        self.q4(
            s,
            self.qkv_idx.r(),
            self.d_mixed.ptr,
            self.d_qsa_proj.ptr,
            0,
        )?;
        let (mut qp, mut qn, mut kn, mut iqn, mut ikn, mut invf, mut pp) = (
            self.d_qsa_proj.ptr,
            self.q_norm.ptr,
            self.k_norm.ptr,
            self.iq_norm.ptr,
            self.ik_norm.ptr,
            self.inv_freq32.ptr,
            self.d_pos.ptr,
        );
        let (mut qr, mut qg, mut kc, mut vc, mut iq, mut irk, mut ibk) = (
            self.d_q_rot.ptr,
            self.d_q_gate.ptr,
            self.k_cache.ptr,
            self.v_cache.ptr,
            self.d_idx_q.ptr,
            self.idx_raw_k.ptr,
            self.idx_block_k.ptr,
        );
        self.launch(
            s,
            self.fns.qsa_prep,
            (31, 1),
            256,
            &mut kargs![qp, qn, kn, iqn, ikn, invf, pp, qr, qg, kc, vc, iq, irk, ibk],
            "q38_qsa_prep_and_cache",
        )?;
        if kv_only {
            self.pos += 1;
            return Ok(u32::MAX);
        }
        let n_blocks = ((self.pos + 1) / 4) as i32;
        let mut use_mask: i32 = i32::from(n_blocks > 512);
        if use_mask == 1 {
            let (mut nb, mut sc, mut mk) = (n_blocks, self.d_scores.ptr, self.d_mask.ptr);
            self.launch(
                s,
                self.fns.qsa_score,
                ((n_blocks as u32).div_ceil(8), 1),
                256,
                &mut kargs![iq, ibk, nb, sc],
                "q38_qsa_score_blocks",
            )?;
            self.launch(
                s,
                self.fns.qsa_select,
                (1, 1),
                256,
                &mut kargs![sc, nb, mk],
                "q38_qsa_select_top512",
            )?;
        }
        let (mut mk, mut ao) = (self.d_mask.ptr, self.d_attn_out.ptr);
        self.launch(
            s,
            self.fns.qsa_attn,
            (24, 1),
            256,
            &mut kargs![qr, qg, kc, vc, mk, pp, use_mask, ao],
            "q38_qsa_attn",
        )?;
        self.q4(
            s,
            self.o_proj.r(),
            self.d_attn_out.ptr,
            self.d_branch.ptr,
            0,
        )?;
        self.hc_post(s)?;

        // MoE branch.
        self.hc_pre(s, &self.mlp_hc)?;
        let (mut rw, mut mx, mut rl, mut ids, mut wts) = (
            self.router.ptr,
            self.d_mixed.ptr,
            self.d_router_logits.ptr,
            self.d_sel_ids.ptr,
            self.d_sel_wts.ptr,
        );
        self.launch(
            s,
            self.fns.router,
            (64, 1),
            256,
            &mut kargs![rw, mx, rl],
            "q38_bf16_router_512",
        )?;
        self.launch(
            s,
            self.fns.topk,
            (1, 1),
            256,
            &mut kargs![rl, ids, wts],
            "q38_softmax_topk10",
        )?;
        let b = self.switch.ptr();
        let (mut shw, mut shs, mut shb) = (self.sh_gu.w.ptr, self.sh_gu.sc.ptr, self.sh_gu.bi.ptr);
        let (mut sdw, mut sds, mut sdb) =
            (self.sh_down.w.ptr, self.sh_down.sc.ptr, self.sh_down.bi.ptr);
        let (mut act, mut out) = (self.d_act11.ptr, self.d_branch.ptr);
        if let Some((mut up_m1, mut dn_m1)) = self.z24_bases {
            let (mut gw, mut glo, mut ghi) = (b, b + SW_W as u64, b + (SW_W + SW_Z24_LO) as u64);
            let u = b + SW_Z24_PROJ as u64;
            let (mut uw, mut ulo, mut uhi) = (u, u + SW_W as u64, u + (SW_W + SW_Z24_LO) as u64);
            let d = b + 2 * SW_Z24_PROJ as u64;
            let (mut dw, mut dlo, mut dhi) = (d, d + SW_W as u64, d + (SW_W + SW_Z24_LO) as u64);
            self.launch(
                s,
                self.fns.moe_up_z24,
                (160, 11),
                256,
                &mut kargs![gw, glo, ghi, uw, ulo, uhi, up_m1, shw, shs, shb, mx, ids, wts, act],
                "q38_moe_up_swiglu11_z24",
            )?;
            self.launch(
                s,
                self.fns.moe_down_z24,
                (80, 1),
                256,
                &mut kargs![dw, dlo, dhi, dn_m1, sdw, sds, sdb, act, ids, wts, out],
                "q38_moe_down_combine11_z24",
            )?;
        } else {
            let mut cmp = 0i32;
            let (mut gw, mut gsc, mut gbi) = (b, b + SW_W as u64, b + (SW_W + SW_SB) as u64);
            let u = b + SW_PROJ as u64;
            let (mut uw, mut usc, mut ubi) = (u, u + SW_W as u64, u + (SW_W + SW_SB) as u64);
            let d = b + 2 * SW_PROJ as u64;
            let (mut dw, mut dsc, mut dbi) = (d, d + SW_W as u64, d + (SW_W + SW_SB) as u64);
            self.launch(
                s,
                self.fns.moe_up,
                (160, 11),
                256,
                &mut kargs![gw, gsc, gbi, uw, usc, ubi, shw, shs, shb, mx, ids, cmp, wts, act],
                "q38_moe_up_swiglu11",
            )?;
            self.launch(
                s,
                self.fns.moe_down,
                (320, 1),
                256,
                &mut kargs![dw, dsc, dbi, sdw, sds, sdb, act, ids, cmp, wts, out],
                "q38_moe_down_combine11",
            )?;
        }
        self.hc_post(s)?;

        // Output: own mixer, shared LM head, greedy.
        self.hc_pre(s, &self.mixer)?;
        if lm_head.bi == 0 {
            let (mut w, mut sc, mut rows, mut cols) =
                (lm_head.w, lm_head.sc, lm_head.rows, lm_head.cols);
            let (mut x, mut y) = (self.d_mixed.ptr, self.d_logits.ptr);
            self.launch(
                s,
                self.fns
                    .head_q8
                    .ok_or("Q8 head missing from target cubin")?,
                ((rows as u32).div_ceil(8), 1),
                256,
                &mut kargs![w, sc, x, y, rows, cols],
                "q38_dense_q8_gemv",
            )?;
        } else {
            self.q4(s, lm_head, self.d_mixed.ptr, self.d_logits.ptr, 0)?;
        }
        let (mut lg, mut ot, mut pp2) = (self.d_logits.ptr, self.d_out_tok.ptr, self.d_pos.ptr);
        self.launch(
            s,
            self.fns.argmax,
            (1, 1),
            1024,
            &mut kargs![lg, ot, pp2],
            "q38_argmax_fast",
        )?;
        self.ctx.sync_compute()?;
        let mut draft = 0i32;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    (&mut draft as *mut i32).cast(),
                    self.d_out_tok.ptr,
                    4,
                ),
                "DtoH(mtp draft)",
            )?;
        }
        self.pos += 1;
        Ok(draft as u32)
    }

    /// The drafter's last logits (`[vocab]`), for checks against a reference.
    pub fn read_logits(&self) -> Result<Vec<f32>, String> {
        self.ctx.sync_compute()?;
        let mut v = vec![0.0f32; Q38_VOCAB];
        self.d_logits.copy_to_host_f32(&mut v)?;
        Ok(v)
    }
}

/// Counters from [`spec_generate`].
#[derive(Debug, Default, Clone)]
pub struct SpecStats {
    pub cycles: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub rollbacks: usize,
    /// `accept_hist[a]`: cycles that accepted exactly `a` drafts.
    pub accept_hist: Vec<usize>,
    /// Wall time of the prompt phase (s).
    pub prompt_s: f64,
    /// `--spec auto`: cycles that verified a suffix draft instead of MTP drafts.
    pub suffix_cycles: usize,
    /// `--spec auto`: suffix drafts proposed / accepted.
    pub suffix_drafted: usize,
    pub suffix_accepted: usize,
}

/// Greedy speculative decode with the built-in MTP drafter: `k` (`1..=7`) chained drafts per
/// cycle, one `forward_verify_tokens(&[cur, d1..dk])`, then the drafter re-runs the accepted
/// positions with the target's own HC rows (draft extend). The emitted ids equal plain greedy
/// decode because the verify path is batch-invariant (`0-ULP`, #256).
///
/// The target must hold `48/48` Z24 layers (the batched verify path). A partial accept rolls the
/// target back to the accepted row with `commit_or_rollback_verify_row` (per-row checkpoints, #264).
pub fn spec_generate(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    refs: (Q4Ref, Q4Ref),
    prompt: &[u32],
    n: usize,
    k: usize,
    stats: &mut SpecStats,
) -> Result<Vec<u32>, String> {
    spec_generate_streaming(eng, mtp, refs, prompt, n, k, &[], stats, |_| {})
}

/// Runs `B = 64` batched prompt chunks + MTP KV warm-up, returning `(first_tok, first_draft, prefill_ms)`.
/// Also populates `eng.read_last_logits()` from the final prompt token.
pub fn spec_prefill_prompt(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    (embed, lm_head): (Q4Ref, Q4Ref),
    prompt: &[u32],
    need_initial_draft: bool,
) -> Result<(u32, u32, f64), String> {
    use crate::qwen38_gpu::Q38_MAX_BATCH;
    if prompt.is_empty() {
        return Err("spec_prefill_prompt requires at least 1 token".into());
    }
    if !eng.supports_batched_verify() {
        return Err("speculative decode requires Z24 batched verify engine".into());
    }
    let row = |eng: &crate::qwen38_gpu::Qwen38GpuEngine, r: usize| {
        eng.hc_batch_row_ptr(r)
            .ok_or_else(|| "speculative decode needs the batched verify path (Z24)".to_string())
    };
    let t0 = std::time::Instant::now();
    let num_chunks = prompt.len().div_ceil(Q38_MAX_BATCH);
    let mut cur = 0u32;
    let mut draft = 0u32;
    for (c, chunk) in prompt.chunks(Q38_MAX_BATCH).enumerate() {
        let is_last = c + 1 == num_chunks;
        let last_out = eng.prefill_chunk_for_mtp(chunk, is_last)?;
        for r in 0..chunk.len() {
            let i = c * Q38_MAX_BATCH + r;
            match prompt.get(i + 1) {
                Some(&next) => mtp.step_kv_only(row(eng, r)?, next, embed, lm_head)?,
                None => {
                    cur = last_out.expect("last chunk returns first greedy token");
                    if need_initial_draft {
                        draft = mtp.step(row(eng, r)?, cur, embed, lm_head)?;
                    }
                }
            }
        }
    }
    Ok((cur, draft, t0.elapsed().as_secs_f64() * 1000.0))
}

/// Streaming greedy speculative decode loop starting from `(first_tok, first_draft)` returned by [`spec_prefill_prompt`].
#[allow(clippy::too_many_arguments)]
pub fn spec_decode_tokens(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    (embed, lm_head): (Q4Ref, Q4Ref),
    first_tok: u32,
    first_draft: u32,
    max_new_tokens: usize,
    k: usize,
    stop_tokens: &[u32],
    stats: &mut SpecStats,
    mut on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    use crate::qwen38_gpu::Q38_MAX_VERIFY_BATCH;
    if !(1..Q38_MAX_VERIFY_BATCH).contains(&k) {
        return Err(format!("spec k must be 1..={}", Q38_MAX_VERIFY_BATCH - 1));
    }
    if !eng.supports_batched_verify() {
        return Err("speculative decode requires Z24 batched verify engine".into());
    }
    if max_new_tokens == 0 || stop_tokens.contains(&first_tok) {
        return Ok(Vec::new());
    }
    let row = |eng: &crate::qwen38_gpu::Qwen38GpuEngine, r: usize| {
        eng.hc_batch_row_ptr(r)
            .ok_or_else(|| "speculative decode needs the batched verify path (Z24)".to_string())
    };

    let mut cur = first_tok;
    let mut draft = first_draft;
    let mut out = Vec::with_capacity(max_new_tokens + k + 1);
    let mut seq = Vec::with_capacity(k + 1);
    let push_emit = |out: &mut Vec<u32>, tok: u32, on_token: &mut dyn FnMut(u32)| -> bool {
        if out.len() >= max_new_tokens || stop_tokens.contains(&tok) {
            return true;
        }
        out.push(tok);
        on_token(tok);
        out.len() >= max_new_tokens
    };

    while out.len() < max_new_tokens {
        if stop_tokens.contains(&cur) {
            break;
        }
        if out.len() + 1 == max_new_tokens {
            let _ = push_emit(&mut out, cur, &mut on_token);
            break;
        }
        stats.cycles += 1;
        let q0 = mtp.position();
        seq.clear();
        seq.push(cur);
        seq.push(draft);
        let kk = k.min(max_new_tokens - out.len() - 1).max(1);
        for _ in 1..kk {
            let d = mtp.step(mtp.hc_out(), *seq.last().unwrap(), embed, lm_head)?;
            seq.push(d);
        }
        stats.drafted += seq.len() - 1;
        let ver = eng.forward_verify_tokens(&seq)?;
        let mut a = 0usize;
        while a + 1 < seq.len() && ver[a] == seq[a + 1] {
            a += 1;
        }
        stats.accepted += a;
        if stats.accept_hist.len() <= a {
            stats.accept_hist.resize(a + 1, 0);
        }
        stats.accept_hist[a] += 1;

        let mut stopped = false;
        for &tok in &seq[..=a] {
            if push_emit(&mut out, tok, &mut on_token) {
                stopped = true;
                break;
            }
        }
        let next = ver[a];
        if a + 1 < seq.len() {
            stats.rollbacks += 1;
        }
        eng.commit_or_rollback_verify_row(a)?;
        if stopped || stop_tokens.contains(&next) {
            break;
        }
        mtp.rewind(q0);
        for r in 0..a {
            mtp.step_kv_only(row(eng, r)?, seq[r + 1], embed, lm_head)?;
        }
        draft = mtp.step(row(eng, a)?, next, embed, lm_head)?;
        cur = next;
    }
    Ok(out)
}

/// `--spec auto`: like [`spec_decode_tokens`], but each cycle's drafts come from the
/// [`DraftPolicy`](crate::qwen38_suffix_drafter::DraftPolicy): a zero-weight suffix draft of up
/// to 7 tokens when the context recurs, else MTP at depth `1..=k_max`. `history` is the prompt;
/// the emitted tokens are appended as they are produced. The output equals plain greedy decode for
/// any choice, because the target's verify decides every token.
#[allow(clippy::too_many_arguments)]
pub fn spec_decode_tokens_auto(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    (embed, lm_head): (Q4Ref, Q4Ref),
    history: &[u32],
    first_tok: u32,
    first_draft: u32,
    max_new_tokens: usize,
    k_max: usize,
    stop_tokens: &[u32],
    stats: &mut SpecStats,
    mut on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    use crate::qwen38_gpu::Q38_MAX_VERIFY_BATCH;
    use crate::qwen38_suffix_drafter::{DraftPlan, DraftPolicy, SuffixDrafter};
    if !(1..Q38_MAX_VERIFY_BATCH).contains(&k_max) {
        return Err(format!("spec k must be 1..={}", Q38_MAX_VERIFY_BATCH - 1));
    }
    if !eng.supports_batched_verify() {
        return Err("speculative decode requires Z24 batched verify engine".into());
    }
    if max_new_tokens == 0 || stop_tokens.contains(&first_tok) {
        return Ok(Vec::new());
    }
    let row = |eng: &crate::qwen38_gpu::Qwen38GpuEngine, r: usize| {
        eng.hc_batch_row_ptr(r)
            .ok_or_else(|| "speculative decode needs the batched verify path (Z24)".to_string())
    };
    let mut suffix = SuffixDrafter::with_history(history);
    let mut policy = DraftPolicy::new(k_max.min(3));
    let mut cur = first_tok;
    let mut draft = first_draft;
    let mut out = Vec::with_capacity(max_new_tokens + Q38_MAX_VERIFY_BATCH);
    let mut seq = Vec::with_capacity(Q38_MAX_VERIFY_BATCH);
    let push_emit = |out: &mut Vec<u32>, tok: u32, on_token: &mut dyn FnMut(u32)| -> bool {
        if out.len() >= max_new_tokens || stop_tokens.contains(&tok) {
            return true;
        }
        out.push(tok);
        on_token(tok);
        out.len() >= max_new_tokens
    };
    // `cur` is known but not yet emitted; the suffix context includes it.
    suffix.push(cur);
    let mut plan = DraftPlan::Mtp(1);

    while out.len() < max_new_tokens {
        if stop_tokens.contains(&cur) {
            break;
        }
        if out.len() + 1 == max_new_tokens {
            let _ = push_emit(&mut out, cur, &mut on_token);
            break;
        }
        let t_cycle = std::time::Instant::now();
        stats.cycles += 1;
        let cap = (max_new_tokens - out.len() - 1).min(Q38_MAX_VERIFY_BATCH - 1);
        let q0 = mtp.position();
        seq.clear();
        seq.push(cur);
        match &mut plan {
            DraftPlan::Mtp(k) => {
                *k = (*k).min(cap).max(1);
                seq.push(draft);
                for _ in 1..*k {
                    let d = mtp.step(mtp.hc_out(), *seq.last().unwrap(), embed, lm_head)?;
                    seq.push(d);
                }
            }
            DraftPlan::Suffix { tokens, .. } => {
                tokens.truncate(cap.max(1));
                seq.extend_from_slice(tokens);
                stats.suffix_cycles += 1;
                stats.suffix_drafted += tokens.len();
            }
        }
        stats.drafted += seq.len() - 1;
        let ver = eng.forward_verify_tokens(&seq)?;
        let mut a = 0usize;
        while a + 1 < seq.len() && ver[a] == seq[a + 1] {
            a += 1;
        }
        stats.accepted += a;
        if matches!(plan, DraftPlan::Suffix { .. }) {
            stats.suffix_accepted += a;
        }
        if stats.accept_hist.len() <= a {
            stats.accept_hist.resize(a + 1, 0);
        }
        stats.accept_hist[a] += 1;

        let mut stopped = false;
        for &tok in &seq[..=a] {
            if push_emit(&mut out, tok, &mut on_token) {
                stopped = true;
                break;
            }
        }
        let next = ver[a];
        if a + 1 < seq.len() {
            stats.rollbacks += 1;
        }
        eng.commit_or_rollback_verify_row(a)?;
        if stopped || stop_tokens.contains(&next) {
            break;
        }
        // Context for the next cycle: accepted drafts, then `next`.
        suffix.extend(&seq[1..=a]);
        suffix.push(next);
        let remaining = max_new_tokens - out.len();
        let proposal = suffix.propose(remaining.saturating_sub(1).min(Q38_MAX_VERIFY_BATCH - 1));
        let next_plan = policy.choose(proposal.as_ref(), remaining.saturating_sub(1).max(1));
        // Draft extend: KV rows for the accepted positions; a full step at `a` only when the next
        // cycle drafts with MTP.
        if matches!(plan, DraftPlan::Mtp(_)) {
            mtp.rewind(q0);
        }
        for r in 0..a {
            mtp.step_kv_only(row(eng, r)?, seq[r + 1], embed, lm_head)?;
        }
        if matches!(next_plan, DraftPlan::Mtp(_)) {
            draft = mtp.step(row(eng, a)?, next, embed, lm_head)?;
        } else {
            mtp.step_kv_only(row(eng, a)?, next, embed, lm_head)?;
        }
        policy.observe(&plan, a, t_cycle.elapsed().as_secs_f64() * 1e3);
        plan = next_plan;
        cur = next;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn spec_generate_streaming(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    refs: (Q4Ref, Q4Ref),
    prompt: &[u32],
    max_new_tokens: usize,
    k: usize,
    stop_tokens: &[u32],
    stats: &mut SpecStats,
    on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    if prompt.is_empty() || max_new_tokens == 0 {
        return Ok(Vec::new());
    }
    let (cur, draft, prefill_ms) = spec_prefill_prompt(eng, mtp, refs, prompt, true)?;
    stats.prompt_s = prefill_ms / 1000.0;
    spec_decode_tokens(
        eng,
        mtp,
        refs,
        cur,
        draft,
        max_new_tokens,
        k,
        stop_tokens,
        stats,
        on_token,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen38_gpu::{Qwen38GpuEngine, Q38_MAX_VERIFY_BATCH};

    /// Exact-size memcheck for the two MTP fusion kernels (`--padding 65536`): inputs and outputs
    /// of exactly `n` floats; `short` drops the last input element (the planted fault).
    fn mtp_kernel_cases(short: usize) -> Result<(), String> {
        let ctx = CudaContextHandle::init(0)?;
        let m = load_module(
            &ctx,
            "LEANSONIC_QWEN38_MTP_CUBIN_PATH",
            "qwen38_mtp_sm120a.cubin",
            include_str!("../../../kernels/qwen38_mtp_sm120.cu"),
        )?;
        let fl = |n: usize| {
            DeviceBuf::from_host_bytes(
                &ctx,
                &(0..n)
                    .flat_map(|i| ((i % 97) as f32 * 0.01 - 0.4).to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
        };
        let only = std::env::var("LEANSONIC_EXACT_ONLY").ok();
        let run = |name: &str, grid: u32, args: &mut [*mut c_void]| -> Result<(), String> {
            if only.as_deref().is_some_and(|k| k != name) {
                return Ok(());
            }
            let f = get(&ctx, m, name)?;
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        f,
                        grid,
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
                    "launch",
                )?;
            }
            ctx.sync_compute()
        };
        for n in [Q38_D, Q38_HC_D] {
            let (x, w, out) = (
                fl(n - short)?,
                fl(n)?,
                DeviceBuf::alloc_zeroed(&ctx, n * 4)?,
            );
            let (mut px, mut pw, mut nn, mut po) = (x.ptr, w.ptr, n as i32, out.ptr);
            run("q38_mtp_rmsnorm", 1, &mut kargs![px, pw, nn, po])?;
        }
        let (hc, e) = (fl(Q38_HC_D - short)?, fl(Q38_D)?);
        let (mut ph, mut pe) = (hc.ptr, e.ptr);
        run("q38_mtp_add_bcast4", 40, &mut kargs![ph, pe])
    }

    #[test]
    #[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
    fn exact_size_mtp_kernels() -> Result<(), String> {
        mtp_kernel_cases(0)
    }

    #[test]
    #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds access"]
    fn exact_size_mtp_red_control() -> Result<(), String> {
        let _ = mtp_kernel_cases(1);
        Ok(())
    }

    /// Draft acceptance of the MTP head against the target's own greedy continuation
    /// (`LEANSONIC_Q38_MODEL=<dir>`, `LEANSONIC_Q38_MTP_TOKENS=<n>`): after the target emits
    /// `tok_{t+1}` from position `t`, the drafter sees `(hc_t, tok_{t+1})` and predicts `tok_{t+2}`;
    /// the target's next step decides. `LEANSONIC_Q38_MTP_POS=next` places the MTP row at `t + 1`
    /// instead of `t`.
    #[test]
    #[ignore = "requires the Qwen3.8-Flash-Next checkpoint and a CUDA device"]
    fn mtp_greedy_acceptance() -> Result<(), String> {
        let dir = std::env::var("LEANSONIC_Q38_MODEL").map_err(|_| "set LEANSONIC_Q38_MODEL")?;
        let n: usize = std::env::var("LEANSONIC_Q38_MTP_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let prompt: Vec<u32> = std::env::var("LEANSONIC_Q38_MTP_PROMPT")
            .ok()
            .map(|v| v.split(',').filter_map(|t| t.trim().parse().ok()).collect())
            .unwrap_or_else(|| (0..32).map(|i| ((i * 7 + 100) % 50_000) as u32).collect());
        let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, prompt.len() + n + 64, true)?;
        let (ctx, hc_ptr, embed, lm_head, st) = eng.mtp_view();
        let probe = st
            .require(
                "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight",
                "BF16",
                &[Q38_HC_D],
            )
            .to_u16_vec();
        let zero_centered = probe
            .iter()
            .map(|&u| f32::from_bits(u32::from(u) << 16))
            .sum::<f32>()
            / (Q38_HC_D as f32)
            < 0.5;
        let mut mtp =
            Qwen38MtpDrafter::load(&ctx, st, prompt.len() + n + 64, zero_centered, 512 << 20)?;
        eprintln!(
            "MTP MoE in VRAM: {}, zero_centered {zero_centered}, {:.2} GiB free after load",
            mtp.moe_in_vram,
            ctx.mem_info()?.0 as f64 / (1u64 << 30) as f64
        );
        let next_pos = std::env::var("LEANSONIC_Q38_MTP_POS").as_deref() == Ok("next");
        if next_pos {
            mtp.pos = 1;
        }
        // Feed the prompt one token at a time so `d_hc` is available at every position.
        let mut toks = prompt.clone();
        let mut cur = 0u32;
        let (mut hits, mut tries) = (0usize, 0usize);
        // `drafts[j]`: the MTP draft for the token at target position `j`.
        let total = prompt.len() + n;
        let mut drafts: Vec<Option<u32>> = vec![None; total + 2];
        let (mut target_s, mut mtp_s) = (0.0f64, 0.0f64);
        for i in 0..total {
            let tok = if i < prompt.len() { prompt[i] } else { cur };
            if i >= prompt.len() {
                toks.push(tok);
                if let Some(d) = drafts[i] {
                    tries += 1;
                    hits += usize::from(d == tok);
                }
            }
            let t0 = std::time::Instant::now();
            cur = eng.forward_greedy_token(tok)?;
            let t1 = std::time::Instant::now();
            target_s += (t1 - t0).as_secs_f64();
            // The token after position `i`: the prompt's own while inside it, else the target's.
            let next = if i + 1 < prompt.len() {
                prompt[i + 1]
            } else {
                cur
            };
            let draft = mtp.step(hc_ptr, next, embed, lm_head)?;
            mtp_s += t1.elapsed().as_secs_f64();
            drafts[i + 2] = Some(draft);
        }
        eprintln!(
            "MTP greedy acceptance: {hits}/{tries} = {:.1}% (next_pos={next_pos})",
            100.0 * hits as f64 / tries.max(1) as f64
        );
        eprintln!(
            "per position: target forward {:.2} ms, MTP step {:.2} ms",
            1e3 * target_s / total as f64,
            1e3 * mtp_s / total as f64
        );
        Ok(())
    }

    fn env_prompt() -> Vec<u32> {
        std::env::var("LEANSONIC_Q38_MTP_PROMPT")
            .ok()
            .map(|v| v.split(',').filter_map(|t| t.trim().parse().ok()).collect())
            .unwrap_or_else(|| (0..32).map(|i| ((i * 7 + 100) % 50_000) as u32).collect())
    }

    /// Times `forward_verify_tokens` for `B = 1..8` against `B` serial decode steps.
    #[test]
    #[ignore = "needs a Qwen3.8 model (LEANSONIC_Q38_MODEL) and an SM120 GPU"]
    fn verify_batch_cost() -> Result<(), String> {
        let dir = std::env::var("LEANSONIC_Q38_MODEL").map_err(|_| "set LEANSONIC_Q38_MODEL")?;
        let prompt = env_prompt();
        let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, 4096, true)?;
        let (mut cur, _) = eng.prefill_tokens(&prompt)?;
        for _ in 0..8 {
            cur = eng.forward_greedy_token(cur)?;
        }
        let mut snap = eng.alloc_recurrent_snapshot()?;
        let reps = 20;
        for b in 1..=Q38_MAX_VERIFY_BATCH {
            let toks: Vec<u32> = (0..b)
                .map(|i| cur.wrapping_add(i as u32 * 11) % 200_000)
                .collect();
            eng.snapshot_recurrent_state(&mut snap)?;
            let serial: Vec<u32> = toks
                .iter()
                .map(|&t| eng.forward_greedy_token(t))
                .collect::<Result<_, _>>()?;
            eng.restore_recurrent_state(&snap)?;
            let batched = eng.forward_verify_tokens(&toks)?;
            eng.restore_recurrent_state(&snap)?;
            let mut v_ms = 0.0;
            for _ in 0..reps {
                let t0 = std::time::Instant::now();
                eng.forward_verify_tokens(&toks)?;
                v_ms += t0.elapsed().as_secs_f64() * 1e3;
                eng.restore_recurrent_state(&snap)?;
            }
            let mut s_ms = 0.0;
            for _ in 0..reps {
                let t0 = std::time::Instant::now();
                for &t in &toks {
                    eng.forward_greedy_token(t)?;
                }
                s_ms += t0.elapsed().as_secs_f64() * 1e3;
                eng.restore_recurrent_state(&snap)?;
            }
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                eng.snapshot_recurrent_state(&mut snap)?;
                eng.restore_recurrent_state(&snap)?;
            }
            eng.cuda_ctx().sync_compute()?;
            let sr_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            eprintln!(
                "B={b}: verify {:.2} ms, serial {:.2} ms, snapshot+restore {:.3} ms, ids equal {}",
                v_ms / reps as f64,
                s_ms / reps as f64,
                sr_ms,
                serial == batched
            );
        }
        Ok(())
    }

    /// Greedy `--spec K` with the MTP drafter must emit exactly the greedy ids
    /// (`LEANSONIC_Q38_SPEC_K`, default `1,2,3`).
    #[test]
    #[ignore = "needs a Qwen3.8 model (LEANSONIC_Q38_MODEL) and an SM120 GPU"]
    fn mtp_spec_matches_greedy() -> Result<(), String> {
        let dir = std::env::var("LEANSONIC_Q38_MODEL").map_err(|_| "set LEANSONIC_Q38_MODEL")?;
        let n: usize = std::env::var("LEANSONIC_Q38_MTP_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let ks: Vec<usize> = std::env::var("LEANSONIC_Q38_SPEC_K")
            .unwrap_or_else(|_| "1,2,3".into())
            .split(',')
            .filter_map(|t| t.trim().parse().ok())
            .collect();
        let prompt = env_prompt();
        let max_ctx = std::env::var("LEANSONIC_Q38_MAX_CTX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(prompt.len() + n + 64);
        let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, max_ctx, true)?;

        let (first, _) = eng.prefill_tokens(&prompt)?;
        let t0 = std::time::Instant::now();
        let reference = eng.generate_greedy_tokens(first, n, &[], |_| {})?;
        let greedy_s = t0.elapsed().as_secs_f64();
        eprintln!("greedy: {:.2} tok/s", n as f64 / greedy_s);

        if std::env::var("LEANSONIC_Q38_DEMOTE").as_deref() == Ok("1") {
            let demoted = eng.demote_one_expert_layer_for_drafter()?;
            let t0 = std::time::Instant::now();
            eng.reset()?;
            let (first, _) = eng.prefill_tokens(&prompt)?;
            let again = eng.generate_greedy_tokens(first, n, &[], |_| {})?;
            eprintln!(
                "demoted one expert layer: {demoted}; greedy {:.2} tok/s, same ids {}",
                n as f64 / t0.elapsed().as_secs_f64(),
                again == reference
            );
        }
        let (ctx, _hc, embed, lm_head, st) = eng.mtp_view();
        let probe = st
            .require(
                "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight",
                "BF16",
                &[Q38_HC_D],
            )
            .to_u16_vec();
        let zero_centered = probe
            .iter()
            .map(|&u| f32::from_bits(u32::from(u) << 16))
            .sum::<f32>()
            / (Q38_HC_D as f32)
            < 0.5;
        let mut mtp = Qwen38MtpDrafter::load(&ctx, st, max_ctx, zero_centered, 512 << 20)?;
        eprintln!("MTP MoE in VRAM: {}", mtp.moe_in_vram);
        let mut ok = true;
        for &k in &ks {
            eng.reset()?;
            mtp.reset();
            let mut stats = SpecStats::default();
            let t0 = std::time::Instant::now();
            let got = spec_generate(
                &mut eng,
                &mut mtp,
                (embed, lm_head),
                &prompt,
                n,
                k,
                &mut stats,
            )?;
            let spec_s = t0.elapsed().as_secs_f64() - stats.prompt_s;
            let first_diff = got.iter().zip(&reference).position(|(a, b)| a != b);
            let same = got == reference;
            ok &= same;
            eprintln!(
                "spec {k}: equal {same} (first diff {first_diff:?}), {} cycles, accepted {}/{} drafts ({:.1}%), {:.2} tokens/cycle, rollbacks {}, accepted-count histogram {:?}, decode {:.2} tok/s (prompt {:.0} ms)",
                stats.cycles,
                stats.accepted,
                stats.drafted,
                100.0 * stats.accepted as f64 / stats.drafted.max(1) as f64,
                n as f64 / stats.cycles as f64,
                stats.rollbacks,
                stats.accept_hist,
                n as f64 / spec_s,
                stats.prompt_s * 1e3
            );
        }
        // `--spec auto` (#297): SuffixDrafter + MTP under DraftPolicy must equal greedy too.
        if std::env::var("LEANSONIC_Q38_SPEC_AUTO").as_deref() != Ok("0") {
            eng.reset()?;
            mtp.reset();
            let mut stats = SpecStats::default();
            let t0 = std::time::Instant::now();
            let (cur, draft, prefill_ms) =
                spec_prefill_prompt(&mut eng, &mut mtp, (embed, lm_head), &prompt, true)?;
            let got = spec_decode_tokens_auto(
                &mut eng,
                &mut mtp,
                (embed, lm_head),
                &prompt,
                cur,
                draft,
                n,
                3,
                &[],
                &mut stats,
                |_| {},
            )?;
            let spec_s = t0.elapsed().as_secs_f64() - prefill_ms / 1000.0;
            let first_diff = got.iter().zip(&reference).position(|(a, b)| a != b);
            let same = got == reference;
            ok &= same;
            eprintln!(
                "spec auto: equal {same} (first diff {first_diff:?}), {} cycles, accepted {}/{} drafts, {:.2} tokens/cycle, suffix cycles {} accepted {}/{}, decode {:.2} tok/s",
                stats.cycles,
                stats.accepted,
                stats.drafted,
                n as f64 / stats.cycles.max(1) as f64,
                stats.suffix_cycles,
                stats.suffix_accepted,
                stats.suffix_drafted,
                n as f64 / spec_s,
            );
        }
        if !ok {
            return Err("speculative output differs from greedy".into());
        }
        Ok(())
    }
}
