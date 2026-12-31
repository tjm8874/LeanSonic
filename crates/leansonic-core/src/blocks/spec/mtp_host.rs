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
//! [`crate::spec_curvek::SuffixDrafter`] under an online
//! [`crate::spec_curvek::DraftPolicy`].
//!
//! Attribution: the hybrid suffix + MTP draft/verify design is a clean-room reimplementation
//! of ideas learned from Basalt (<https://github.com/jesdga95/basalt>, MIT License,
//! Copyright (c) jesdga95 and contributors) and Strata (<https://github.com/Niko1221/Strata>,
//! MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors). No code was copied;
//! see `CREDITS.md`.

use core::ffi::c_void;
use std::ffi::CString;
use std::sync::Arc;

use crate::blocks::spec::mtp::Q4Ref;
use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUevent, CUfunction, CUmodule, CUstream, CudaContextHandle, DeviceBuf,
    PinnedHostBuf, CU_STREAM_NON_BLOCKING,
};
use crate::generated_low_ir as low_ir;
const Q38_D: usize = crate::generated_spec::Q38_D_SSOT;
const Q38_EXP: usize = crate::generated_spec::Q38_EXP_SSOT;
const Q38_HC: usize = crate::generated_spec::Q38_HC_SSOT;
const Q38_HC_D: usize = crate::generated_spec::Q38_HC_D_SSOT;
const Q38_HC_LOW: usize = crate::generated_spec::Q38_HC_LOW_SSOT;
const Q38_MOE_FF: usize = crate::generated_spec::Q38_MOE_FF_SSOT;
const Q38_TOP_K: usize = crate::generated_spec::Q38_TOP_K_SSOT;
const Q38_VOCAB: usize = crate::generated_spec::Q38_VOCAB_SSOT;
const Q38_MAX_VERIFY_BATCH: usize = crate::generated_spec::Q38_MAX_VERIFY_BATCH_SSOT;

/// Optional wide-GEMM fast path supplied by a target engine (`#1554` Wave 2A).
pub trait MtpKvFastPath {
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    fn try_project_f32_wide(
        &self,
        stream: CUstream,
        mat: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        x: CUdeviceptr,
        y: CUdeviceptr,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<bool, String>;

    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    fn try_mtp_hc_wide(
        &self,
        stream: CUstream,
        down: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        up: (CUdeviceptr, CUdeviceptr, CUdeviceptr),
        normed: CUdeviceptr,
        low: CUdeviceptr,
        mixed: CUdeviceptr,
        n: usize,
    ) -> Result<bool, String>;
}
use crate::safetensors::ShardedSafeTensors;

macro_rules! kargs {
    ($($arg:ident),+ $(,)?) => {
        [ $(core::ptr::from_mut(&mut $arg).cast::<c_void>()),+ ]
    };
}

pub const MTP: &str = crate::generated_spec::Q38_MTP_WEIGHT_PREFIX_1717_SSOT;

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

/// Callback resolving optional folded zero-centered RMSNorm offset per tensor.
pub type NormOffsetFn = fn(&str, &[u8], bool) -> f32;

fn f32_norm(
    ctx: &Arc<CudaContextHandle>,
    st: &ShardedSafeTensors,
    name: &str,
    n: usize,
    add_one: bool,
    norm_offset: NormOffsetFn,
) -> Result<DeviceBuf, String> {
    let tensor = st.require(name, "BF16", &[n]);
    let off = norm_offset(name, tensor.data, add_one);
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
    norm_offset: NormOffsetFn,
) -> Result<Hc, String> {
    Ok(Hc {
        norm: f32_norm(
            ctx,
            st,
            &format!("{p}.hc_norm.weight"),
            Q38_HC_D,
            zero_centered,
            norm_offset,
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
const SW_W: usize = crate::generated_spec::Q38_SW_W_BYTES_SSOT; // 400 MiB
const SW_SB: usize = crate::generated_spec::Q38_SW_SB_BYTES_SSOT; // 50 MiB
const SW_PROJ: usize = crate::generated_spec::Q38_SW_PROJ_BYTES_SSOT;
const SW_LAYER: usize = crate::generated_spec::Q38_SW_LAYER_BYTES_SSOT;
const SW_GROUPS: usize = crate::generated_spec::Q38_SW_GROUPS_PER_PROJ_SSOT;
const SW_Z24_LO: usize = crate::generated_spec::Q38_SW_Z24_LO_BYTES_SSOT; // 50 MiB
const SW_Z24_HI: usize = crate::generated_spec::Q38_SW_Z24_HI_BYTES_SSOT; // 25 MiB
const SW_Z24_PROJ: usize = crate::generated_spec::Q38_SW_Z24_PROJ_BYTES_SSOT; // 475 MiB
const SW_Z24_LAYER: usize = crate::generated_spec::Q38_SW_Z24_LAYER_BYTES_SSOT; // 1,425 MiB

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
    /// `q38_mtp_argmax_conf` (#306): argmax plus top-1 probability; absent in older cubins.
    argmax_conf: Option<CUfunction>,
    /// Batched prompt warm-up & verify extend (#306, #413); `None` in older cubins.
    rows: Option<RowFns>,
    /// Blackwell BF16 Tensor Core `B <= 9` Q4 GEMM (#411, #413).
    q4_tc_bf16: Option<CUfunction>,
    /// Fast radix Top-512 + `12:1` GQA `66`-split sparse QSA attention (#413).
    qsa_fast: Option<MtpQsaFast>,
    /// Compact draft vocabulary head (#306 Step 2): `(q38_mtp_q4_gemv_rows,
    /// q38_mtp_argmax_conf_rows)`; `None` in older cubins.
    compact: Option<(CUfunction, CUfunction)>,
    rmsnorm: CUfunction,
    add_bcast4: CUfunction,
}

#[derive(Clone, Copy)]
struct MtpQsaFast {
    score_graph: CUfunction,
    select_compact: CUfunction,
    attn_split_i8: CUfunction,
    attn_reduce: CUfunction,
}

const MTP_QSA_SPLITS: usize = crate::generated_spec::Q38_MTP_QSA_SPLITS_SSOT;

struct MtpQsaScratch {
    sel_blocks: DeviceBuf,
    part_m: DeviceBuf,
    part_l: DeviceBuf,
    part_o: DeviceBuf,
}

impl MtpQsaScratch {
    fn alloc(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let ml_bytes = low_ir::q38_mtp_qsa_part_ml_bytes_1117_ir() as usize;
        let o_bytes = low_ir::q38_mtp_qsa_part_o_bytes_1117_ir() as usize;
        Ok(Self {
            sel_blocks: DeviceBuf::alloc_zeroed(ctx, 512 * 4)?,
            part_m: DeviceBuf::alloc_zeroed(ctx, ml_bytes)?,
            part_l: DeviceBuf::alloc_zeroed(ctx, ml_bytes)?,
            part_o: DeviceBuf::alloc_zeroed(ctx, o_bytes)?,
        })
    }
}

/// Kernels of the batched MTP KV warm-up ([`Qwen38MtpDrafter::step_kv_only_rows`]).
#[derive(Clone, Copy)]
struct RowFns {
    embed: CUfunction,
    gemm: CUfunction,
    gemm_tc: Option<CUfunction>,
    hc_norm4: CUfunction,
    hc_down_b4: CUfunction,
    hc_down_b9: Option<CUfunction>,
    hc_up_b8: CUfunction,
    hc_up_b9: Option<CUfunction>,
    qsa_prep: CUfunction,
    qsa_blocks: CUfunction,
    rmsnorm: CUfunction,
    add_bcast4: CUfunction,
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Default VRAM for the drafter's hot-expert cache when its MoE is pinned.
pub const DEFAULT_EXPERT_CACHE_MIB: usize =
    crate::generated_spec::Q38_MTP_DEFAULT_EXPERT_CACHE_MIB_SSOT;

/// One expert's record in the drafter's pinned MoE slab (`[w | lo | hi]` of one projection).
const MTP_EXPERT_RECORD: usize = crate::generated_spec::Q38_MTP_EXPERT_RECORD_SSOT; // 972,800 B
/// Pointer table of one projection (`512` record addresses).
const MTP_TABLE_BYTES: usize = crate::generated_spec::Q38_MTP_TABLE_BYTES_SSOT;

/// VRAM cache of the drafter's most used MoE experts (#306) when its Z24 slab lives in pinned
/// host memory: the MoE kernels read experts through a pointer table (record mode), whose
/// entries point into VRAM slots for cached experts and into the pinned slab otherwise. After
/// each drafting step a selected expert that is not cached is copied into the least recently
/// used slot (at most two per step, so the copies stay off the next verify's PCIe traffic;
/// `LEANSONIC_Q38_MTP_CACHE_SEEN` / `_ADMIT` tune both). Drafts are unchanged by the cache:
/// the same bytes are read from either place.
struct ExpertCache {
    slots: DeviceBuf,
    n_slots: usize,
    table: DeviceBuf,
    host_table: Vec<u64>,
    host_base: CUdeviceptr,
    host_ptr: *const u8,
    slot_of: Vec<Option<usize>>,
    owner: Vec<Option<usize>>,
    last_use: Vec<u64>,
    seen: Vec<u8>,
    clock: u64,
    pub hits: usize,
    pub lookups: usize,
    /// Admissions copy on their own stream, overlapping the next verify; the next MoE waits
    /// for `copied` (recorded after the last admission) when `pending`.
    copy_stream: CUstream,
    copied: CUevent,
    pending: bool,
    /// Admission policy: uses before an expert is copied in, and copies per step.
    admit_after: u8,
    admit_per_step: usize,
}

impl ExpertCache {
    fn new(
        ctx: &Arc<CudaContextHandle>,
        pinned: &PinnedHostBuf,
        n_slots: usize,
    ) -> Result<Self, String> {
        let slots = DeviceBuf::alloc_uninit(
            ctx,
            low_ir::q38_mtp_expert_slots_alloc_bytes_1117_ir(n_slots as u64) as usize,
        )?;
        let host_table: Vec<u64> = (0..3 * Q38_EXP)
            .map(|i| pinned.dev_ptr + (i * MTP_EXPERT_RECORD) as u64)
            .collect();
        let bytes: Vec<u8> = host_table.iter().flat_map(|a| a.to_ne_bytes()).collect();
        let mut copy_stream: CUstream = core::ptr::null_mut();
        let mut copied: CUevent = core::ptr::null_mut();
        if low_ir::q38_mtp_has_slots_1117_ir(n_slots as u64) {
            unsafe {
                check_cu(
                    (ctx.api.cuStreamCreate)(&mut copy_stream, CU_STREAM_NON_BLOCKING),
                    "cuStreamCreate(mtp expert cache)",
                )?;
                // `CU_EVENT_DISABLE_TIMING`.
                check_cu(
                    (ctx.api.cuEventCreate)(&mut copied, 2),
                    "cuEventCreate(mtp expert cache)",
                )?;
            }
        }
        Ok(Self {
            slots,
            n_slots,
            table: DeviceBuf::from_host_bytes(ctx, &bytes)?,
            host_table,
            host_base: pinned.dev_ptr,
            host_ptr: pinned.host_ptr.cast_const(),
            slot_of: vec![None; Q38_EXP],
            owner: vec![None; n_slots],
            last_use: vec![0; n_slots],
            seen: vec![0; Q38_EXP],
            clock: 0,
            hits: 0,
            lookups: 0,
            copy_stream,
            copied,
            pending: false,
            admit_after: low_ir::q38_mtp_admit_after_clamp_1117_ir(env_usize(
                "LEANSONIC_Q38_MTP_CACHE_SEEN",
                1,
            ) as u64) as u8,
            admit_per_step: env_usize("LEANSONIC_Q38_MTP_CACHE_ADMIT", 2),
        })
    }

    /// Accounts the experts one drafting step selected and admits repeat visitors; call while
    /// no kernel reading the table is in flight (after the step's sync).
    fn observe(&mut self, ctx: &CudaContextHandle, ids: &[i32]) -> Result<(), String> {
        let s = self.copy_stream;
        self.clock += 1;
        let mut admitted = 0;
        for &e in ids {
            let Some(e) = usize::try_from(e)
                .ok()
                .filter(|&e| low_ir::q38_mtp_expert_id_valid_1117_ir(e as u64))
            else {
                continue;
            };
            self.lookups += 1;
            if let Some(slot) = self.slot_of[e] {
                self.hits += 1;
                self.last_use[slot] = self.clock;
                continue;
            }
            self.seen[e] = self.seen[e].saturating_add(1);
            if !low_ir::q38_mtp_expert_can_admit_1117_ir(
                self.n_slots as u64,
                self.seen[e] as u64,
                self.admit_after as u64,
                admitted as u64,
                self.admit_per_step as u64,
            ) {
                continue;
            }
            // Least recently used slot (empty slots have `last_use == 0`).
            let slot = (0..self.n_slots).min_by_key(|&i| self.last_use[i]).unwrap();
            if let Some(old) = self.owner[slot].take() {
                self.slot_of[old] = None;
                self.seen[old] = 0;
                for p in 0..3 {
                    self.host_table[p * Q38_EXP + old] =
                        self.host_base + ((p * Q38_EXP + old) * MTP_EXPERT_RECORD) as u64;
                }
                self.write_table(ctx, old)?;
            }
            for p in 0..3 {
                let dst = self.slots.ptr + ((p * self.n_slots + slot) * MTP_EXPERT_RECORD) as u64;
                let src = unsafe { self.host_ptr.add((p * Q38_EXP + e) * MTP_EXPERT_RECORD) };
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyHtoDAsync_v2)(dst, src.cast(), MTP_EXPERT_RECORD, s),
                        "HtoD(mtp expert cache)",
                    )?;
                }
                self.host_table[p * Q38_EXP + e] = dst;
            }
            // The next MoE waits for the copy (`wait_copies`) before reading this entry.
            self.write_table(ctx, e)?;
            self.owner[slot] = Some(e);
            self.slot_of[e] = Some(slot);
            self.last_use[slot] = self.clock;
            admitted += 1;
        }
        if low_ir::df2_nonzero_len_1153_ir(admitted as u64) {
            unsafe {
                check_cu(
                    (ctx.api.cuEventRecord)(self.copied, s),
                    "cuEventRecord(mtp expert cache)",
                )?;
            }
            self.pending = true;
        }
        Ok(())
    }

    /// Orders the admissions before the next MoE kernels on `s`.
    fn wait_copies(&mut self, ctx: &CudaContextHandle, s: CUstream) -> Result<(), String> {
        if self.pending {
            unsafe {
                check_cu(
                    (ctx.api.cuStreamWaitEvent)(s, self.copied, 0),
                    "cuStreamWaitEvent(mtp expert cache)",
                )?;
            }
            self.pending = false;
        }
        Ok(())
    }

    /// Publishes expert `e`'s three table entries (synchronous: no MoE kernel is in flight).
    fn write_table(&self, ctx: &CudaContextHandle, e: usize) -> Result<(), String> {
        for p in 0..3 {
            let i = low_ir::q38_mtp_expert_table_idx_1117_ir(p as u64, e as u64) as usize;
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(
                        self.table.ptr + (i * 8) as u64,
                        (&self.host_table[i] as *const u64).cast(),
                        8,
                    ),
                    "HtoD(mtp expert table)",
                )?;
            }
        }
        Ok(())
    }
}

/// Compact draft vocabulary (#306 Step 2): the first `base` token ids (BPE merge order, roughly
/// by frequency) plus every token the drafter has seen in this context, up to `cap` rows. The
/// MTP head then reads `~1/7` of the `248,320`-row `lm_head`. A draft outside it is simply
/// rejected by the target's verify (speed only).
struct CompactHead {
    ids: DeviceBuf,
    logits: DeviceBuf,
    cap: usize,
    base: usize,
    /// Rows on the device.
    n: usize,
    seen: Vec<u64>,
    /// `seen` of the base rows alone (restored by `reset`).
    base_seen: Vec<u64>,
    pending: Vec<i32>,
    /// Compact drafts below this top-1 probability are redone with the full head.
    fallback: f32,
}

impl CompactHead {
    /// `ranked`: base rows (most frequent first); context tokens are added on top, up to `cap`.
    fn new(ctx: &Arc<CudaContextHandle>, ranked: &[u32], cap: usize) -> Result<Self, String> {
        let mut base_ids: Vec<i32> = Vec::with_capacity(ranked.len().min(cap));
        let mut seen = vec![0u64; low_ir::q38_mtp_compact_bitset_words_1117_ir() as usize];
        for &t in ranked {
            let t = t as usize;
            let already = t < Q38_VOCAB && (seen[t / 64] & (1 << (t % 64)) != 0);
            if !low_ir::q38_mtp_compact_base_add_ok_1117_ir(
                base_ids.len() as u64,
                cap as u64,
                t as u64,
                already,
            ) {
                continue;
            }
            seen[t / 64] |= 1 << (t % 64);
            base_ids.push(t as i32);
        }
        let base = base_ids.len();
        // Ascending ids keep the gathered `lm_head` rows in address order.
        base_ids.sort_unstable();
        let dev = DeviceBuf::alloc_zeroed(ctx, cap * 4)?;
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoD_v2)(dev.ptr, base_ids.as_ptr().cast(), base * 4),
                "HtoD(compact vocab)",
            )?;
        }
        let base_seen = seen.clone();
        Ok(Self {
            ids: dev,
            logits: DeviceBuf::alloc_zeroed(ctx, cap * 4)?,
            cap,
            base,
            n: base,
            seen,
            base_seen,
            pending: Vec::new(),
            fallback: std::env::var("LEANSONIC_Q38_MTP_VOCAB_FALLBACK")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.5),
        })
    }

    fn note(&mut self, tok: u32) {
        let t = tok as usize;
        if !low_ir::q38_mtp_compact_can_note_1117_ir(
            t as u64,
            self.n as u64,
            self.pending.len() as u64,
            self.cap as u64,
        ) {
            return;
        }
        let (w, b) = (t / 64, 1u64 << (t % 64));
        if self.seen[w] & b == 0 {
            self.seen[w] |= b;
            self.pending.push(tok as i32);
        }
    }

    /// Drops the context tokens (a new conversation), keeping the base rows.
    fn reset(&mut self) {
        self.seen.copy_from_slice(&self.base_seen);
        self.n = self.base;
        self.pending.clear();
    }

    fn flush(&mut self, ctx: &CudaContextHandle, s: CUstream) -> Result<(), String> {
        if self.pending.is_empty() {
            return Ok(());
        }
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.ids.ptr + (self.n * 4) as u64,
                    self.pending.as_ptr().cast(),
                    low_ir::q38_mtp_compact_flush_bytes_1117_ir(self.pending.len() as u64) as usize,
                    s,
                ),
                "HtoD(compact vocab rows)",
            )?;
        }
        self.n += self.pending.len();
        self.pending.clear();
        Ok(())
    }
}

/// Base rows of the compact draft vocabulary (`0`: full head by default; see the README for why
/// `--spec auto` keeps it off), and room for context tokens on top.
const DEFAULT_COMPACT_BASE: usize = crate::generated_spec::Q38_MTP_DEFAULT_COMPACT_BASE_SSOT;
/// Built-in draft ranking (#306 Step 2b): the 32,768 ids with the highest target softmax mass
/// over the prompts in `data/qwen38_draft_vocab_prompts.txt` (`mtp_vocab_profile` test),
/// little-endian `u32`, most probable first. It only picks which rows the drafter scores;
/// acceptance stays target-greedy.
pub(crate) static DRAFT_VOCAB_RANKING: &[u8] =
    include_bytes!("../../../data/qwen38_draft_vocab_32k.bin");
const COMPACT_EXTRA: usize = crate::generated_spec::Q38_MTP_COMPACT_EXTRA_SSOT;

/// Rows per batched MTP KV warm-up launch.
const MTP_WARM_ROWS: usize = crate::generated_spec::Q38_MTP_WARM_ROWS_SSOT;

/// Scratch of the batched warm-up, `MTP_WARM_ROWS` rows (allocated on first use).
struct RowScratch {
    cap_rows: usize,
    tok: DeviceBuf,
    tok_pinned: PinnedHostBuf,
    pos_pinned: PinnedHostBuf,
    tok_pinned_cap: usize,
    pos_pinned_cap: usize,
    tok_pinned_off: usize,
    pos_pinned_off: usize,
    ehc: DeviceBuf,
    e: DeviceBuf,
    eproj: DeviceBuf,
    h: DeviceBuf,
    hc: DeviceBuf,
    normed: DeviceBuf,
    low: DeviceBuf,
    inj4: DeviceBuf,
    mixed: DeviceBuf,
    proj: DeviceBuf,
    qrot: DeviceBuf,
    qgate: DeviceBuf,
    iq: DeviceBuf,
}

impl RowScratch {
    const TOK_PINNED_CAP: usize = crate::generated_spec::Q38_MTP_TOK_PINNED_CAP_SSOT;
    const POS_PINNED_CAP: usize = crate::generated_spec::Q38_MTP_POS_PINNED_CAP_SSOT;

    fn alloc_rows(ctx: &Arc<CudaContextHandle>, cap_rows: usize) -> Result<Self, String> {
        let u = |floats: usize| {
            DeviceBuf::alloc_uninit(
                ctx,
                low_ir::q38_mtp_rows_f32_bytes_1117_ir(cap_rows as u64, floats as u64) as usize,
            )
        };
        Ok(Self {
            cap_rows,
            tok: u(1)?,
            tok_pinned: PinnedHostBuf::alloc_uninit(ctx, Self::TOK_PINNED_CAP * 4)?,
            pos_pinned: PinnedHostBuf::alloc_uninit(ctx, Self::POS_PINNED_CAP * 4)?,
            tok_pinned_cap: Self::TOK_PINNED_CAP,
            pos_pinned_cap: Self::POS_PINNED_CAP,
            tok_pinned_off: 0,
            pos_pinned_off: 0,
            ehc: u(Q38_HC_D)?,
            e: u(Q38_D)?,
            eproj: u(Q38_D)?,
            h: u(Q38_HC_D)?,
            hc: u(Q38_HC_D)?,
            normed: u(Q38_HC_D)?,
            low: u(Q38_HC_LOW)?,
            inj4: u(4)?,
            mixed: u(Q38_D)?,
            proj: u(13_952)?,
            qrot: u(6_144)?,
            qgate: u(6_144)?,
            iq: u(512)?,
        })
    }

    fn alloc(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let mut last_err = String::new();
        let free_gib = ctx.mem_info().map_or(0, |(f, _)| f >> 30);
        let caps: &[usize] = match low_ir::q38_mtp_warm_tier_1117_ir(free_gib as u64) {
            0 => &[1024, 512, 256, 128, MTP_WARM_ROWS, 32, 16, 8],
            1 => &[256, 128, MTP_WARM_ROWS, 32, 16, 8],
            _ => &[MTP_WARM_ROWS, 32, 16, 8],
        };
        for &cap in caps {
            match Self::alloc_rows(ctx, cap) {
                Ok(s) => return Ok(s),
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }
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
        None => {
            let stdint_defs = "typedef signed char int8_t; typedef unsigned char uint8_t; typedef short int16_t; typedef unsigned short uint16_t; typedef int int32_t; typedef unsigned int uint32_t; typedef long long int64_t; typedef unsigned long long uint64_t;";
            let inlined = src.replace("#include <stdint.h>", stdint_defs).replace(
                "#include \"include/leansonic_verified.cuh\"",
                &include_str!("../../../../../kernels/include/leansonic_verified.cuh")
                    .replace("#include <stdint.h>", ""),
            );
            let inlined = crate::certified_head::inline_cuda(&inlined);
            crate::cuda_ffi::compile_cuda_to_ptx_nvrtc(&inlined, "compute_120a")?
        }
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

pub(crate) fn get(
    ctx: &Arc<CudaContextHandle>,
    m: CUmodule,
    name: &str,
) -> Result<CUfunction, String> {
    let c = CString::new(name).unwrap();
    let mut f: CUfunction = core::ptr::null_mut();
    unsafe { check_cu((ctx.api.cuModuleGetFunction)(&mut f, m, c.as_ptr()), name)? };
    Ok(f)
}

/// The MTP drafter (one decoder layer + its own KV cache and position).
pub struct MtpHostDrafter {
    ctx: Arc<CudaContextHandle>,
    fns: Fns,
    max_ctx: usize,
    kv_cap: usize,
    pub(crate) pos: usize,
    /// Top-1 softmax probability of the last full `step`'s draft (`NaN` when unknown).
    last_conf: f32,
    /// Batched warm-up scratch (#306), allocated on the first batched prompt.
    rows_scratch: Option<RowScratch>,
    /// VRAM cache of hot MoE experts when the Z24 slab is pinned in record layout (#306).
    expert_cache: Option<ExpertCache>,
    /// Compact draft vocabulary head (#306 Step 2), `None` for the full head.
    compact: Option<CompactHead>,
    /// Compact drafts redone with the full head (low confidence).
    pub compact_fallbacks: usize,
    /// Fast radix-sparse Split-KV scratch (#413).
    qsa_fast_scratch: Option<MtpQsaScratch>,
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
    pub(crate) z24_bases: Option<(u32, u32)>,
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

unsafe impl Send for MtpHostDrafter {}

/// Callback type for Z24 planar nibble repacking injected by the target model adapter.
pub type PackZ24Fn = fn(&[u8], &[u8], &mut [u32], &mut [u32]) -> Option<(u8, u8)>;

impl MtpHostDrafter {
    /// Loads `language_model.mtp.*` from the target's shards into `ctx` (the target engine's
    /// context). `zero_centered` must match the target (`1 + w` RMSNorm weights). The MoE slab
    /// goes to VRAM when `vram_reserve` bytes stay free after it, else to pinned host memory.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_sources(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        max_ctx: usize,
        zero_centered: bool,
        vram_reserve: usize,
        q38_src: &str,
        mtp_src: &str,
        pack_z24: PackZ24Fn,
        norm_offset: NormOffsetFn,
    ) -> Result<Self, String> {
        ctx.bind_current()?;
        let q38 = load_module(
            ctx,
            "LEANSONIC_QWEN38_CUBIN_PATH",
            "qwen38_sm120a.cubin",
            q38_src,
        )?;
        let mtp = load_module(
            ctx,
            "LEANSONIC_QWEN38_MTP_CUBIN_PATH",
            "qwen38_mtp_sm120a.cubin",
            mtp_src,
        )?;
        let q4_tc_bf16 = get(ctx, q38, "q38_q4_gemm_b8_tc_bf16").ok();
        let qsa_fast = (|| -> Result<MtpQsaFast, String> {
            Ok(MtpQsaFast {
                score_graph: get(ctx, q38, "q38_qsa_score_blocks_graph")?,
                select_compact: get(ctx, q38, "q38_qsa_select_top512_compact")?,
                attn_split_i8: get(ctx, q38, "q38_qsa_attn_split_i8")?,
                attn_reduce: get(ctx, q38, "q38_qsa_attn_reduce")?,
            })
        })()
        .ok();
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
            argmax_conf: get(ctx, mtp, "q38_mtp_argmax_conf").ok(),
            q4_tc_bf16,
            qsa_fast,
            rows: (|| -> Result<RowFns, String> {
                Ok(RowFns {
                    embed: get(ctx, q38, "q38_embed_init_hc4_batch")?,
                    gemm: get(ctx, q38, "q38_q4_gemm_b8")?,
                    gemm_tc: q4_tc_bf16,
                    hc_norm4: get(ctx, q38, "q38_hc_norm4_batch")?,
                    hc_down_b4: get(ctx, q38, "q38_hc_down_inj_10k_b4")?,
                    hc_down_b9: get(ctx, q38, "q38_hc_down_inj_10k_b9").ok(),
                    hc_up_b8: get(ctx, q38, "q38_hc_up_mix4_b8")?,
                    hc_up_b9: get(ctx, q38, "q38_hc_up_mix4_b9").ok(),
                    qsa_prep: get(ctx, q38, "q38_qsa_prep_batch")?,
                    qsa_blocks: get(ctx, q38, "q38_qsa_build_blocks_batch")?,
                    rmsnorm: get(ctx, mtp, "q38_mtp_rmsnorm_rows")?,
                    add_bcast4: get(ctx, mtp, "q38_mtp_add_bcast4_rows")?,
                })
            })()
            .ok(),
            compact: get(ctx, mtp, "q38_mtp_q4_gemv_rows")
                .and_then(|g| Ok((g, get(ctx, mtp, "q38_mtp_argmax_conf_rows")?)))
                .ok(),
            _q38: q38,
            _mtp: mtp,
        };
        let z = zero_centered;
        let lp = format!("{MTP}.layers.0");
        let sp = format!("{lp}.self_attn");
        let init_kv_cap = max_ctx.clamp(1, 4_096);
        let init_blocks = init_kv_cap / 4 + 16;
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

        let z24_fit = pack_z24(gsc, gbi, &mut lo_g, &mut hi_g)
            .zip(pack_z24(usc, ubi, &mut lo_u, &mut hi_u))
            .zip(pack_z24(dsc, dbi, &mut lo_d, &mut hi_d));

        let (free, _) = ctx.mem_info()?;
        let (switch, z24_bases, moe_in_vram) =
            if let Some((((g_sc, g_bi), (u_sc, u_bi)), (d_sc, d_bi))) = z24_fit {
                let in_vram = free > SW_Z24_LAYER + vram_reserve;
                let slab = if in_vram {
                    Slab::Vram(DeviceBuf::alloc_uninit(ctx, SW_Z24_LAYER)?)
                } else {
                    Slab::Pinned(PinnedHostBuf::alloc_uninit(ctx, SW_Z24_LAYER)?)
                };
                // Pinned slabs use per-expert records (`[w | lo | hi]`, #306) so a VRAM expert cache
                // can swap individual experts in through the kernels' record-table mode.
                let records = !in_vram;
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
                    if records {
                        let Slab::Pinned(b) = &slab else {
                            unreachable!("record slabs are pinned")
                        };
                        let sizes = [SW_W / Q38_EXP, SW_Z24_LO / Q38_EXP, SW_Z24_HI / Q38_EXP];
                        for e in 0..Q38_EXP {
                            let mut off = (proj_i * Q38_EXP + e) * MTP_EXPERT_RECORD;
                            for (plane, size) in [w, lo, hi].into_iter().zip(sizes) {
                                unsafe {
                                    core::ptr::copy_nonoverlapping(
                                        plane[e * size..(e + 1) * size].as_ptr(),
                                        b.host_ptr.add(off),
                                        size,
                                    )
                                };
                                off += size;
                            }
                        }
                        continue;
                    }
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
        let qsa_fast_scratch = if fns.qsa_fast.is_some() {
            MtpQsaScratch::alloc(ctx).ok()
        } else {
            None
        };
        Ok(Self {
            norm_emb: f32_norm(
                ctx,
                st,
                &format!("{MTP}.pre_fc_norm_embedding.weight"),
                Q38_D,
                z,
                norm_offset,
            )?,
            norm_hid: f32_norm(
                ctx,
                st,
                &format!("{MTP}.pre_fc_norm_hidden.weight"),
                Q38_HC_D,
                z,
                norm_offset,
            )?,
            fc_emb: Q4::load(ctx, st, &[(&format!("{MTP}.fc_embedding"), Q38_D)], Q38_D)?,
            fc_hid: Q4::load(ctx, st, &[(&format!("{MTP}.fc_hidden"), Q38_D)], Q38_D)?,
            attn_hc: load_hc(
                ctx,
                st,
                &format!("{lp}.attn_hyper_connection"),
                z,
                true,
                norm_offset,
            )?,
            mlp_hc: load_hc(
                ctx,
                st,
                &format!("{lp}.mlp_hyper_connection"),
                z,
                true,
                norm_offset,
            )?,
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
            q_norm: f32_norm(ctx, st, &format!("{sp}.q_norm.weight"), 256, z, norm_offset)?,
            k_norm: f32_norm(ctx, st, &format!("{sp}.k_norm.weight"), 256, z, norm_offset)?,
            iq_norm: f32_norm(
                ctx,
                st,
                &format!("{sp}.indexer.q_layernorm.weight"),
                128,
                z,
                norm_offset,
            )?,
            ik_norm: f32_norm(
                ctx,
                st,
                &format!("{sp}.indexer.k_layernorm.weight"),
                128,
                z,
                norm_offset,
            )?,
            k_cache: zeros(init_kv_cap * 512 * 2)?,
            v_cache: zeros(init_kv_cap * 512 * 2)?,
            idx_raw_k: zeros(init_kv_cap * 128 * 4)?,
            idx_block_k: zeros(init_blocks * 128 * 4)?,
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
            mixer: load_hc(
                ctx,
                st,
                &format!("{MTP}.hyper_connection_mixer"),
                z,
                false,
                norm_offset,
            )?,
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
            kv_cap: init_kv_cap,
            pos: 0,
            last_conf: f32::NAN,
            rows_scratch: None,
            expert_cache: None,
            compact: None,
            compact_fallbacks: 0,
            qsa_fast_scratch,
        })
        .and_then(|mut m: Self| {
            // A pinned Z24 slab is in record layout: the MoE kernels need the pointer table.
            if let (Slab::Pinned(b), Some(_)) = (&m.switch, m.z24_bases) {
                m.expert_cache = Some(ExpertCache::new(ctx, b, 0)?);
            }
            Ok(m)
        })
    }

    /// Gives the pinned-MoE drafter a VRAM cache of up to `bytes` for its hot experts (#306),
    /// reserving at least `192 MiB` of free VRAM so `verify checkpoints (K=8)` and batched MTP
    /// prefill warm-up (`RowScratch(64)`) never spill to host-mapped PCIe or serial per-row warm-up.
    /// No-op when the MoE slab is already in VRAM.
    pub fn enable_expert_cache(&mut self, bytes: usize) -> Result<(), String> {
        let Slab::Pinned(b) = &self.switch else {
            return Ok(());
        };
        if self.z24_bases.is_none() {
            return Ok(());
        }
        // Reserve `640 MiB` for wide prefill workspace (~475 MiB) + batched MTP warm-up
        // (`RowScratch(64)`, 20 MiB) + `verify checkpoints (K=8)` (80 MiB) + headroom.
        const SPEC_VERIFY_RESERVE_BYTES: usize =
            crate::generated_spec::Q38_MTP_SPEC_VERIFY_RESERVE_BYTES_SSOT;
        let _ = SPEC_VERIFY_RESERVE_BYTES;
        let free_vram = self.ctx.mem_info().map_or(bytes, |(f, _)| f);
        let slots =
            low_ir::q38_mtp_expert_cache_slots_1117_ir(bytes as u64, free_vram as u64) as usize;
        self.ctx.sync_compute()?;
        self.expert_cache = Some(ExpertCache::new(&self.ctx, b, slots)?);
        Ok(())
    }

    /// `(hits, lookups, slots)` of the expert cache, if any.
    pub fn expert_cache_stats(&self) -> Option<(usize, usize, usize)> {
        self.expert_cache
            .as_ref()
            .map(|c| (c.hits, c.lookups, c.n_slots))
    }

    /// The drafter's own `[4, 2560]` HC output of the last `step` (before its mixer). Passing it
    /// back as `hc_hidden` chains the drafter for `K > 1`.
    pub fn hc_out(&self) -> CUdeviceptr {
        self.d_hc.ptr
    }

    /// Post-mixer `[2560]` FP32 hidden state (`h_MTP`) that predicted the last full-`step` draft
    /// token `T1` (`#845` DMTP `T1` residual conditioner input).
    pub fn h_mtp_ptr(&self) -> CUdeviceptr {
        self.d_mixed.ptr
    }

    /// Top-1 softmax probability the drafter gave its last full-`step` draft (`NaN` if the
    /// MTP cubin predates `q38_mtp_argmax_conf`). It steers the draft length only (#306).
    pub fn last_conf(&self) -> f32 {
        self.last_conf
    }

    /// MTP positions consumed so far (one per `step`).
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Restarts the drafter's own context (KV cache contents are overwritten as positions
    /// are re-fed).
    pub fn reset(&mut self) {
        let prev_pos = self.pos;
        self.pos = 0;
        self.last_conf = f32::NAN;
        if let Some(c) = self.compact.as_mut() {
            c.reset();
        }
        let _ = self.ctx.bind_current();
        let _ = self.ctx.sync_compute();
        if let Some(b) = self.rows_scratch.as_mut() {
            b.tok_pinned_off = 0;
            b.pos_pinned_off = 0;
        }
        if low_ir::df2_nonzero_len_1153_ir(prev_pos as u64) {
            let clear_rows =
                low_ir::q38_mtp_reset_clear_rows_1117_ir(prev_pos as u64, self.kv_cap as u64)
                    as usize;
            let clear_blocks = low_ir::q38_mtp_reset_clear_blocks_1117_ir(
                clear_rows as u64,
                (self.idx_block_k.byte_len / (128 * 4)) as u64,
            ) as usize;
            unsafe {
                let rc1 = (self.ctx.api.cuMemsetD8Async)(
                    self.idx_raw_k.ptr,
                    0,
                    clear_rows * 128 * 4,
                    self.ctx.compute_stream,
                );
                let rc2 = (self.ctx.api.cuMemsetD8Async)(
                    self.idx_block_k.ptr,
                    0,
                    clear_blocks * 128 * 4,
                    self.ctx.compute_stream,
                );
                if rc1 != 0 || rc2 != 0 {
                    eprintln!("[qwen38_mtp] reset CUDA error (raw={rc1}, block={rc2})");
                    debug_assert!(rc1 == 0 && rc2 == 0);
                }
            }
        }
    }

    pub fn ensure_kv_capacity(&mut self, needed: usize) -> Result<(), String> {
        match low_ir::q38_mtp_kv_cap_status_1117_ir(
            needed as u64,
            self.kv_cap as u64,
            self.max_ctx as u64,
        ) {
            0 => {
                return Err(format!(
                    "MTP drafter requested {needed} tokens, exceeding max_ctx {}",
                    self.max_ctx
                ));
            }
            1 => return Ok(()),
            _ => {}
        }
        let new_cap =
            low_ir::q38_mtp_kv_new_cap_1117_ir(needed as u64, self.max_ctx as u64) as usize;
        let new_blocks = low_ir::q38_mtp_kv_new_blocks_1117_ir(new_cap as u64) as usize;
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        let s = self.ctx.compute_stream;
        let grow =
            |old: &mut DeviceBuf, new_bytes: usize, live_bytes: usize| -> Result<(), String> {
                let mut next = DeviceBuf::alloc_zeroed(&self.ctx, new_bytes)?;
                if low_ir::df2_nonzero_len_1153_ir(live_bytes as u64) {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(next.ptr, old.ptr, live_bytes, s),
                            "DtoD(mtp grow kv)",
                        )?;
                    }
                }
                core::mem::swap(old, &mut next);
                self.ctx.sync_compute()?;
                Ok(())
            };
        let live_pos = self.pos;
        let live_blk = live_pos.div_ceil(4);
        grow(&mut self.k_cache, new_cap * 512 * 2, live_pos * 512 * 2)?;
        grow(&mut self.v_cache, new_cap * 512 * 2, live_pos * 512 * 2)?;
        grow(&mut self.idx_raw_k, new_cap * 128 * 4, live_pos * 128 * 4)?;
        grow(
            &mut self.idx_block_k,
            new_blocks * 128 * 4,
            live_blk * 128 * 4,
        )?;
        self.kv_cap = new_cap;
        Ok(())
    }

    /// Switches the head to the compact draft vocabulary (#306 Step 2): the first `base` ids of
    /// `ranked` (most frequent first) plus every token seen in the context, up to `base + extra`
    /// rows. `base == 0` restores the full `248,320`-row head. No-op when the MTP cubin predates
    /// the compact kernels.
    pub fn set_compact_vocab(
        &mut self,
        ranked: &[u32],
        base: usize,
        extra: usize,
    ) -> Result<(), String> {
        self.compact = None;
        if low_ir::q38_mtp_compact_enable_ok_1117_ir(base as u64, self.fns.compact.is_some()) {
            let base =
                low_ir::q38_mtp_compact_base_clamped_1117_ir(base as u64, ranked.len() as u64)
                    as usize;
            self.compact = Some(CompactHead::new(&self.ctx, &ranked[..base], base + extra)?);
        }
        Ok(())
    }

    /// [`Self::set_compact_vocab`] from the environment: `LEANSONIC_Q38_MTP_VOCAB=<base>` rows
    /// (default `0` = full head; `32768` = the built-in ranking) of the ranking in `LEANSONIC_Q38_MTP_VOCAB_FILE`
    /// (little-endian `u32` ids, most frequent first), else of the built-in ranking.
    pub fn set_compact_vocab_from_env(&mut self) -> Result<(), String> {
        let base = std::env::var("LEANSONIC_Q38_MTP_VOCAB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_COMPACT_BASE);
        if base == 0 {
            return self.set_compact_vocab(&[], 0, 0);
        }
        let ranked: Vec<u32> = match std::env::var("LEANSONIC_Q38_MTP_VOCAB_FILE") {
            Ok(path) => {
                let bytes = std::fs::read(&path).map_err(|e| format!("read {path}: {e}"))?;
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes)
                    .collect()
            }
            Err(_) => DRAFT_VOCAB_RANKING
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect(),
        };
        if ranked
            .iter()
            .any(|&t| !low_ir::q38_mtp_tok_in_vocab_1117_ir(t as u64))
        {
            return Err("draft vocabulary ranking has an out-of-range id".into());
        }
        self.set_compact_vocab(&ranked, base, COMPACT_EXTRA)
    }

    /// Rows of the compact draft vocabulary (`None`: full head).
    pub fn compact_vocab_rows(&self) -> Option<usize> {
        self.compact.as_ref().map(|c| {
            low_ir::q38_mtp_compact_total_rows_1117_ir(c.n as u64, c.pending.len() as u64) as usize
        })
    }

    /// Rewinds to `pos` (`<= position()`): later KV rows are simply rewritten.
    pub fn rewind(&mut self, pos: usize) {
        self.pos = low_ir::q38_mtp_rewind_pos_1117_ir(self.pos as u64, pos as u64) as usize;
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
        let grid = (low_ir::q38_mtp_q4_grid_x_1117_ir(m.rows as u64) as u32, 1);
        match low_ir::q38_mtp_q4_dispatch_kind_1117_ir(m.cols as u64) {
            0 => self.launch(
                s,
                self.fns.q4_2560,
                grid,
                256,
                &mut kargs![w, sc, bi, px, py, rows, md],
                "q38_q4_gemv_2560",
            ),
            1 => self.launch(
                s,
                self.fns.q4_10k,
                grid,
                256,
                &mut kargs![w, sc, bi, px, py, rows, md],
                "q38_q4_gemv_10k",
            ),
            _ => self.launch(
                s,
                self.fns.q4,
                grid,
                256,
                &mut kargs![w, sc, bi, px, py, rows, cols, md],
                "q38_q4_gemv",
            ),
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
        let grid_di = low_ir::q38_mtp_hc_pre_grid_di_1117_ir(has_inj == 1) as u32;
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

    /// Shrinks the wide prompt warm-up scratch (`~19.5 MiB`) down to a compact `9`-row decode
    /// verify-extend scratch (`~2.6 MiB`, #413) so accepted multi-token verify windows (`2..=9`
    /// rows) batch `step_kv_only` in a single Tensor Core pass instead of up to `9` serial GEMVs.
    pub fn release_warm_scratch(&mut self) -> Result<(), String> {
        if let Some(cur) = &self.rows_scratch {
            if low_ir::q38_mtp_warm_should_shrink_1117_ir(cur.cap_rows as u64) {
                self.ctx.sync_compute()?;
                self.rows_scratch = None;
                self.rows_scratch = RowScratch::alloc_rows(&self.ctx, Q38_MAX_VERIFY_BATCH).ok();
            }
        } else if self.fns.rows.is_some() {
            self.rows_scratch = RowScratch::alloc_rows(&self.ctx, Q38_MAX_VERIFY_BATCH).ok();
        }
        Ok(())
    }

    /// Batched [`Self::step_kv_only`] for prompt warm-up (#306): writes the drafter's KV rows
    /// for `toks[r]` at positions `position() + r`, with the target's post-Layer-47 HC rows
    /// `hc_rows[r]` (`[toks.len(), 4, 2560]` contiguous), in launches of up to `64` rows. Falls
    /// back to per-row steps when the cubins predate it, the embedding is Q8, or its scratch
    /// does not fit. Drafts only steer speed; the target's verify decides every token.
    /// Pre-allocate batched warm-up scratch (`<= 19.5 MiB`) before wide prefill workspace
    /// allocation so `step_kv_only_rows` never falls back to token-by-token serial warm-up.
    pub fn reserve_warm_scratch(&mut self) {
        let needs_wide = low_ir::q38_mtp_warm_needs_wide_1117_ir(
            self.rows_scratch.is_some(),
            self.rows_scratch.as_ref().map_or(0, |s| s.cap_rows as u64),
        );
        if needs_wide && self.fns.rows.is_some() {
            let _ = self.ctx.sync_compute();
            self.rows_scratch = None;
            if let Ok(b) = RowScratch::alloc(&self.ctx) {
                self.rows_scratch = Some(b);
            }
        }
    }

    pub fn step_kv_only_rows(
        &mut self,
        hc_rows: CUdeviceptr,
        toks: &[u32],
        embed: Q4Ref,
        lm_head: Q4Ref,
    ) -> Result<(), String> {
        self.step_kv_only_rows_impl(None, hc_rows, toks, embed, lm_head)
    }

    pub fn step_kv_only_rows_with_fast_path(
        &mut self,
        eng: &dyn MtpKvFastPath,
        hc_rows: CUdeviceptr,
        toks: &[u32],
        embed: Q4Ref,
        lm_head: Q4Ref,
    ) -> Result<(), String> {
        self.step_kv_only_rows_impl(Some(eng), hc_rows, toks, embed, lm_head)
    }

    fn step_kv_only_rows_impl(
        &mut self,
        eng: Option<&dyn MtpKvFastPath>,
        hc_rows: CUdeviceptr,
        toks: &[u32],
        embed: Q4Ref,
        lm_head: Q4Ref,
    ) -> Result<(), String> {
        let per_row = |me: &mut Self| -> Result<(), String> {
            for (r, &t) in toks.iter().enumerate() {
                me.step_kv_only(hc_rows + (r * Q38_HC_D * 4) as u64, t, embed, lm_head)?;
            }
            Ok(())
        };
        let Some(f) = self.fns.rows.filter(|_| {
            low_ir::q38_mtp_warm_rows_eligible_1117_ir(
                true,
                embed.bi,
                self.fns.embed_q8.is_some(),
                toks.len() as u64,
            )
        }) else {
            if self.pos == 0 && std::env::var("LEANSONIC_Q38_SPEC_DEBUG").as_deref() == Ok("1") {
                eprintln!(
                    "[spec] mtp warm fallback: rows_fns={} embed_bi={} embed_q8={}",
                    self.fns.rows.is_some(),
                    embed.bi,
                    self.fns.embed_q8.is_some()
                );
            }
            return per_row(self);
        };
        self.ensure_kv_capacity(self.pos + toks.len())?;
        if self.rows_scratch.is_none() {
            match RowScratch::alloc(&self.ctx) {
                Ok(b) => self.rows_scratch = Some(b),
                Err(_) => return per_row(self),
            }
        }
        let step_rows = self.rows_scratch.as_ref().unwrap().cap_rows;
        self.ctx.bind_current()?;
        let s = self.ctx.compute_stream;
        for (c, chunk) in toks.chunks(step_rows).enumerate() {
            let hc_in = hc_rows + (c * step_rows * Q38_HC_D * 4) as u64;
            self.kv_rows_chunk(s, f, eng, hc_in, chunk, embed)?;
        }
        Ok(())
    }

    fn kv_rows_chunk(
        &mut self,
        s: CUstream,
        f: RowFns,
        eng: Option<&dyn MtpKvFastPath>,
        hc_in: CUdeviceptr,
        toks: &[u32],
        embed: Q4Ref,
    ) -> Result<(), String> {
        if let Some(c) = self.compact.as_mut() {
            for &t in toks
                .iter()
                .take(crate::generated_spec::Q38_MTP_WARM_ROWS_SSOT)
            {
                c.note(t);
            }
        }
        let n = toks.len();
        let rows = n as u32;
        let pos = self.pos as i32;
        {
            let b = self.rows_scratch.as_mut().expect("warm-up scratch");
            if low_ir::q38_mtp_pinned_needs_wrap_1117_ir(
                b.tok_pinned_off as u64,
                n as u64,
                b.tok_pinned_cap as u64,
                b.pos_pinned_off as u64,
                b.pos_pinned_cap as u64,
            ) {
                self.ctx.sync_compute()?;
                b.tok_pinned_off = 0;
                b.pos_pinned_off = 0;
            }
            let tok_off = b.tok_pinned_off;
            let pos_off = b.pos_pinned_off;
            b.tok_pinned_off += n;
            b.pos_pinned_off += 1;
            unsafe {
                let tok_dst = (b.tok_pinned.host_ptr as *mut i32).add(tok_off);
                for (i, &t) in toks
                    .iter()
                    .take(crate::generated_spec::Q38_MTP_WARM_ROWS_SSOT)
                    .enumerate()
                {
                    *tok_dst.add(i) = t as i32;
                }
                let pos_dst = (b.pos_pinned.host_ptr as *mut i32).add(pos_off);
                *pos_dst = pos;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(b.tok.ptr, tok_dst.cast(), n * 4, s),
                    "HtoD(mtp warm toks)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(self.d_pos.ptr, pos_dst.cast(), 4, s),
                    "HtoD(mtp warm pos)",
                )?;
            }
        }
        let b = self.rows_scratch.as_ref().expect("warm-up scratch");
        let gemm = |me: &Self, m: Q4Ref, x: CUdeviceptr, y: CUdeviceptr, bc: usize| {
            if let Some(e) = eng {
                if e.try_project_f32_wide(
                    s,
                    (m.w, m.sc, m.bi),
                    x,
                    y,
                    m.rows as usize,
                    m.cols as usize,
                    bc,
                )? {
                    return Ok(());
                }
            }
            let (mut w, mut sc, mut bi, mut px, mut py) = (m.w, m.sc, m.bi, x, y);
            let (mut r, mut cl, mut bcount, mut md) = (m.rows, m.cols, bc as i32, 0i32);
            if let Some(f_tc) = f
                .gemm_tc
                .filter(|_| low_ir::q38_mtp_gemm_tc_eligible_1366_ir(bc as u64, m.cols as u64))
            {
                return me.launch(
                    s,
                    f_tc,
                    ((m.rows as u32).div_ceil(32), (bc as u32).div_ceil(16)),
                    256,
                    &mut kargs![w, sc, bi, px, py, r, cl, bcount, md],
                    "q38_q4_gemm_b8_tc_bf16(mtp warm)",
                );
            }
            me.launch(
                s,
                f.gemm,
                ((m.rows as u32).div_ceil(32), (bc as u32).div_ceil(9)),
                512,
                &mut kargs![w, sc, bi, px, py, r, cl, bcount, md],
                "q38_q4_gemm_b8(mtp warm)",
            )
        };
        // Input fusion: `fc_embedding(norm(embed(tok))) + fc_hidden(norm(hc))` per stream.
        let (mut ew, mut esc, mut ebi, mut ptok, mut pehc) =
            (embed.w, embed.sc, embed.bi, b.tok.ptr, b.ehc.ptr);
        let embed_fn = if low_ir::q38_mtp_embed_is_q8_1366_ir(embed.bi) {
            self.fns.embed_q8.expect("checked in step_kv_only_rows")
        } else {
            f.embed
        };
        self.launch(
            s,
            embed_fn,
            (10, rows),
            256,
            &mut kargs![ew, esc, ebi, ptok, pehc],
            "q38_embed_init_hc4_batch(mtp warm)",
        )?;
        let (mut x, mut w, mut nn, mut st, mut out) = (
            b.ehc.ptr,
            self.norm_emb.ptr,
            Q38_D as i32,
            Q38_HC_D as i32,
            b.e.ptr,
        );
        self.launch(
            s,
            f.rmsnorm,
            (1, rows),
            256,
            &mut kargs![x, w, nn, st, out],
            "q38_mtp_rmsnorm_rows(emb)",
        )?;
        gemm(self, self.fc_emb.r(), b.e.ptr, b.eproj.ptr, n)?;
        let (mut x, mut w, mut nn, mut st, mut out) = (
            hc_in,
            self.norm_hid.ptr,
            Q38_HC_D as i32,
            Q38_HC_D as i32,
            b.h.ptr,
        );
        self.launch(
            s,
            f.rmsnorm,
            (1, rows),
            256,
            &mut kargs![x, w, nn, st, out],
            "q38_mtp_rmsnorm_rows(hid)",
        )?;
        // `[n, 4, 2560]` as `4 n` rows of `2560`.
        gemm(self, self.fc_hid.r(), b.h.ptr, b.hc.ptr, 4 * n)?;
        let (mut hc, mut e) = (b.hc.ptr, b.eproj.ptr);
        self.launch(
            s,
            f.add_bcast4,
            (40, rows),
            256,
            &mut kargs![hc, e],
            "q38_mtp_add_bcast4_rows",
        )?;
        // Attention HC mixer, as the target's batched verify path.
        let hcp = &self.attn_hc;
        let (mut hin, mut gam, mut nrm) = (b.hc.ptr, hcp.norm.ptr, b.normed.ptr);
        self.launch(
            s,
            f.hc_norm4,
            (4, rows),
            256,
            &mut kargs![hin, gam, nrm],
            "q38_hc_norm4_batch(mtp warm)",
        )?;
        let used_wide_hc = if let Some(e) = eng {
            e.try_mtp_hc_wide(
                s,
                (hcp.down.w.ptr, hcp.down.sc.ptr, hcp.down.bi.ptr),
                (hcp.up.w.ptr, hcp.up.sc.ptr, hcp.up.bi.ptr),
                b.normed.ptr,
                b.low.ptr,
                b.mixed.ptr,
                n,
            )?
        } else {
            false
        };
        if !used_wide_hc {
            let (mut dw, mut dsc, mut dbi) = (hcp.down.w.ptr, hcp.down.sc.ptr, hcp.down.bi.ptr);
            let (mut iw, mut isc, mut ibi, mut has_inj) = if let Some(inj) = &hcp.inject {
                (inj.w.ptr, inj.sc.ptr, inj.bi.ptr, 1i32)
            } else {
                (0u64, 0u64, 0u64, 0i32)
            };
            let (mut low, mut inj4, mut bc) = (b.low.ptr, b.inj4.ptr, n as i32);
            let hc_cols = low_ir::q38_mtp_hc_grid_cols_1366_ir(has_inj as u64) as u32;
            if let Some(f_b9) = f.hc_down_b9 {
                self.launch(
                    s,
                    f_b9,
                    (hc_cols, rows.div_ceil(5)),
                    256,
                    &mut kargs![dw, dsc, dbi, iw, isc, ibi, nrm, low, inj4, bc, has_inj],
                    "q38_hc_down_inj_10k_b9(mtp warm)",
                )?;
            } else {
                self.launch(
                    s,
                    f.hc_down_b4,
                    (hc_cols, rows.div_ceil(4)),
                    256,
                    &mut kargs![dw, dsc, dbi, iw, isc, ibi, nrm, low, inj4, bc, has_inj],
                    "q38_hc_down_inj_10k_b4(mtp warm)",
                )?;
            }
            let (mut uw, mut usc, mut ubi, mut mixed) =
                (hcp.up.w.ptr, hcp.up.sc.ptr, hcp.up.bi.ptr, b.mixed.ptr);
            if let Some(f_up9) = f.hc_up_b9 {
                self.launch(
                    s,
                    f_up9,
                    (320, rows.div_ceil(9)),
                    256,
                    &mut kargs![uw, usc, ubi, low, nrm, mixed, bc],
                    "q38_hc_up_mix4_b9(mtp warm)",
                )?;
            } else {
                self.launch(
                    s,
                    f.hc_up_b8,
                    (320, rows.div_ceil(8)),
                    256,
                    &mut kargs![uw, usc, ubi, low, nrm, mixed, bc],
                    "q38_hc_up_mix4_b8(mtp warm)",
                )?;
            }
        }
        gemm(self, self.qkv_idx.r(), b.mixed.ptr, b.proj.ptr, n)?;
        let (mut qp, mut qn, mut kn, mut iqn, mut invf, mut pp) = (
            b.proj.ptr,
            self.q_norm.ptr,
            self.k_norm.ptr,
            self.iq_norm.ptr,
            self.inv_freq32.ptr,
            self.d_pos.ptr,
        );
        let (mut qr, mut qg, mut kc, mut vc, mut iq, mut irk) = (
            b.qrot.ptr,
            b.qgate.ptr,
            self.k_cache.ptr,
            self.v_cache.ptr,
            b.iq.ptr,
            self.idx_raw_k.ptr,
        );
        self.launch(
            s,
            f.qsa_prep,
            (31, rows),
            256,
            &mut kargs![qp, qn, kn, iqn, invf, pp, qr, qg, kc, vc, iq, irk],
            "q38_qsa_prep_batch(mtp warm)",
        )?;
        let (mut ikn, mut ibk) = (self.ik_norm.ptr, self.idx_block_k.ptr);
        self.launch(
            s,
            f.qsa_blocks,
            (rows, 1),
            128,
            &mut kargs![irk, ikn, invf, pp, ibk],
            "q38_qsa_build_blocks_batch(mtp warm)",
        )?;
        self.pos += n;
        Ok(())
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
        self.ensure_kv_capacity(self.pos + 1)?;
        self.ctx.bind_current()?;
        let s = self.ctx.compute_stream;
        let tok = next_tok as i32;
        let pos = self.pos as i32;
        if let Some(c) = self.compact.as_mut() {
            c.note(next_tok);
        }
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
            if low_ir::q38_mtp_embed_is_q8_1366_ir(embed.bi) {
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
        if let Some(f_tc) = self.fns.q4_tc_bf16 {
            let fc = self.fc_hid.r();
            let (mut w, mut sc, mut bi, mut px, mut py) =
                (fc.w, fc.sc, fc.bi, self.d_h.ptr, self.d_hc.ptr);
            let (mut r, mut cl, mut bc, mut md) = (fc.rows, fc.cols, Q38_HC as i32, 0i32);
            self.launch(
                s,
                f_tc,
                ((fc.rows as u32).div_ceil(32), 1),
                256,
                &mut kargs![w, sc, bi, px, py, r, cl, bc, md],
                "q38_q4_gemm_b8_tc_bf16(mtp fc_hid)",
            )?;
        } else {
            for st in 0..crate::generated_spec::Q38_HC_SSOT {
                let off = (st * Q38_D * 4) as u64;
                self.q4(
                    s,
                    self.fc_hid.r(),
                    self.d_h.ptr + off,
                    self.d_hc.ptr + off,
                    0,
                )?;
            }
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
        if let (Some(qf), Some(qs)) = (self.fns.qsa_fast, self.qsa_fast_scratch.as_ref()) {
            let (mut sc_buf, mut sel_buf) = (self.d_scores.ptr, qs.sel_blocks.ptr);
            let mut zero_stride: i32 = 0;
            if low_ir::q38_mtp_qsa_use_sparse_1366_ir(self.pos as u64) {
                self.launch(
                    s,
                    qf.score_graph,
                    (110, 1),
                    256,
                    &mut kargs![iq, ibk, pp, zero_stride, sc_buf],
                    "q38_qsa_score_blocks_graph(mtp)",
                )?;
            }
            self.launch(
                s,
                qf.select_compact,
                (1, 1),
                256,
                &mut kargs![sc_buf, pp, sel_buf],
                "q38_qsa_select_top512_compact(mtp)",
            )?;
            let (mut pm, mut pl, mut po, mut ao) = (
                qs.part_m.ptr,
                qs.part_l.ptr,
                qs.part_o.ptr,
                self.d_attn_out.ptr,
            );
            let (mut ks_p, mut vs_p, mut is_i8) = (0u64, 0u64, 0i32);
            self.launch(
                s,
                qf.attn_split_i8,
                (2, MTP_QSA_SPLITS as u32),
                128,
                &mut kargs![qr, kc, ks_p, vc, vs_p, sel_buf, pp, is_i8, pm, pl, po],
                "q38_qsa_attn_split_i8(mtp)",
            )?;
            self.launch(
                s,
                qf.attn_reduce,
                (24, 1),
                256,
                &mut kargs![pm, pl, po, qg, ao],
                "q38_qsa_attn_reduce(mtp)",
            )?;
        } else {
            let n_blocks = ((self.pos + 1) / 4) as i32;
            let use_sparse = low_ir::q38_mtp_qsa_use_sparse_1366_ir(self.pos as u64);
            let mut use_mask: i32 = i32::from(use_sparse);
            if low_ir::q38_mtp_qsa_use_sparse_1366_ir(self.pos as u64) {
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
        }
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
            if let Some(c) = self.expert_cache.as_mut() {
                c.wait_copies(&self.ctx, s)?;
            }
            if let Some(c) = &self.expert_cache {
                // Record-table mode: `lo == hi == null`, `w` = the projection's pointer table.
                let t = c.table.ptr;
                (gw, glo, ghi) = (t, 0, 0);
                (uw, ulo, uhi) = (t + MTP_TABLE_BYTES as u64, 0, 0);
                (dw, dlo, dhi) = (t + 2 * MTP_TABLE_BYTES as u64, 0, 0);
            }
            self.launch(
                s,
                self.fns.moe_up_z24,
                (80, 11),
                256,
                &mut kargs![gw, glo, ghi, uw, ulo, uhi, up_m1, shw, shs, shb, mx, ids, wts, act],
                "q38_moe_up_swiglu11_z24",
            )?;
            self.launch(
                s,
                self.fns.moe_down_z24,
                (320, 1),
                128,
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
        if let (Some((gemv_rows, argmax_rows)), true) = (
            self.fns.compact,
            low_ir::q38_mtp_compact_active_1366_ir(true, lm_head.bi),
        ) {
            if let Some(c) = self.compact.as_mut() {
                let fallback = c.fallback;
                c.flush(&self.ctx, s)?;
                let (mut w, mut sc, mut bi, mut x) =
                    (lm_head.w, lm_head.sc, lm_head.bi, self.d_mixed.ptr);
                let (mut ids, mut nr, mut y) = (c.ids.ptr, c.n as i32, c.logits.ptr);
                let grid = (c.n as u32).div_ceil(8);
                let (mut ot, mut oc, mut pp2) =
                    (self.d_out_tok.ptr, self.d_out_tok.ptr + 4, self.d_pos.ptr);
                self.launch(
                    s,
                    gemv_rows,
                    (grid, 1),
                    256,
                    &mut kargs![w, sc, bi, x, ids, nr, y],
                    "q38_mtp_q4_gemv_rows",
                )?;
                self.launch(
                    s,
                    argmax_rows,
                    (1, 1),
                    1024,
                    &mut kargs![y, ids, nr, ot, oc, pp2],
                    "q38_mtp_argmax_conf_rows",
                )?;
                let draft = self.finish_draft(true)?;
                // An unsure compact draft may belong outside the compact vocabulary: redo the
                // head over the full vocabulary (same position).
                if low_ir::q38_mtp_compact_accept_draft_1117_ir(
                    self.last_conf.is_nan(),
                    self.last_conf >= fallback,
                ) {
                    return Ok(draft);
                }
                // `step_impl` re-uploads `d_pos` every step, so only the host position rewinds.
                self.pos -= 1;
                self.compact_fallbacks += 1;
            }
        }
        if low_ir::q38_mtp_embed_is_q8_1366_ir(lm_head.bi) {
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
        // `d_out_tok` (16 B): `[draft id (i32), top-1 probability (f32)]`.
        let mut oc = self.d_out_tok.ptr + 4;
        if let Some(f) = self.fns.argmax_conf {
            self.launch(
                s,
                f,
                (1, 1),
                1024,
                &mut kargs![lg, ot, oc, pp2],
                "q38_mtp_argmax_conf",
            )?;
        } else {
            self.launch(
                s,
                self.fns.argmax,
                (1, 1),
                1024,
                &mut kargs![lg, ot, pp2],
                "q38_argmax_fast",
            )?;
        }
        self.finish_draft(self.fns.argmax_conf.is_some())
    }

    /// Reads back `[draft id, top-1 probability]` from `d_out_tok` and advances the position.
    fn finish_draft(&mut self, has_conf: bool) -> Result<u32, String> {
        self.ctx.sync_compute()?;
        let mut out = [0u8; 8];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(out.as_mut_ptr().cast(), self.d_out_tok.ptr, 8),
                "DtoH(mtp draft)",
            )?;
        }
        let draft = i32::from_le_bytes([out[0], out[1], out[2], out[3]]);
        self.last_conf = if has_conf {
            f32::from_le_bytes([out[4], out[5], out[6], out[7]])
        } else {
            f32::NAN
        };
        self.pos += 1;
        if self
            .expert_cache
            .as_ref()
            .is_some_and(|c| low_ir::q38_mtp_has_slots_1117_ir(c.n_slots as u64))
        {
            let mut ids = [0i32; Q38_TOP_K];
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        ids.as_mut_ptr().cast(),
                        self.d_sel_ids.ptr,
                        Q38_TOP_K * 4,
                    ),
                    "DtoH(mtp expert ids)",
                )?;
            }
            let ctx = Arc::clone(&self.ctx);
            self.expert_cache.as_mut().unwrap().observe(&ctx, &ids)?;
        }
        Ok(draft as u32)
    }

    /// Synchronizes the drafter's compute stream without reading back logits (`#1569`).
    #[inline]
    pub fn sync_compute(&self) -> Result<(), String> {
        self.ctx.sync_compute()
    }

    /// The drafter's last logits (`[vocab]`), for checks against a reference.
    pub fn read_logits(&self) -> Result<Vec<f32>, String> {
        self.ctx.sync_compute()?;
        let mut v = vec![0.0f32; Q38_VOCAB];
        self.d_logits.copy_to_host_f32(&mut v)?;
        Ok(v)
    }
}
