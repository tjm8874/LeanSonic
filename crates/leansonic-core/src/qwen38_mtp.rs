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
    check_cu, CUdeviceptr, CUevent, CUfunction, CUmodule, CUstream, CudaContextHandle, DeviceBuf,
    PinnedHostBuf, CU_STREAM_NON_BLOCKING,
};
use crate::generated_low_ir as low_ir;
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
const DEFAULT_EXPERT_CACHE_MIB: usize =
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
pub(crate) static DRAFT_VOCAB_RANKING: &[u8] = include_bytes!("../data/qwen38_draft_vocab_32k.bin");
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
                &include_str!("../../../kernels/include/leansonic_verified.cuh")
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
    kv_cap: usize,
    pos: usize,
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
        let mut mtp = Self::load(
            eng.cuda_ctx(),
            eng.sharded_safetensors(),
            eng.max_ctx,
            eng.zero_centered_norms(),
            128 << 20,
        )?;
        // Hot-expert VRAM cache for a pinned MoE slab (#306): `LEANSONIC_Q38_MTP_CACHE_MIB`.
        // When unset, leave >= 292 MiB free so all 36 GDN speculative verify checkpoints
        // (`~205 MiB` + `16 MiB` VerifyCkptSlab reserve) and `batch_bufs` (`~40 MiB`) stay 100% in VRAM.
        let cache_mib: usize = match std::env::var("LEANSONIC_Q38_MTP_CACHE_MIB")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            Some(explicit) => explicit,
            None => eng
                .cuda_ctx()
                .mem_info()
                .map(|(free, _)| {
                    (free.saturating_sub(292 << 20) >> 20).min(DEFAULT_EXPERT_CACHE_MIB)
                })
                .unwrap_or(DEFAULT_EXPERT_CACHE_MIB),
        };
        mtp.enable_expert_cache(cache_mib << 20)?;
        eprintln!(
            "[Qwen38MtpDrafter] Loaded 1-layer QSA+MoE MTP drafter (z24={}, moe_in_vram={}, expert cache {} slots)",
            mtp.z24_bases.is_some(),
            mtp.moe_in_vram,
            mtp.expert_cache_stats().map_or(0, |c| c.2)
        );
        mtp.set_compact_vocab_from_env()?;
        if let Some(n) = mtp.compact_vocab_rows() {
            eprintln!("[Qwen38MtpDrafter] compact draft vocabulary: {n} rows");
        }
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
        let q38_src = crate::qwen38_gpu::prefill::inline_cuda(include_str!(
            "../../../kernels/qwen38_sm120.cu"
        ));
        let q38 = load_module(
            ctx,
            "LEANSONIC_QWEN38_CUBIN_PATH",
            "qwen38_sm120a.cubin",
            &q38_src,
        )?;
        let mtp = load_module(
            ctx,
            "LEANSONIC_QWEN38_MTP_CUBIN_PATH",
            "qwen38_mtp_sm120a.cubin",
            include_str!("../../../kernels/qwen38_mtp_sm120.cu"),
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
        use crate::qwen38_gpu::Q38_MAX_VERIFY_BATCH;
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

    pub(crate) fn step_kv_only_rows_with_engine(
        &mut self,
        eng: &crate::qwen38_gpu::Qwen38GpuEngine,
        hc_rows: CUdeviceptr,
        toks: &[u32],
        embed: Q4Ref,
        lm_head: Q4Ref,
    ) -> Result<(), String> {
        self.step_kv_only_rows_impl(Some(eng), hc_rows, toks, embed, lm_head)
    }

    fn step_kv_only_rows_impl(
        &mut self,
        eng: Option<&crate::qwen38_gpu::Qwen38GpuEngine>,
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
        eng: Option<&crate::qwen38_gpu::Qwen38GpuEngine>,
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
    /// `verify_by_width[b - 1]`: `(cycles, total ms)` of `forward_verify_tokens` with `b` rows.
    pub verify_by_width: [(usize, f64); 8],
    /// Drafter time inside cycles (chained MTP steps), and draft-extend time after verify (ms).
    pub draft_ms: f64,
    pub extend_ms: f64,
}

impl SpecStats {
    pub(crate) fn record_verify(&mut self, b: usize, ms: f64) {
        let e =
            &mut self.verify_by_width[low_ir::q38_mtp_verify_bucket_idx_1117_ir(b as u64) as usize];
        e.0 += 1;
        e.1 += ms;
    }

    /// `B:cycles@mean_ms` for every verify width used, e.g. `2:120@7.8 4:30@12.4`.
    pub fn verify_summary(&self) -> String {
        self.verify_by_width
            .iter()
            .enumerate()
            .filter(|(_, e)| low_ir::q38_mtp_verify_bucket_active_1117_ir(e.0 as u64))
            .map(|(i, e)| format!("{}:{}@{:.1}", i + 1, e.0, e.1 / e.0 as f64))
            .collect::<Vec<_>>()
            .join(" ")
    }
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

/// Reserves VRAM verify checkpoints for up to `k_max` drafts per cycle after a speculative
/// prompt (#306) and returns the depth they support in VRAM.
///
/// The checkpoints fall back to mapped host memory when VRAM is short, which slows every
/// verify (`B = 2`: `9.9 -> 12.2 ms` on RTX PRO 5000), and they compete for VRAM with the wide
/// prompt workspace (#302): reserved before the prompt they left it `256` rows instead of
/// `1024` (`2048`-token prompt: `1270` vs `1900` tok/s). So [`spec_prefill_prompt`] frees them
/// and its workspace, and this runs between the prompt and decode (freeing the workspace too,
/// if a caller still holds it). With `adaptive` (`--spec auto`) the depth shrinks to `3, 2, 1`
/// until the rows fit in VRAM; fixed-depth callers keep `k_max` even in host memory.
pub fn spec_reserve_verify(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    k_max: usize,
    adaptive: bool,
) -> Result<usize, String> {
    // `VerifyCkptSlab` keeps 16 MiB free per slab; keep >= 32 MiB headroom overall.
    const MARGIN: usize = crate::generated_spec::Q38_MTP_SPEC_RESERVE_MARGIN_SSOT;
    let k_max = low_ir::q38_mtp_spec_clamp_k_1117_ir(k_max as u64) as usize;
    // `LEANSONIC_Q38_SPEC_RESERVE=any`: keep `k_max` even when its rows only fit in host memory.
    let adaptive = adaptive && std::env::var("LEANSONIC_Q38_SPEC_RESERVE").as_deref() != Ok("any");
    if low_ir::q38_mtp_reserve_already_ok_1117_ir(
        eng.reserved_verify_rows() as u64,
        k_max as u64,
        eng.verify_rows_in_vram(),
    ) {
        return Ok(k_max);
    }
    let debug = std::env::var("LEANSONIC_Q38_SPEC_DEBUG").as_deref() == Ok("1");
    let row = eng.verify_row_bytes();
    eng.release_verify_rows()?;
    let free =
        |eng: &crate::qwen38_gpu::Qwen38GpuEngine| eng.cuda_ctx().mem_info().map_or(0, |(f, _)| f);
    let mut depths = Vec::new();
    if low_ir::q38_spec_reserve_adaptive_wide_1366_ir(adaptive, k_max as u64) {
        let suffix_cap = crate::qwen38_gpu::Q38_MAX_VERIFY_BATCH - 1;
        if low_ir::q4_mtp_commit_has_more_1366_ir(k_max as u64, suffix_cap as u64) {
            depths.push(suffix_cap);
        }
    }
    depths.push(k_max);
    if adaptive {
        depths.extend([8, 3, 2, 1].into_iter().filter(|&k| k < k_max));
    }
    for &k in &depths {
        if !low_ir::q38_mtp_reserve_fits_vram_1117_ir(
            free(eng) as u64,
            k as u64,
            row as u64,
            MARGIN as u64,
        ) {
            eng.release_prefill_workspace()?;
        }
        if low_ir::q38_mtp_reserve_fits_vram_1117_ir(
            free(eng) as u64,
            k as u64,
            row as u64,
            MARGIN as u64,
        ) && eng.reserve_verify_rows(k)?
        {
            if debug {
                eprintln!(
                    "[spec] verify checkpoints for K={k} in VRAM ({} MiB free after)",
                    free(eng) >> 20
                );
            }
            return Ok(k);
        }
        eng.release_verify_rows()?;
    }
    // Nothing fits in VRAM: mapped host memory (as before #306), one row for `auto`.
    let k = low_ir::q38_mtp_reserve_fallback_k_1117_ir(adaptive, k_max as u64) as usize;
    eng.reserve_verify_rows(k)?;
    if debug {
        eprintln!("[spec] verify checkpoints for K={k} in host-mapped memory");
    }
    Ok(k)
}

/// Runs the prompt through the target in the same chunks as [`crate::qwen38_gpu::Qwen38GpuEngine::prefill_tokens`]
/// (wide Tensor Core chunks of up to `1024` rows, #302/#306), warming the MTP KV cache from each
/// chunk's post-Layer-47 HC rows, and returns `(first_tok, first_draft, prefill_ms)`.
/// Also populates `eng.read_last_logits()` from the final prompt token.
pub fn spec_prefill_prompt(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    refs: (Q4Ref, Q4Ref),
    prompt: &[u32],
    need_initial_draft: bool,
) -> Result<(u32, u32, f64), String> {
    spec_prefill_prompt_with_early_token(eng, mtp, refs, prompt, need_initial_draft, |_| {})
}

/// Issue #442 Track 1: Early Prefill Token #1 Sink Push.
///
/// Identical to [`spec_prefill_prompt`] (`0-ULP`), except `on_early_token(first_tok)` is invoked
/// immediately once the final target prefill chunk yields Token #1 — **before** MTP KV warm-up,
/// initial draft generation, final compute sync, and verify reservation — cutting streaming TTFT.
pub fn spec_prefill_prompt_with_early_token(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    (embed, lm_head): (Q4Ref, Q4Ref),
    prompt: &[u32],
    need_initial_draft: bool,
    mut on_early_token: impl FnMut(u32),
) -> Result<(u32, u32, f64), String> {
    if !low_ir::df2_nonzero_len_1153_ir(prompt.len() as u64) {
        return Err("spec_prefill_prompt requires at least 1 token".into());
    }
    if !eng.supports_batched_verify() {
        return Err("speculative decode requires Z24 batched verify engine".into());
    }
    // The prompt workspace takes the VRAM first (wide chunks), the verify checkpoints get it
    // back afterwards (`spec_reserve_verify`): both are freed when not in use.
    eng.release_verify_rows()?;
    mtp.ensure_kv_capacity(mtp.position() + prompt.len())?;
    mtp.reserve_warm_scratch();
    let width = eng.mtp_prefill_width(prompt.len())?;
    let num_chunks = prompt.len().div_ceil(width);
    if std::env::var("LEANSONIC_Q38_SPEC_DEBUG").as_deref() == Ok("1") {
        eprintln!(
            "[spec] prefill {} tokens in {num_chunks} chunk(s) of {width} rows ({} MiB free)",
            prompt.len(),
            eng.cuda_ctx().mem_info().map_or(0, |(f, _)| f >> 20)
        );
    }
    let serial_warm = std::env::var("LEANSONIC_Q38_MTP_WARM").as_deref() == Ok("serial");
    let t0 = std::time::Instant::now();
    let mut cur = 0u32;
    let mut draft = 0u32;
    for (c, chunk) in prompt.chunks(width).enumerate() {
        let is_last = c + 1 == num_chunks;
        let last_out = eng.prefill_chunk_for_mtp(chunk, is_last)?;
        if is_last {
            cur = last_out.expect("last chunk returns first greedy token");
            // Issue #442 Track 1: Push Token #1 to the streaming sink immediately before
            // MTP KV warm-up and initial draft generation!
            on_early_token(cur);
        }
        let row = |eng: &crate::qwen38_gpu::Qwen38GpuEngine, r: usize| {
            eng.mtp_prefill_hc_row_ptr(chunk.len(), r)
                .ok_or_else(|| "speculative prefill lost its HC rows".to_string())
        };
        // Rows whose next prompt token is known only write the drafter's KV (batched, #306);
        // the prompt's last row also drafts the first token.
        let start = c * width;
        let kv_rows = low_ir::q38_mtp_prefill_kv_rows_1117_ir(chunk.len() as u64, is_last) as usize;
        if low_ir::df2_nonzero_len_1153_ir(kv_rows as u64) {
            let next = &prompt[start + 1..start + 1 + kv_rows];
            if serial_warm {
                for (r, &t) in next.iter().enumerate() {
                    mtp.step_kv_only(row(eng, r)?, t, embed, lm_head)?;
                }
            } else {
                mtp.step_kv_only_rows_with_engine(eng, row(eng, 0)?, next, embed, lm_head)?;
            }
        }
        if is_last && need_initial_draft {
            draft = mtp.step(row(eng, chunk.len() - 1)?, cur, embed, lm_head)?;
        }
    }
    eng.cuda_ctx().sync_compute()?;
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    // Decode only needs the `B <= 8` verify buffers. Holding the wide prompt workspace while
    // decoding slowed every verify width on RTX PRO 5000 (`--spec auto` on the code prompt:
    // `B = 2` `12.0 -> 9.9 ms`, `150 -> 194 tok/s`, interleaved runs), and re-allocating it for
    // the next prompt did not show in the prefill time (`207 ms` either way).
    eng.release_prefill_workspace()?;
    mtp.release_warm_scratch()?;
    Ok((cur, draft, prefill_ms))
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
    if !low_ir::q38_mtp_spec_k_valid_1117_ir(k as u64) {
        return Err(format!("spec k must be 1..={}", Q38_MAX_VERIFY_BATCH - 1));
    }
    if !eng.supports_batched_verify() {
        return Err("speculative decode requires Z24 batched verify engine".into());
    }
    if !low_ir::q38_spec_can_run_1366_ir(max_new_tokens as u64, 0, stop_tokens.contains(&first_tok))
    {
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
        if !low_ir::q38_spec_can_run_1366_ir(
            max_new_tokens as u64,
            out.len() as u64,
            stop_tokens.contains(&tok),
        ) {
            return true;
        }
        out.push(tok);
        on_token(tok);
        out.len() >= max_new_tokens
    };

    while low_ir::q38_spec_can_run_1366_ir(
        max_new_tokens as u64,
        out.len() as u64,
        stop_tokens.contains(&cur),
    ) {
        if low_ir::q38_spec_is_final_tok_1366_ir(out.len() as u64, max_new_tokens as u64) {
            let _ = push_emit(&mut out, cur, &mut on_token);
            break;
        }
        stats.cycles += 1;
        let t_cycle = std::time::Instant::now();
        let q0 = mtp.position();
        seq.clear();
        seq.push(cur);
        seq.push(draft);
        let kk = k.min(max_new_tokens - out.len() - 1).max(1);
        for _ in 1..kk.min(crate::generated_spec::Q38_MAX_VERIFY_BATCH_SSOT) {
            let d = mtp.step(mtp.hc_out(), *seq.last().unwrap(), embed, lm_head)?;
            seq.push(d);
        }
        stats.drafted += seq.len() - 1;
        let t_verify = std::time::Instant::now();
        stats.draft_ms += (t_verify - t_cycle).as_secs_f64() * 1e3;
        let ver = eng.forward_verify_tokens(&seq)?;
        let t_extend = std::time::Instant::now();
        stats.record_verify(seq.len(), (t_extend - t_verify).as_secs_f64() * 1e3);
        let mut a = 0usize;
        while low_ir::q38_spec_accept_continues_1366_ir(
            a as u64,
            seq.len() as u64,
            a + 1 < seq.len() && ver[a] == seq[a + 1],
        ) {
            a += 1;
        }
        stats.accepted += a;
        if low_ir::q38_spec_hist_needs_grow_1366_ir(stats.accept_hist.len() as u64, a as u64) {
            stats.accept_hist.resize(a + 1, 0);
        }
        stats.accept_hist[a] += 1;

        let mut stopped = false;
        let mut commit_row = a;
        for (idx, &tok) in seq[..=a]
            .iter()
            .take(crate::generated_spec::Q38_MAX_VERIFY_BATCH_SSOT)
            .enumerate()
        {
            if push_emit(&mut out, tok, &mut on_token) {
                stopped = true;
                commit_row = idx.saturating_sub(1);
                break;
            }
        }
        let next = ver[a];
        if low_ir::q38_spec_commit_has_tail_1366_ir(commit_row as u64, seq.len() as u64) {
            stats.rollbacks += 1;
        }
        eng.commit_or_rollback_verify_row(commit_row)?;
        if stopped || stop_tokens.contains(&next) {
            break;
        }
        mtp.rewind(q0);
        match low_ir::q38_mtp_extend_mode_1117_ir(a as u64) {
            2 => {
                mtp.step_kv_only_rows_with_engine(eng, row(eng, 0)?, &seq[1..=a], embed, lm_head)?
            }
            1 => mtp.step_kv_only(row(eng, 0)?, seq[1], embed, lm_head)?,
            _ => {}
        }
        draft = mtp.step(row(eng, a)?, next, embed, lm_head)?;
        stats.extend_ms += t_extend.elapsed().as_secs_f64() * 1e3;
        cur = next;
    }
    Ok(out)
}

/// `--spec auto`: like [`spec_decode_tokens`], but each cycle's drafts are chosen online by the
/// [`DraftPolicy`](crate::qwen38_suffix_drafter::DraftPolicy) (#297 part C, #306):
///
/// * a pure suffix copy of up to 7 tokens when the context recurs strongly enough;
/// * otherwise MTP drafts added one at a time while the drafter's top-1 probability (its
///   confidence bucket's running hit rate) makes each extra draft pay, up to `k_max` (`<= 7`,
///   `W = 8`), followed by copied tokens that continue the drafted context (lookup chain).
///
/// `history` is the prompt; emitted tokens are appended as they are produced. The output equals
/// plain greedy decode for any choice, because the target's verify decides every token.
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
    use crate::qwen38_suffix_drafter::{suffix_tier, CycleDrafts, DraftPolicy, SuffixDrafter};
    if !low_ir::q38_mtp_spec_k_valid_1117_ir(k_max as u64) {
        return Err(format!("spec k must be 1..={}", Q38_MAX_VERIFY_BATCH - 1));
    }
    if !eng.supports_batched_verify() {
        return Err("speculative decode requires Z24 batched verify engine".into());
    }
    if !low_ir::q38_spec_can_run_1366_ir(max_new_tokens as u64, 0, stop_tokens.contains(&first_tok))
    {
        return Ok(Vec::new());
    }
    let row = |eng: &crate::qwen38_gpu::Qwen38GpuEngine, r: usize| {
        eng.hc_batch_row_ptr(r)
            .ok_or_else(|| "speculative decode needs the batched verify path (Z24)".to_string())
    };
    let mut suffix = SuffixDrafter::with_history(history);
    let mut policy = DraftPolicy::new(k_max);
    // Every verify stays within the checkpoint rows `spec_reserve_verify` placed (growing them
    // later re-allocates all rows, possibly into host memory), so `k_max` caps copied drafts too.
    let window =
        low_ir::q38_mtp_spec_window_1117_ir(k_max as u64, eng.reserved_verify_rows() as u64)
            as usize;
    let mut cur = first_tok;
    // The drafter's first draft for `cur` and its confidence (`None`: the next cycle is a pure
    // suffix copy, so the drafter only wrote its KV row).
    let mut first: Option<(u32, f32)> = Some((first_draft, mtp.last_conf()));
    let mut copy: Vec<u32> = Vec::new();
    let mut copy_tier = 0usize;
    let mut out = Vec::with_capacity(max_new_tokens + Q38_MAX_VERIFY_BATCH);
    let mut seq = Vec::with_capacity(Q38_MAX_VERIFY_BATCH);
    let push_emit = |out: &mut Vec<u32>, tok: u32, on_token: &mut dyn FnMut(u32)| -> bool {
        if !low_ir::q38_spec_can_run_1366_ir(
            max_new_tokens as u64,
            out.len() as u64,
            stop_tokens.contains(&tok),
        ) {
            return true;
        }
        out.push(tok);
        on_token(tok);
        out.len() >= max_new_tokens
    };
    // `cur` is known but not yet emitted; the suffix context includes it.
    suffix.push(cur);

    while low_ir::q38_spec_can_run_1366_ir(
        max_new_tokens as u64,
        out.len() as u64,
        stop_tokens.contains(&cur),
    ) {
        if low_ir::q38_spec_is_final_tok_1366_ir(out.len() as u64, max_new_tokens as u64) {
            let _ = push_emit(&mut out, cur, &mut on_token);
            break;
        }
        let t_cycle = std::time::Instant::now();
        stats.cycles += 1;
        let cap = (max_new_tokens - out.len() - 1).min(window);
        let q0 = mtp.position();
        seq.clear();
        seq.push(cur);
        let mut drafts = CycleDrafts::default();
        let mtp_led = first.is_some();
        if let Some((d1, c1)) = first {
            // MTP drafts, one at a time while each raises the expected rate.
            let (mut tokens, mut p_all) = (1.0f64, 1.0f64);
            let (mut d, mut c) = (d1, c1);
            loop {
                let k = drafts.mtp_confs.len() + 1;
                let p = policy.mtp_p(k - 1, c);
                if !low_ir::q38_spec_draft_within_cap_1366_ir(
                    drafts.mtp_confs.len() as u64,
                    cap as u64,
                ) || !policy.keep_mtp_draft(k, tokens, p_all * p)
                {
                    break;
                }
                p_all *= p;
                tokens += p_all;
                seq.push(d);
                drafts.mtp_confs.push(c);
                // Only pay for the next drafter step if a draft as confident as this one would
                // still be kept.
                if !low_ir::q38_spec_draft_within_cap_1366_ir(k as u64, cap as u64)
                    || !policy.keep_mtp_draft(k + 1, tokens, p_all * p)
                {
                    break;
                }
                d = mtp.step(mtp.hc_out(), d, embed, lm_head)?;
                c = mtp.last_conf();
            }
            // Lookup chain: copied tokens (or greedy pattern extrapolation `#1297`) that continue `.. cur, d1..dk`.
            let room = cap - drafts.mtp_confs.len();
            if low_ir::df2_nonzero_len_1153_ir(room as u64) {
                if let Some((prop, anchor_opt)) = suffix.propose_with_anchor_or_pattern(
                    &seq[1..],
                    room,
                    crate::qwen38_gpu::Q38_VOCAB,
                    true,
                    false,
                    max_new_tokens.saturating_sub(out.len()),
                ) {
                    let l = policy.chain_len(&prop, drafts.mtp_confs.len(), room, tokens, p_all);
                    if low_ir::df2_nonzero_len_1153_ir(l as u64) {
                        seq.extend_from_slice(&prop.tokens[..l]);
                        drafts.suffix = Some((suffix_tier(prop.match_len), l));
                        stats.suffix_drafted += l;
                        if let Some(anchor) = anchor_opt {
                            suffix.arm_cursor(anchor, prop.match_len);
                        }
                    }
                }
            }
        } else {
            copy.truncate(cap.max(1));
            seq.extend_from_slice(&copy);
            drafts.suffix = Some((copy_tier, copy.len()));
            stats.suffix_cycles += 1;
            stats.suffix_drafted += copy.len();
        }
        stats.drafted += seq.len() - 1;
        let verify_was_cold = !eng.has_verify_graph(seq.len());
        let t_verify = std::time::Instant::now();
        stats.draft_ms += (t_verify - t_cycle).as_secs_f64() * 1e3;
        let ver = eng.forward_verify_tokens(&seq)?;
        let t_extend = std::time::Instant::now();
        stats.record_verify(seq.len(), (t_extend - t_verify).as_secs_f64() * 1e3);
        let mut a = 0usize;
        while low_ir::q38_spec_accept_continues_1366_ir(
            a as u64,
            seq.len() as u64,
            a + 1 < seq.len() && ver[a] == seq[a + 1],
        ) {
            a += 1;
        }
        stats.accepted += a;
        stats.suffix_accepted += a.saturating_sub(drafts.mtp_confs.len());
        if let (Some((d1, c1)), true) = (first, drafts.mtp_confs.is_empty()) {
            policy.observe_first(c1, ver[0] == d1);
        }
        if low_ir::q38_spec_hist_needs_grow_1366_ir(stats.accept_hist.len() as u64, a as u64) {
            stats.accept_hist.resize(a + 1, 0);
        }
        stats.accept_hist[a] += 1;

        let mut stopped = false;
        let mut commit_row = a;
        for (idx, &tok) in seq[..=a]
            .iter()
            .take(crate::generated_spec::Q38_MAX_VERIFY_BATCH_SSOT)
            .enumerate()
        {
            if push_emit(&mut out, tok, &mut on_token) {
                stopped = true;
                commit_row = idx.saturating_sub(1);
                break;
            }
        }
        let next = ver[a];
        if low_ir::q38_spec_commit_has_tail_1366_ir(commit_row as u64, seq.len() as u64) {
            stats.rollbacks += 1;
        }
        eng.commit_or_rollback_verify_row(commit_row)?;
        if stopped || stop_tokens.contains(&next) {
            break;
        }
        // Context for the next cycle: accepted drafts, then `next`.
        suffix.extend(&seq[1..=a]);
        suffix.push(next);
        let remaining = max_new_tokens - out.len();
        let next_cap = remaining.saturating_sub(1).min(window);
        let proposal_with_anchor = suffix.propose_with_anchor_or_pattern(
            &[],
            next_cap,
            crate::qwen38_gpu::Q38_VOCAB,
            true,
            false,
            remaining,
        );
        let proposal = proposal_with_anchor.as_ref().map(|(p, _)| p.clone());
        let copy_len = policy.prefer_suffix(proposal.as_ref(), next_cap.max(1));
        if copy_len.is_some() {
            if let Some((ref p, Some(anchor))) = proposal_with_anchor {
                suffix.arm_cursor(anchor, p.match_len);
            }
        }
        // Draft extend: KV rows for the accepted positions; a full step at `a` only when the next
        // cycle drafts with MTP.
        if mtp_led {
            mtp.rewind(q0);
        }
        match (copy_len, proposal) {
            (Some(l), Some(p)) => {
                if low_ir::df2_nonzero_len_1153_ir(a as u64) {
                    let mut kv_toks = [0u32; Q38_MAX_VERIFY_BATCH];
                    kv_toks[..a].copy_from_slice(&seq[1..=a]);
                    kv_toks[a] = next;
                    mtp.step_kv_only_rows_with_engine(
                        eng,
                        row(eng, 0)?,
                        &kv_toks[..=a],
                        embed,
                        lm_head,
                    )?;
                } else {
                    mtp.step_kv_only(row(eng, 0)?, next, embed, lm_head)?;
                }
                copy.clear();
                copy.extend_from_slice(&p.tokens[..l]);
                copy_tier = suffix_tier(p.match_len);
                first = None;
            }
            _ => {
                match low_ir::q38_mtp_extend_mode_1117_ir(a as u64) {
                    2 => {
                        mtp.step_kv_only_rows_with_engine(
                            eng,
                            row(eng, 0)?,
                            &seq[1..=a],
                            embed,
                            lm_head,
                        )?;
                    }
                    1 => {
                        mtp.step_kv_only(row(eng, 0)?, seq[1], embed, lm_head)?;
                    }
                    _ => {}
                }
                let d = mtp.step(row(eng, a)?, next, embed, lm_head)?;
                first = Some((d, mtp.last_conf()));
            }
        }
        stats.extend_ms += t_extend.elapsed().as_secs_f64() * 1e3;
        let cycle_ms = if low_ir::df2_nonzero_len_1153_ir(low_ir::q4_vf_select_u64_1366_ir(
            verify_was_cold,
            1,
            0,
        )) {
            f64::NAN
        } else {
            t_cycle.elapsed().as_secs_f64() * 1e3
        };
        policy.observe(&drafts, a, cycle_ms);
        cur = next;
    }
    Ok(out)
}

/// Issue #321 Track 1: Temperature-sampling probabilistic MTP drafting + exact Leviathan
/// rejection verification (`SpecVerify.lean::leviathan_marginal_eq_target`).
///
/// - When `sampling.is_greedy()` (`temperature <= 0.0`), delegates directly to
///   [`spec_decode_tokens_auto`] (`0-ULP` Solo greedy equivalence).
/// - When `temperature > 0.0`, draws each draft `d_t ~ q_t` from the MTP drafter's truncated
///   distribution `q_t` using a timing-independent counter RNG `(seed, step, subkey)`, verifies
///   against the target distribution `p_t` via `u * q_t(d_t) < p_t(d_t)`, and resamples from the
///   exact residual distribution `max(0, p_t - q_t)` on the first rejection.
#[allow(clippy::too_many_arguments)]
pub fn spec_decode_tokens_sampled(
    eng: &mut crate::qwen38_gpu::Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    (embed, lm_head): (Q4Ref, Q4Ref),
    history: &[u32],
    first_tok: u32,
    first_draft: u32,
    max_new_tokens: usize,
    k_max: usize,
    sampling: crate::spec_sampling::SamplingConfig,
    stop_tokens: &[u32],
    stats: &mut SpecStats,
    mut on_token: impl FnMut(u32),
) -> Result<Vec<u32>, String> {
    if sampling.is_greedy() {
        return spec_decode_tokens_auto(
            eng,
            mtp,
            (embed, lm_head),
            history,
            first_tok,
            first_draft,
            max_new_tokens,
            k_max,
            stop_tokens,
            stats,
            on_token,
        );
    }
    use crate::qwen38_gpu::{Q38_MAX_VERIFY_BATCH, Q38_VOCAB};
    use crate::qwen38_suffix_drafter::{CycleDrafts, DraftPolicy};
    use crate::spec_sampling::{
        counter_uniform_f64, leviathan_verify_step_bounded_unique_1560, proposal_only_max_prob,
        sample_from_sparse, truncated_distribution,
    };

    if !low_ir::q38_mtp_spec_k_valid_1117_ir(k_max as u64) {
        return Err(format!("spec k must be 1..={}", Q38_MAX_VERIFY_BATCH - 1));
    }
    if !eng.supports_batched_verify() {
        return Err("speculative decode requires Z24 batched verify engine".into());
    }
    if !low_ir::q38_spec_can_run_1366_ir(max_new_tokens as u64, 0, stop_tokens.contains(&first_tok))
    {
        return Ok(Vec::new());
    }
    let row = |eng: &crate::qwen38_gpu::Qwen38GpuEngine, r: usize| {
        eng.hc_batch_row_ptr(r)
            .ok_or_else(|| "speculative decode needs the batched verify path (Z24)".to_string())
    };
    let mut policy = DraftPolicy::new(k_max);
    let window =
        low_ir::q38_mtp_spec_window_1117_ir(k_max as u64, eng.reserved_verify_rows() as u64)
            as usize;
    let mut cur = first_tok;
    let mut out = Vec::with_capacity(max_new_tokens + Q38_MAX_VERIFY_BATCH);
    let mut seq = Vec::with_capacity(Q38_MAX_VERIFY_BATCH);
    let mut draft_qs: Vec<Vec<(u32, f64)>> = Vec::with_capacity(Q38_MAX_VERIFY_BATCH);
    let mut row_logits = vec![0.0f32; Q38_VOCAB];
    let mut q_index_scratch_1560: Vec<f64> = Vec::new();
    let mut step_counter: u64 = 0;

    // Draw initial probabilistic draft distribution from the already-computed first MTP step.
    // Issue `#1546` (`basalt#4933`): width gating MUST use proposal-only distribution summary
    // `proposal_only_max_prob(&cur_q)` BEFORE sampling any realized draft token `d_k ~ q_k`,
    // preserving exact `0-TV` Leviathan marginal invariance (`HardeningAudit1545_1546.lean`).
    let first_mtp_logits = mtp.read_logits()?;
    let mut cur_q = truncated_distribution(&first_mtp_logits, sampling);
    let mut push_emit = |out: &mut Vec<u32>, tok: u32| -> bool {
        if !low_ir::q38_spec_can_run_1366_ir(
            max_new_tokens as u64,
            out.len() as u64,
            stop_tokens.contains(&tok),
        ) {
            return true;
        }
        out.push(tok);
        on_token(tok);
        out.len() >= max_new_tokens
    };

    while low_ir::q38_spec_can_run_1366_ir(
        max_new_tokens as u64,
        out.len() as u64,
        stop_tokens.contains(&cur),
    ) {
        if low_ir::q38_spec_is_final_tok_1366_ir(out.len() as u64, max_new_tokens as u64) {
            let _ = push_emit(&mut out, cur);
            break;
        }
        let t_cycle = std::time::Instant::now();
        stats.cycles += 1;
        let cap = (max_new_tokens - out.len() - 1).min(window);
        let q0 = mtp.position();
        seq.clear();
        seq.push(cur);
        draft_qs.clear();
        let mut drafts = CycleDrafts::default();

        let (mut tokens, mut p_all) = (1.0f64, 1.0f64);
        let mut q_dist = std::mem::take(&mut cur_q);
        let mut c = proposal_only_max_prob(&q_dist);
        loop {
            let k = drafts.mtp_confs.len() + 1;
            let p = policy.mtp_p(k - 1, c);
            let within_cap = low_ir::q38_spec_draft_within_cap_1366_ir(
                drafts.mtp_confs.len() as u64,
                cap as u64,
            );
            let policy_keep = policy.keep_mtp_draft(k, tokens, p_all * p);
            if !low_ir::spec_sampled_should_draw_draft_1546_ir(within_cap, policy_keep) {
                break;
            }
            let u_d = counter_uniform_f64(sampling.seed, step_counter + (k - 1) as u64, 0);
            let (d, _) = sample_from_sparse(&q_dist, u_d);
            p_all *= p;
            tokens += p_all;
            seq.push(d);
            draft_qs.push(q_dist);
            drafts.mtp_confs.push(c);
            if !low_ir::q38_spec_draft_within_cap_1366_ir(k as u64, cap as u64)
                || !policy.keep_mtp_draft(k + 1, tokens, p_all * p)
            {
                break;
            }
            let _ = mtp.step(mtp.hc_out(), d, embed, lm_head)?;
            let logits = mtp.read_logits()?;
            q_dist = truncated_distribution(&logits, sampling);
            c = proposal_only_max_prob(&q_dist);
        }

        stats.drafted += seq.len() - 1;
        let verify_was_cold = !eng.has_verify_graph(seq.len());
        let t_verify = std::time::Instant::now();
        stats.draft_ms += (t_verify - t_cycle).as_secs_f64() * 1e3;
        let _ver_greedy = eng.forward_verify_tokens(&seq)?;
        let t_extend = std::time::Instant::now();
        stats.record_verify(seq.len(), (t_extend - t_verify).as_secs_f64() * 1e3);

        // Exact Leviathan rejection verification across positions `0..draft_qs.len()`
        let mut a = 0usize;
        let mut next_tok = None;
        for (pos, q_pos) in draft_qs
            .iter()
            .take(crate::generated_spec::Q38_MAX_VERIFY_BATCH_SSOT)
            .enumerate()
        {
            eng.copy_verify_logits_row(pos, &mut row_logits)?;
            let p_pos = truncated_distribution(&row_logits, sampling);
            let u_acc = counter_uniform_f64(sampling.seed, step_counter + pos as u64, 1);
            let u_res = counter_uniform_f64(sampling.seed, step_counter + pos as u64, 2);
            let (ok, emit) = leviathan_verify_step_bounded_unique_1560(
                &p_pos,
                q_pos,
                seq[pos + 1],
                u_acc,
                u_res,
                Q38_VOCAB,
                &mut q_index_scratch_1560,
            );
            if ok {
                a += 1;
            } else {
                next_tok = Some(emit);
                break;
            }
        }
        let next = match next_tok {
            Some(t) => t,
            None => {
                // All drafts accepted: sample bonus token from target row `a`.
                eng.copy_verify_logits_row(a, &mut row_logits)?;
                let p_bonus = truncated_distribution(&row_logits, sampling);
                let u_b = counter_uniform_f64(sampling.seed, step_counter + a as u64, 3);
                sample_from_sparse(&p_bonus, u_b).0
            }
        };

        stats.accepted += a;
        if low_ir::q38_spec_hist_needs_grow_1366_ir(stats.accept_hist.len() as u64, a as u64) {
            stats.accept_hist.resize(a + 1, 0);
        }
        stats.accept_hist[a] += 1;

        let mut stopped = false;
        let mut commit_row = a;
        for (idx, &tok) in seq[..=a]
            .iter()
            .take(crate::generated_spec::Q38_MAX_VERIFY_BATCH_SSOT)
            .enumerate()
        {
            if push_emit(&mut out, tok) {
                stopped = true;
                commit_row = idx.saturating_sub(1);
                break;
            }
        }
        if low_ir::q38_spec_commit_has_tail_1366_ir(commit_row as u64, seq.len() as u64) {
            stats.rollbacks += 1;
        }
        eng.commit_or_rollback_verify_row(commit_row)?;
        step_counter = step_counter.saturating_add((commit_row + 1) as u64);
        if stopped || stop_tokens.contains(&next) {
            break;
        }
        mtp.rewind(q0);
        match low_ir::q38_mtp_extend_mode_1117_ir(a as u64) {
            2 => {
                mtp.step_kv_only_rows_with_engine(eng, row(eng, 0)?, &seq[1..=a], embed, lm_head)?
            }
            1 => mtp.step_kv_only(row(eng, 0)?, seq[1], embed, lm_head)?,
            _ => {}
        }
        let _ = mtp.step(row(eng, a)?, next, embed, lm_head)?;
        let next_logits = mtp.read_logits()?;
        cur_q = truncated_distribution(&next_logits, sampling);
        stats.extend_ms += t_extend.elapsed().as_secs_f64() * 1e3;
        let cycle_ms = if low_ir::df2_nonzero_len_1153_ir(low_ir::q4_vf_select_u64_1366_ir(
            verify_was_cold,
            1,
            0,
        )) {
            f64::NAN
        } else {
            t_cycle.elapsed().as_secs_f64() * 1e3
        };
        policy.observe(&drafts, a, cycle_ms);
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
    if !low_ir::q38_mtp_stream_can_run_1117_ir(prompt.len() as u64, max_new_tokens as u64) {
        return Ok(Vec::new());
    }
    let (cur, draft, prefill_ms) = spec_prefill_prompt(eng, mtp, refs, prompt, true)?;
    spec_reserve_verify(eng, k, false)?;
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
        run("q38_mtp_add_bcast4", 40, &mut kargs![ph, pe])?;

        // Batched warm-up kernels (#306), `3` rows, `Grid: (_, 3)`: inputs of exactly the
        // extent they read (`short` drops the last element of the strided / row inputs).
        let rows = 3usize;
        let run_rows = |name: &str, grid: u32, args: &mut [*mut c_void]| -> Result<(), String> {
            if only.as_deref().is_some_and(|k| k != name) {
                return Ok(());
            }
            let f = get(&ctx, m, name)?;
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        f,
                        grid,
                        rows as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch rows",
                )?;
            }
            ctx.sync_compute()
        };
        for (n, stride) in [(Q38_D, Q38_HC_D), (Q38_HC_D, Q38_HC_D)] {
            let (x, w, out) = (
                fl((rows - 1) * stride + n - short)?,
                fl(n)?,
                DeviceBuf::alloc_zeroed(&ctx, rows * n * 4)?,
            );
            let (mut px, mut pw, mut nn, mut ps, mut po) =
                (x.ptr, w.ptr, n as i32, stride as i32, out.ptr);
            run_rows("q38_mtp_rmsnorm_rows", 1, &mut kargs![px, pw, nn, ps, po])?;
        }
        let (hc, e) = (fl(rows * Q38_HC_D)?, fl(rows * Q38_D - short)?);
        let (mut ph, mut pe) = (hc.ptr, e.ptr);
        run_rows("q38_mtp_add_bcast4_rows", 40, &mut kargs![ph, pe])?;

        // Compact head (#306 Step 2): a `64`-row toy vocabulary, `n = 40` selected rows.
        if only
            .as_deref()
            .is_none_or(|k| k == "q38_mtp_q4_gemv_rows" || k == "q38_mtp_argmax_conf_rows")
        {
            let (vocab, n) = (64usize, 40usize);
            let bf16 = |v: f32| (v.to_bits() >> 16) as u16;
            let w: Vec<u8> = (0..vocab * 80 * 16)
                .map(|i| ((i * 37 + 11) % 251) as u8)
                .collect();
            let sc: Vec<u16> = (0..vocab * 80)
                .map(|i| bf16(0.01 + (i % 13) as f32 * 0.002))
                .collect();
            let bi: Vec<u16> = (0..vocab * 80)
                .map(|i| bf16(-0.05 + (i % 7) as f32 * 0.01))
                .collect();
            let x: Vec<f32> = (0..Q38_D)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.03)
                .collect();
            let ids: Vec<i32> = (0..n as i32).map(|j| (j * 7 + 3) % vocab as i32).collect();
            let bytes16 = |v: &[u16]| v.iter().flat_map(|u| u.to_le_bytes()).collect::<Vec<u8>>();
            let (dw, dsc, dbi) = (
                DeviceBuf::from_host_bytes(&ctx, &w)?,
                DeviceBuf::from_host_bytes(&ctx, &bytes16(&sc))?,
                DeviceBuf::from_host_bytes(&ctx, &bytes16(&bi))?,
            );
            let dx = DeviceBuf::from_host_bytes(
                &ctx,
                &x[..Q38_D - 4 * short]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            let dids = DeviceBuf::from_host_bytes(
                &ctx,
                &ids.iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            let dy = DeviceBuf::alloc_zeroed(&ctx, (n - 4 * short) * 4)?;
            let launch = |name: &str, grid: u32, block: u32, args: &mut [*mut c_void]| {
                let f = get(&ctx, m, name)?;
                unsafe {
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            f,
                            grid,
                            1,
                            1,
                            block,
                            1,
                            1,
                            0,
                            ctx.compute_stream,
                            args.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        name,
                    )?;
                }
                ctx.sync_compute()
            };
            if only.as_deref() != Some("q38_mtp_argmax_conf_rows") {
                // The red control shortens `x`; `y` keeps its full size here.
                let dy_full = DeviceBuf::alloc_zeroed(&ctx, n * 4)?;
                let (mut pw, mut ps, mut pb, mut px, mut pi, mut nr) =
                    (dw.ptr, dsc.ptr, dbi.ptr, dx.ptr, dids.ptr, n as i32);
                let mut py = if short == 0 { dy.ptr } else { dy_full.ptr };
                launch(
                    "q38_mtp_q4_gemv_rows",
                    (n as u32).div_ceil(8),
                    256,
                    &mut kargs![pw, ps, pb, px, pi, nr, py],
                )?;
                if short == 0 {
                    let mut got = vec![0.0f32; n];
                    dy.copy_to_host_f32(&mut got)?;
                    let f32_of = |u: u16| f32::from_bits(u32::from(u) << 16);
                    for (j, &r) in ids.iter().enumerate() {
                        let r = r as usize;
                        let mut want = 0.0f64;
                        for g in 0..80 {
                            let (mut dot, mut gs) = (0.0f64, 0.0f64);
                            for k in 0..32 {
                                let byte = w[(r * 80 + g) * 16 + k / 2];
                                let nib = if k % 2 == 0 { byte & 0xF } else { byte >> 4 };
                                let xv = f64::from(x[g * 32 + k]);
                                dot += f64::from(nib) * xv;
                                gs += xv;
                            }
                            want += dot * f64::from(f32_of(sc[r * 80 + g]))
                                + gs * f64::from(f32_of(bi[r * 80 + g]));
                        }
                        if (f64::from(got[j]) - want).abs() > 1e-3 * (1.0 + want.abs()) {
                            return Err(format!(
                                "q38_mtp_q4_gemv_rows row {j}: {} vs {want}",
                                got[j]
                            ));
                        }
                    }
                    eprintln!("q38_mtp_q4_gemv_rows: {n} rows match the host");
                }
            }
            if only.as_deref() != Some("q38_mtp_q4_gemv_rows") {
                let (tok, conf, pos) = (
                    DeviceBuf::alloc_zeroed(&ctx, 4)?,
                    DeviceBuf::alloc_zeroed(&ctx, 4)?,
                    DeviceBuf::alloc_zeroed(&ctx, 4)?,
                );
                // `y` holds `n - 4 short` floats; the kernel reads `n` (the planted fault).
                let (mut py, mut pi, mut nr, mut pt, mut pc, mut pp) =
                    (dy.ptr, dids.ptr, n as i32, tok.ptr, conf.ptr, pos.ptr);
                launch(
                    "q38_mtp_argmax_conf_rows",
                    1,
                    1024,
                    &mut kargs![py, pi, nr, pt, pc, pp],
                )?;
            }
        }

        // `q38_mtp_argmax_conf` (#306, `Block: 1024`): logits of exactly `248,320` floats
        // (`short` drops the last float4: a 16-byte planted fault), checked against the host.
        if only.as_deref().is_some_and(|k| k != "q38_mtp_argmax_conf") {
            return Ok(());
        }
        let logits: Vec<f32> = (0..Q38_VOCAB)
            .map(|i| ((i * 7919) % 1009) as f32 * 0.01 - 5.0 + if i == 123_457 { 4.0 } else { 0.0 })
            .collect();
        let lg = DeviceBuf::from_host_bytes(
            &ctx,
            &logits[..Q38_VOCAB - 4 * short]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let (tok, conf, pos) = (
            DeviceBuf::alloc_zeroed(&ctx, 4)?,
            DeviceBuf::alloc_zeroed(&ctx, 4)?,
            DeviceBuf::alloc_zeroed(&ctx, 4)?,
        );
        let f = get(&ctx, m, "q38_mtp_argmax_conf")?;
        let (mut pl, mut pt, mut pc, mut pp) = (lg.ptr, tok.ptr, conf.ptr, pos.ptr);
        let mut args = kargs![pl, pt, pc, pp];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f,
                    1,
                    1,
                    1,
                    1024,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "launch q38_mtp_argmax_conf",
            )?;
        }
        ctx.sync_compute()?;
        if short == 0 {
            let mut got = [0.0f32; 3];
            tok.copy_to_host_f32(&mut got[..1])?;
            conf.copy_to_host_f32(&mut got[1..2])?;
            pos.copy_to_host_f32(&mut got[2..3])?;
            let (t, c, p) = (got[0].to_bits() as i32, got[1], got[2].to_bits() as i32);
            let m = logits.iter().cloned().fold(f32::MIN, f32::max);
            let want_t = logits.iter().position(|&v| v == m).unwrap() as i32;
            let want_c = 1.0 / logits.iter().map(|&v| ((v - m) as f64).exp()).sum::<f64>();
            if t != want_t || (f64::from(c) - want_c).abs() > 1e-3 * want_c || p != 1 {
                return Err(format!(
                    "q38_mtp_argmax_conf: tok {t} conf {c} pos {p}, want {want_t} {want_c:.6} 1"
                ));
            }
            eprintln!("q38_mtp_argmax_conf: tok {t} conf {c:.6} (host {want_c:.6})");
        }
        Ok(())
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

    /// Ranks the vocabulary for the compact draft head (#306 Step 2): greedy-decodes every
    /// prompt of `LEANSONIC_Q38_PROFILE_PROMPTS` (one comma-separated id list per line) for
    /// `LEANSONIC_Q38_MTP_TOKENS` tokens, sums the target's softmax mass per token over all
    /// positions (plus one per prompt or generated occurrence), and writes the ids by mass to
    /// `LEANSONIC_Q38_PROFILE_OUT` (little-endian `u32`).
    #[test]
    #[ignore = "needs a Qwen3.8 model (LEANSONIC_Q38_MODEL) and an SM120 GPU"]
    fn mtp_vocab_profile() -> Result<(), String> {
        let dir = std::env::var("LEANSONIC_Q38_MODEL").map_err(|_| "set LEANSONIC_Q38_MODEL")?;
        let list = std::env::var("LEANSONIC_Q38_PROFILE_PROMPTS")
            .map_err(|_| "set LEANSONIC_Q38_PROFILE_PROMPTS")?;
        let out = std::env::var("LEANSONIC_Q38_PROFILE_OUT")
            .map_err(|_| "set LEANSONIC_Q38_PROFILE_OUT")?;
        let n: usize = std::env::var("LEANSONIC_Q38_MTP_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        let prompts: Vec<Vec<u32>> = std::fs::read_to_string(&list)
            .map_err(|e| format!("read {list}: {e}"))?
            .lines()
            .map(|l| {
                l.split(',')
                    .filter_map(|t| t.trim().parse().ok())
                    .collect::<Vec<u32>>()
            })
            .filter(|p| !p.is_empty())
            .collect();
        let max_len = prompts.iter().map(Vec::len).max().unwrap_or(0);
        let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, max_len + n + 64, true)?;
        let mut mass = vec![0f64; Q38_VOCAB];
        let mut positions = 0usize;
        for (i, prompt) in prompts.iter().enumerate() {
            eng.reset()?;
            for &t in prompt {
                mass[t as usize] += 1.0;
            }
            let (mut cur, _) = eng.prefill_tokens(prompt)?;
            for _ in 0..n {
                let logits = eng.read_last_logits()?;
                let m = logits.iter().cloned().fold(f32::MIN, f32::max);
                let z: f64 = logits.iter().map(|&v| f64::from(v - m).exp()).sum();
                for (j, &v) in logits.iter().enumerate() {
                    let p = f64::from(v - m).exp() / z;
                    if p > 1e-6 {
                        mass[j] += p;
                    }
                }
                mass[cur as usize] += 1.0;
                positions += 1;
                cur = eng.forward_greedy_token(cur)?;
            }
            eprintln!("profiled prompt {}/{}", i + 1, prompts.len());
        }
        let mut ids: Vec<u32> = (0..Q38_VOCAB as u32)
            .filter(|&t| mass[t as usize] > 0.0)
            .collect();
        ids.sort_by(|&a, &b| {
            mass[b as usize]
                .total_cmp(&mass[a as usize])
                .then(a.cmp(&b))
        });
        let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        std::fs::write(&out, bytes).map_err(|e| format!("write {out}: {e}"))?;
        eprintln!("{positions} positions, {} ranked ids -> {out}", ids.len());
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
        let cache_mib: usize = std::env::var("LEANSONIC_Q38_MTP_CACHE_MIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_EXPERT_CACHE_MIB);
        mtp.enable_expert_cache(cache_mib << 20)?;
        eprintln!(
            "MTP MoE in VRAM: {}, expert cache {:?}",
            mtp.moe_in_vram,
            mtp.expert_cache_stats()
        );
        mtp.set_compact_vocab_from_env()?;
        eprintln!("MTP head compact rows {:?}", mtp.compact_vocab_rows());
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
                "spec {k}: equal {same} (first diff {first_diff:?}), {} cycles, accepted {}/{} drafts ({:.1}%), {:.2} tokens/cycle, rollbacks {}, accepted-count histogram {:?}, decode {:.2} tok/s (prompt {:.0} ms) | verify {} | draft {:.0} ms extend {:.0} ms",
                stats.cycles,
                stats.accepted,
                stats.drafted,
                100.0 * stats.accepted as f64 / stats.drafted.max(1) as f64,
                n as f64 / stats.cycles as f64,
                stats.rollbacks,
                stats.accept_hist,
                n as f64 / spec_s,
                stats.prompt_s * 1e3,
                stats.verify_summary(),
                stats.draft_ms,
                stats.extend_ms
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
            let k_auto = spec_reserve_verify(&mut eng, 7, true)?;
            let got = spec_decode_tokens_auto(
                &mut eng,
                &mut mtp,
                (embed, lm_head),
                &prompt,
                cur,
                draft,
                n,
                k_auto,
                &[],
                &mut stats,
                |_| {},
            )?;
            let spec_s = t0.elapsed().as_secs_f64() - prefill_ms / 1000.0;
            let first_diff = got.iter().zip(&reference).position(|(a, b)| a != b);
            let same = got == reference;
            ok &= same;
            eprintln!(
                "spec auto: equal {same} (first diff {first_diff:?}), {} cycles, accepted {}/{} drafts, {:.2} tokens/cycle, suffix cycles {} accepted {}/{}, decode {:.2} tok/s (prompt {prefill_ms:.0} ms) | verify {} | draft {:.0} ms extend {:.0} ms | hist {:?}",
                stats.cycles,
                stats.accepted,
                stats.drafted,
                n as f64 / stats.cycles.max(1) as f64,
                stats.suffix_cycles,
                stats.suffix_accepted,
                stats.suffix_drafted,
                n as f64 / spec_s,
                stats.verify_summary(),
                stats.draft_ms,
                stats.extend_ms,
                stats.accept_hist,
            );
        }
        eprintln!(
            "expert cache (hits, lookups, slots): {:?}",
            mtp.expert_cache_stats()
        );
        eprintln!(
            "compact head: rows {:?}, full-head fallbacks {}",
            mtp.compact_vocab_rows(),
            mtp.compact_fallbacks
        );
        if !ok {
            return Err("speculative output differs from greedy".into());
        }
        Ok(())
    }
}
