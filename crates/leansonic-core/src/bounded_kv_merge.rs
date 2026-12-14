//! Opt-In Fixed-Frame (`S + M + W + H`) Multiplicity-Weighted Cosine KV Merging
//! with `log(w_j)` Attention Logit Bias and Rotary-Only ReAttention (`#871`).
//!
//! Clean-room design distilled from `kindlingai/tessera` PR `#3206` (MIT License):
//! - Fixed physical KV frame per layer: `S` (Attention Sinks) + `M` (Merged Summary Pool)
//!   + `W` (Recent Exact Window) + `H` (Staging Headroom), default `64 + 1024 + 512 + 512 = 2,112`.
//! - When staging `H` fills, the oldest `H` evicted tokens `[S + M .. S + M + H)` are merged into
//!   the `M` summary slots `[S .. S + M)` by maximum cosine similarity, updating multiplicity
//!   `w_j' = w_j + c` and attention logit bias `slot_bias[S + j] = ln(w_j')`:
//!   `logit_j = (q^T k_j) / sqrt(d) + ln(w_j)`
//! - Shifting the recent window left by `H` applies **Rotary-Only ReAttention** (`-H * inv_freq`)
//!   strictly to rotary dimensions `[0 .. rope_dim)`, leaving NoPE dimensions `[rope_dim .. head_dim)`
//!   (`Qwen4` dims `[64..256)`, `Inkling-2-Mini` Global layers all `128` dims) bit-exact untouched.
//! - Strictly opt-in (`--bounded-kv off` by default): when `Off`, zero allocations and zero kernel
//!   branches are taken (`100% 0-ULP` baseline invariance).
//!
//! Formal invariants proven in `spec/LeanSonic/Proofs/BasinKv.lean`:
//! - `bounded_merge_frame_capacity_871`, `bounded_merge_vram_savings_871`
//! - `merge_multiplicity_conserved_871`, `merge_batch_multiplicity_conserved_871`
//! - `merge_preserves_positive_multiplicity_871`
//! - `rotary_only_reattention_nope_invariant_871`, `ink2_global_pure_nope_invariant_871`
//! - `bounded_kv_default_off_zero_ulp_871`

use crate::generated_spec::CUDA_MAX_GRID_YZ;

/// Default permanently-pinned Attention Sink tokens `S`.
pub const DEFAULT_MERGE_SINKS: usize = 64;
/// Default Merged Summary Pool slots `M`.
pub const DEFAULT_MERGE_SUMMARY: usize = 1024;
/// Default exact Recent Window tokens `W`.
pub const DEFAULT_MERGE_RECENT: usize = 512;
/// Default Staging Headroom tokens `H` (also compaction batch size).
pub const DEFAULT_MERGE_HEADROOM: usize = 512;
/// Alignment/speculation headroom rows added to `frame.capacity()` for physical KV allocation.
pub const BOUNDED_MERGE_PHYS_HEADROOM: usize = 16;
/// Conservative upper-bound KV row byte stride used for overflow checks (`8 * 256 * 4 B`).
const MAX_KV_ROW_BYTES_CHECK: usize = 8 * 256 * 4;
/// Canonical total physical frame capacity `S + M + W + H = 2,112`.
pub const DEFAULT_MERGE_FRAME_CAP: usize =
    DEFAULT_MERGE_SINKS + DEFAULT_MERGE_SUMMARY + DEFAULT_MERGE_RECENT + DEFAULT_MERGE_HEADROOM;

/// Opt-in bounded KV cache mode (`--bounded-kv off|merge`, `LEANSONIC_BOUNDED_KV`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoundedKvMode {
    /// Disabled (default): full `0-ULP` baseline KV cache with zero overhead.
    #[default]
    Off,
    /// Enabled: fixed `S + M + W + H` physical KV frame with multiplicity-weighted Cosine KV
    /// Merging (`log(w_j)` attention logit bias) and Rotary-Only ReAttention.
    Merge,
}

impl BoundedKvMode {
    /// Fail-closed parser matching `spec/LeanSonic/ConfigSchema.lean` (`"off" | "merge"`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" => Ok(Self::Off),
            "merge" => Ok(Self::Merge),
            other => Err(format!(
                "invalid --bounded-kv value `{other}` (expected \"off\" or \"merge\")"
            )),
        }
    }

    /// Parse from `LEANSONIC_BOUNDED_KV` (defaults to `Off` when unset or empty).
    pub fn from_env() -> Result<Self, String> {
        match std::env::var("LEANSONIC_BOUNDED_KV") {
            Ok(v) if !v.trim().is_empty() => Self::parse(&v),
            _ => Ok(Self::Off),
        }
    }

    #[inline]
    pub const fn is_merge(self) -> bool {
        matches!(self, Self::Merge)
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Merge => "merge",
        }
    }
}

/// Fixed-capacity physical KV frame geometry `S + M + W + H` (`#871`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundedMergeFrame {
    pub sinks: usize,
    pub summary_slots: usize,
    pub recent_window: usize,
    pub headroom: usize,
}

impl Default for BoundedMergeFrame {
    fn default() -> Self {
        Self {
            sinks: DEFAULT_MERGE_SINKS,
            summary_slots: DEFAULT_MERGE_SUMMARY,
            recent_window: DEFAULT_MERGE_RECENT,
            headroom: DEFAULT_MERGE_HEADROOM,
        }
    }
}

impl BoundedMergeFrame {
    /// Checked total physical KV slots `S + M + W + H` (`None` on `usize` overflow, `#887`).
    #[inline]
    pub const fn checked_capacity(self) -> Option<usize> {
        let Some(a) = self.sinks.checked_add(self.summary_slots) else {
            return None;
        };
        let Some(b) = a.checked_add(self.recent_window) else {
            return None;
        };
        b.checked_add(self.headroom)
    }

    /// Checked physical KV row capacity `S + M + W + H + 16` (`None` on `usize` overflow, `#887`).
    #[inline]
    pub const fn checked_phys_cap(self) -> Option<usize> {
        let Some(cap) = self.checked_capacity() else {
            return None;
        };
        cap.checked_add(BOUNDED_MERGE_PHYS_HEADROOM)
    }

    /// Checked post-compaction occupancy `S + M + W` (`None` on `usize` overflow, `#887`).
    #[inline]
    pub const fn checked_post_compact_occ(self) -> Option<usize> {
        let Some(a) = self.sinks.checked_add(self.summary_slots) else {
            return None;
        };
        a.checked_add(self.recent_window)
    }

    /// Checked allocation byte count `rows * n_kv * head_dim * elem_bytes` (`#887`).
    #[inline]
    pub const fn checked_alloc_bytes(
        rows: usize,
        n_kv: usize,
        head_dim: usize,
        elem_bytes: usize,
    ) -> Option<usize> {
        let Some(a) = rows.checked_mul(n_kv) else {
            return None;
        };
        let Some(b) = a.checked_mul(head_dim) else {
            return None;
        };
        b.checked_mul(elem_bytes)
    }

    /// Validate non-zero, overflow-free, CUDA `i32`/`u32` and `gridDim.y <= CUDA_MAX_GRID_YZ`
    /// (`65,535`) frame geometry before GPU allocation (`#887`, `#894`).
    pub fn validate(self) -> Result<Self, String> {
        if self.summary_slots == 0 || self.headroom == 0 || self.recent_window == 0 {
            return Err(format!(
                "invalid BoundedMergeFrame {self:?}: summary_slots, recent_window, and headroom must be > 0"
            ));
        }
        let max_grid_y = CUDA_MAX_GRID_YZ as usize;
        if self.summary_slots > max_grid_y {
            return Err(format!(
                "invalid BoundedMergeFrame {self:?}: summary_slots {} exceeds CUDA_MAX_GRID_YZ ({max_grid_y})",
                self.summary_slots
            ));
        }
        if self.recent_window > max_grid_y {
            return Err(format!(
                "invalid BoundedMergeFrame {self:?}: recent_window {} exceeds CUDA_MAX_GRID_YZ ({max_grid_y})",
                self.recent_window
            ));
        }
        if self.headroom.div_ceil(8) > max_grid_y {
            return Err(format!(
                "invalid BoundedMergeFrame {self:?}: ceil(headroom / 8) = {} exceeds CUDA_MAX_GRID_YZ ({max_grid_y})",
                self.headroom.div_ceil(8)
            ));
        }
        let phys_cap = self.checked_phys_cap().ok_or_else(|| {
            format!(
                "invalid BoundedMergeFrame {self:?}: S + M + W + H + {BOUNDED_MERGE_PHYS_HEADROOM} overflows usize"
            )
        })?;
        if phys_cap > i32::MAX as usize {
            return Err(format!(
                "invalid BoundedMergeFrame {self:?}: physical capacity {phys_cap} exceeds i32::MAX ({})",
                i32::MAX
            ));
        }
        if phys_cap.checked_mul(MAX_KV_ROW_BYTES_CHECK).is_none() {
            return Err(format!(
                "invalid BoundedMergeFrame {self:?}: physical allocation size overflows usize"
            ));
        }
        Ok(self)
    }

    /// Load default `64 + 1024 + 512 + 512 = 2,112` frame with optional env overrides for sweeps.
    pub fn from_env() -> Result<Self, String> {
        let mut f = Self::default();
        if let Ok(v) = std::env::var("LEANSONIC_BOUNDED_KV_S") {
            f.sinks = v
                .trim()
                .parse()
                .map_err(|_| format!("invalid LEANSONIC_BOUNDED_KV_S=`{v}`"))?;
        }
        if let Ok(v) = std::env::var("LEANSONIC_BOUNDED_KV_M") {
            f.summary_slots = v
                .trim()
                .parse()
                .map_err(|_| format!("invalid LEANSONIC_BOUNDED_KV_M=`{v}`"))?;
        }
        if let Ok(v) = std::env::var("LEANSONIC_BOUNDED_KV_W") {
            f.recent_window = v
                .trim()
                .parse()
                .map_err(|_| format!("invalid LEANSONIC_BOUNDED_KV_W=`{v}`"))?;
        }
        if let Ok(v) = std::env::var("LEANSONIC_BOUNDED_KV_H") {
            f.headroom = v
                .trim()
                .parse()
                .map_err(|_| format!("invalid LEANSONIC_BOUNDED_KV_H=`{v}`"))?;
        }
        f.validate()
    }

    /// Total physical KV slots `S + M + W + H` (checked against silent wraparound, `#887`).
    #[inline]
    pub const fn capacity(self) -> usize {
        self.checked_capacity()
            .expect("BoundedMergeFrame capacity overflow (validate frame first)")
    }

    /// Physical occupancy immediately after compacting `H` tokens into `M`: `S + M + W`.
    #[inline]
    pub const fn post_compact_occ(self) -> usize {
        self.checked_post_compact_occ()
            .expect("BoundedMergeFrame post_compact_occ overflow (validate frame first)")
    }

    /// Physical start index of the `M` summary pool (`S`).
    #[inline]
    pub const fn summary_start(self) -> usize {
        self.sinks
    }

    /// Physical start index of the `W` recent window (`S + M`).
    #[inline]
    pub const fn recent_start(self) -> usize {
        self.sinks
            .checked_add(self.summary_slots)
            .expect("BoundedMergeFrame recent_start overflow (validate frame first)")
    }

    /// Physical start index of the `H` staging headroom (`S + M + W`).
    #[inline]
    pub const fn headroom_start(self) -> usize {
        self.post_compact_occ()
    }
}

/// Apply Rotary-Only ReAttention phase shift `delta_pos` (`-H` when shifting left by `H`)
/// strictly to rotary coordinates `[0 .. rope_dim)` using half-rotated pairs
/// `(pair, pair + rope_dim / 2)`, leaving NoPE dimensions `[rope_dim .. head_dim)` bit-exact untouched.
#[inline]
pub fn apply_rotary_only_reattention_f32(
    k: &mut [f32],
    rope_dim: usize,
    inv_freq: &[f32],
    delta_pos: f32,
) {
    if rope_dim == 0 {
        return;
    }
    let half = rope_dim / 2;
    debug_assert!(k.len() >= rope_dim);
    debug_assert!(inv_freq.len() >= half);
    for pair in 0..half {
        let angle = (delta_pos as f64) * (inv_freq[pair] as f64);
        let (s, c) = angle.sin_cos();
        let x0 = k[pair] as f64;
        let x1 = k[pair + half] as f64;
        k[pair] = (x0 * c - x1 * s) as f32;
        k[pair + half] = (x1 * c + x0 * s) as f32;
    }
}

/// Deterministic CPU reference implementation of `S + M + W + H` Multiplicity-Weighted
/// Cosine KV Merging + Rotary-Only ReAttention (`#871`, Gate 3 differential reference).
#[derive(Clone, Debug)]
pub struct BoundedMergeCpuRef {
    pub frame: BoundedMergeFrame,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    /// Physical K cache `[cap, n_kv, head_dim]`.
    pub k_cache: Vec<f32>,
    /// Physical V cache `[cap, n_kv, head_dim]`.
    pub v_cache: Vec<f32>,
    /// Multiplicity `w_j >= 1.0` per `[cap, n_kv]`.
    pub slot_weight: Vec<f32>,
    /// Attention logit bias `ln(w_j)` per `[cap, n_kv]`.
    pub slot_bias: Vec<f32>,
    /// Current physical occupancy in `[0 .. frame.capacity()]`.
    pub eff_pos: usize,
    /// Total logical tokens ingested.
    pub total_logical_tokens: usize,
    /// Number of compaction cycles completed.
    pub compactions: usize,
}

impl BoundedMergeCpuRef {
    pub fn new(frame: BoundedMergeFrame, n_kv: usize, head_dim: usize, rope_dim: usize) -> Self {
        let cap = frame.capacity();
        Self {
            frame,
            n_kv,
            head_dim,
            rope_dim,
            k_cache: vec![0.0; cap * n_kv * head_dim],
            v_cache: vec![0.0; cap * n_kv * head_dim],
            slot_weight: vec![1.0; cap * n_kv],
            slot_bias: vec![0.0; cap * n_kv],
            eff_pos: 0,
            total_logical_tokens: 0,
            compactions: 0,
        }
    }

    #[inline]
    fn kv_off(&self, slot: usize, hkv: usize) -> usize {
        (slot * self.n_kv + hkv) * self.head_dim
    }

    #[inline]
    fn meta_off(&self, slot: usize, hkv: usize) -> usize {
        slot * self.n_kv + hkv
    }

    /// Append one token (`k`, `v` each `[n_kv * head_dim]`) and compact immediately if the
    /// staging headroom `H` reaches `frame.capacity()`, matching both Lean `boundedMergeStepOcc`
    /// and GPU decode (`qwen4_gpu/decode.rs`, `inkling2_gpu/decode.rs`, `#887`).
    pub fn append_token(&mut self, k: &[f32], v: &[f32], inv_freq: &[f32]) {
        assert_eq!(k.len(), self.n_kv * self.head_dim);
        assert_eq!(v.len(), self.n_kv * self.head_dim);
        if self.eff_pos >= self.frame.capacity() {
            self.compact_once(inv_freq);
        }
        let dst = self.eff_pos;
        let row_elems = self.n_kv * self.head_dim;
        self.k_cache[dst * row_elems..(dst + 1) * row_elems].copy_from_slice(k);
        self.v_cache[dst * row_elems..(dst + 1) * row_elems].copy_from_slice(v);
        for hkv in 0..self.n_kv {
            let m = self.meta_off(dst, hkv);
            self.slot_weight[m] = 1.0;
            self.slot_bias[m] = 0.0;
        }
        self.eff_pos += 1;
        self.total_logical_tokens += 1;
        if self.eff_pos >= self.frame.capacity() {
            self.compact_once(inv_freq);
        }
    }

    /// Compact the full `S + M + W + H` frame back to `S + M + W`:
    /// 1. Assign each evicted token `e in [S+M .. S+M+H)` to `j* = argmax_{j in 0..M} cos(k_e, k_{S+j})`.
    /// 2. Apply deterministic multiplicity-weighted average into summary slots `[S .. S+M)` and set
    ///    `slot_bias[S+j] = ln(w_j')`.
    /// 3. Shift recent tokens `[S+M+H .. S+M+W+H)` left by `H` into `[S+M .. S+M+W)` with
    ///    Rotary-Only ReAttention (`-H`) on `[0 .. rope_dim)`, leaving NoPE dims bit-exact untouched.
    pub fn compact_once(&mut self, inv_freq: &[f32]) {
        let s = self.frame.sinks;
        let m = self.frame.summary_slots;
        let w = self.frame.recent_window;
        let h = self.frame.headroom;
        assert!(
            self.eff_pos >= self.frame.capacity(),
            "compact_once requires full frame (eff_pos={} < cap={})",
            self.eff_pos,
            self.frame.capacity()
        );

        let hd = self.head_dim;
        let mut best_j = vec![0usize; h];
        let mut shift_k_tmp = vec![0.0f32; w * hd];
        let mut shift_v_tmp = vec![0.0f32; w * hd];

        for hkv in 0..self.n_kv {
            // Precompute L2 norms of summary pool `[S .. S + M)`
            let mut sum_inv_norm = vec![0.0f32; m];
            for (j, inv_slot) in sum_inv_norm.iter_mut().enumerate().take(m) {
                let off = self.kv_off(s + j, hkv);
                let mut n2 = 0.0f64;
                for d in 0..hd {
                    let x = self.k_cache[off + d] as f64;
                    n2 += x * x;
                }
                *inv_slot = if n2 > 1e-24 {
                    (1.0 / n2.sqrt()) as f32
                } else {
                    0.0
                };
            }

            // Pass 1: Cosine argmax assignment for evicted tokens `[S + M .. S + M + H)`
            for (e, best_out) in best_j.iter_mut().enumerate().take(h) {
                let e_off = self.kv_off(s + m + e, hkv);
                let mut e_n2 = 0.0f64;
                for d in 0..hd {
                    let x = self.k_cache[e_off + d] as f64;
                    e_n2 += x * x;
                }
                let e_inv = if e_n2 > 1e-24 { 1.0 / e_n2.sqrt() } else { 0.0 };
                let mut best_slot = 0usize;
                let mut best_cos = f64::NEG_INFINITY;
                for (j, &s_inv) in sum_inv_norm.iter().enumerate().take(m) {
                    let j_off = self.kv_off(s + j, hkv);
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += (self.k_cache[e_off + d] as f64) * (self.k_cache[j_off + d] as f64);
                    }
                    let cos = dot * e_inv * (s_inv as f64);
                    if cos > best_cos {
                        best_cos = cos;
                        best_slot = j;
                    }
                }
                *best_out = best_slot;
            }

            // Pass 2: Deterministic multiplicity-weighted merge into summary slots `[S .. S + M)`
            for j in 0..m {
                let mut count = 0usize;
                for &b in &best_j {
                    if b == j {
                        count += 1;
                    }
                }
                if count == 0 {
                    continue;
                }
                let meta = self.meta_off(s + j, hkv);
                let w_old = self.slot_weight[meta] as f64;
                let w_new = w_old + (count as f64);
                let inv_w = 1.0 / w_new;
                let j_off = self.kv_off(s + j, hkv);
                for d in 0..hd {
                    let mut ks = w_old * (self.k_cache[j_off + d] as f64);
                    let mut vs = w_old * (self.v_cache[j_off + d] as f64);
                    for (e, &b) in best_j.iter().enumerate() {
                        if b == j {
                            let e_off = self.kv_off(s + m + e, hkv);
                            ks += self.k_cache[e_off + d] as f64;
                            vs += self.v_cache[e_off + d] as f64;
                        }
                    }
                    self.k_cache[j_off + d] = (ks * inv_w) as f32;
                    self.v_cache[j_off + d] = (vs * inv_w) as f32;
                }
                self.slot_weight[meta] = w_new as f32;
                self.slot_bias[meta] = (w_new as f32).ln();
            }

            // Pass 3: Shift recent window `[S + M + H .. S + M + W + H)` -> `[S + M .. S + M + W)`
            // with Rotary-Only ReAttention (`-H`) on rotary dims `[0 .. rope_dim)`.
            for i in 0..w {
                let src_off = self.kv_off(s + m + h + i, hkv);
                shift_k_tmp[i * hd..(i + 1) * hd]
                    .copy_from_slice(&self.k_cache[src_off..src_off + hd]);
                shift_v_tmp[i * hd..(i + 1) * hd]
                    .copy_from_slice(&self.v_cache[src_off..src_off + hd]);
                apply_rotary_only_reattention_f32(
                    &mut shift_k_tmp[i * hd..(i + 1) * hd],
                    self.rope_dim,
                    inv_freq,
                    -(h as f32),
                );
            }
            for i in 0..w {
                let dst_slot = s + m + i;
                let dst_off = self.kv_off(dst_slot, hkv);
                self.k_cache[dst_off..dst_off + hd]
                    .copy_from_slice(&shift_k_tmp[i * hd..(i + 1) * hd]);
                self.v_cache[dst_off..dst_off + hd]
                    .copy_from_slice(&shift_v_tmp[i * hd..(i + 1) * hd]);
                let meta = self.meta_off(dst_slot, hkv);
                self.slot_weight[meta] = 1.0;
                self.slot_bias[meta] = 0.0;
            }
        }

        self.eff_pos = self.frame.post_compact_occ();
        self.compactions += 1;
    }

    /// Total multiplicity sum `sum_{j in S..S+M} w_j` for KV head `hkv`.
    pub fn summary_weight_sum(&self, hkv: usize) -> f64 {
        let s = self.frame.sinks;
        let m = self.frame.summary_slots;
        (0..m)
            .map(|j| self.slot_weight[self.meta_off(s + j, hkv)] as f64)
            .sum()
    }
}

/// High-precision `f64` reference attention with optional per-slot `log(w_j)` logit bias:
/// `logit(t) = (q^T k[t]) * scale + slot_bias[t * n_kv + hkv]`.
///
/// Used as the Gate 3 differential golden oracle against CUDA `q4_qsa_attn_decode_bias`
/// and `ink2_gqa_rel_sink_attn_bias`.
#[allow(clippy::too_many_arguments)]
pub fn attention_with_slot_bias_f64_ref(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    slot_bias: Option<&[f32]>,
    eff_len: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    assert_eq!(q.len(), n_q * head_dim);
    assert!(n_q.is_multiple_of(n_kv));
    let gqa = n_q / n_kv;
    let mut out = vec![0.0f32; n_q * head_dim];
    let mut scores = vec![0.0f64; eff_len];

    for hq in 0..n_q {
        let hkv = hq / gqa;
        let q_row = &q[hq * head_dim..(hq + 1) * head_dim];
        let mut max_s = f64::NEG_INFINITY;
        for (t, sc) in scores.iter_mut().enumerate().take(eff_len) {
            let k_off = (t * n_kv + hkv) * head_dim;
            let mut dot = 0.0f64;
            for d in 0..head_dim {
                dot += (q_row[d] as f64) * (k_cache[k_off + d] as f64);
            }
            let mut s = dot * (scale as f64);
            if let Some(bias) = slot_bias {
                s += bias[t * n_kv + hkv] as f64;
            }
            *sc = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut denom = 0.0f64;
        let mut acc = vec![0.0f64; head_dim];
        for (t, &s) in scores.iter().enumerate().take(eff_len) {
            let p = (s - max_s).exp();
            denom += p;
            let v_off = (t * n_kv + hkv) * head_dim;
            for d in 0..head_dim {
                acc[d] += p * (v_cache[v_off + d] as f64);
            }
        }
        let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        let dst = &mut out[hq * head_dim..(hq + 1) * head_dim];
        for d in 0..head_dim {
            dst[d] = (acc[d] * inv) as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_kv_mode_defaults_off_and_rejects_invalid() {
        assert_eq!(BoundedKvMode::default(), BoundedKvMode::Off);
        assert_eq!(BoundedKvMode::parse("off").unwrap(), BoundedKvMode::Off);
        assert_eq!(BoundedKvMode::parse("MERGE").unwrap(), BoundedKvMode::Merge);
        assert!(BoundedKvMode::parse("evict_random").is_err());
    }

    #[test]
    fn frame_capacity_and_multiplicity_strictly_conserved_871() {
        let frame = BoundedMergeFrame {
            sinks: 8,
            summary_slots: 32,
            recent_window: 16,
            headroom: 16,
        };
        assert_eq!(frame.capacity(), 72);
        assert_eq!(frame.post_compact_occ(), 56);

        let inv_freq: Vec<f32> = (0..16)
            .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / 32.0))
            .collect();
        let mut state = BoundedMergeCpuRef::new(frame, 2, 64, 32);

        // Ingest 500 tokens (> 25 compaction cycles) and verify strict O(1) bound + conservation.
        let mut k = vec![0.0f32; 2 * 64];
        let mut v = vec![0.0f32; 2 * 64];
        for t in 0..500usize {
            for h in 0..2 {
                for d in 0..64 {
                    let angle = ((t * 7 + h * 13 + d * 3) % 97) as f32 * 0.05;
                    k[h * 64 + d] = angle.cos();
                    v[h * 64 + d] = angle.sin();
                }
            }
            state.append_token(&k, &v, &inv_freq);
            assert!(state.eff_pos <= frame.capacity());
        }

        assert!(state.compactions > 20);
        let expected_merged = (frame.summary_slots + state.compactions * frame.headroom) as f64;
        for hkv in 0..2 {
            let sum_w = state.summary_weight_sum(hkv);
            assert!(
                (sum_w - expected_merged).abs() < 1e-6,
                "head {hkv}: multiplicity sum {sum_w} != expected {expected_merged}"
            );
            for j in frame.sinks..frame.sinks + frame.summary_slots {
                let w = state.slot_weight[j * 2 + hkv];
                let b = state.slot_bias[j * 2 + hkv];
                assert!(w >= 1.0);
                assert!((b - w.ln()).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn rotary_only_reattention_leaves_nope_bit_exact_and_preserves_rel_dot_871() {
        let hd = 256usize;
        let rope_dim = 64usize;
        let inv_freq: Vec<f32> = (0..32)
            .map(|i| 1.0f32 / 1_000_000.0f32.powf((2 * i) as f32 / 64.0))
            .collect();
        let mut q_raw = vec![0.0f32; hd];
        let mut k_raw = vec![0.0f32; hd];
        for d in 0..hd {
            q_raw[d] = ((d * 17 + 5) % 41) as f32 * 0.04 - 0.8;
            k_raw[d] = ((d * 23 + 11) % 37) as f32 * 0.04 - 0.7;
        }
        // Logical positions: k at 1800, q at 2150 -> relative dist 350.
        let mut k_orig = k_raw.clone();
        let mut q_orig = q_raw.clone();
        apply_rotary_only_reattention_f32(&mut k_orig, rope_dim, &inv_freq, 1800.0);
        apply_rotary_only_reattention_f32(&mut q_orig, rope_dim, &inv_freq, 2150.0);

        // NoPE dims [64..256) must be bit-exact equal to k_raw!
        for d in rope_dim..hd {
            assert_eq!(k_orig[d].to_bits(), k_raw[d].to_bits());
        }

        // Shift window left by H = 512: k moves 1800 -> 1288, q moves 2150 -> 1638.
        let mut k_shifted = k_orig.clone();
        let mut q_shifted = q_raw.clone();
        apply_rotary_only_reattention_f32(&mut k_shifted, rope_dim, &inv_freq, -512.0);
        apply_rotary_only_reattention_f32(&mut q_shifted, rope_dim, &inv_freq, 1638.0);

        // NoPE dims STILL bit-exact untouched after ReAttention!
        for d in rope_dim..hd {
            assert_eq!(k_shifted[d].to_bits(), k_orig[d].to_bits());
        }

        // Relative dot product q^T k is preserved!
        let dot_orig: f64 = q_orig
            .iter()
            .zip(k_orig.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let dot_shifted: f64 = q_shifted
            .iter()
            .zip(k_shifted.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        assert!(
            (dot_orig - dot_shifted).abs() < 1e-4,
            "ReAttention dot mismatch: orig={dot_orig} vs shifted={dot_shifted}"
        );

        // Pure NoPE (`rope_dim == 0`, Inkling-2-Mini Global): EVERY bit untouched!
        let mut k_ink2 = k_raw.clone();
        apply_rotary_only_reattention_f32(&mut k_ink2, 0, &inv_freq, -512.0);
        for d in 0..hd {
            assert_eq!(k_ink2[d].to_bits(), k_raw[d].to_bits());
        }
    }

    #[test]
    fn log_multiplicity_bias_matches_unmerged_duplicates_exactly_871() {
        // 1 unique token + 7 identical copies of a second token = 8 unmerged tokens.
        // Compressed to 2 tokens with weights [1, 7] and slot_bias [0.0, ln(7)].
        let hd = 16usize;
        let q: Vec<f32> = (0..hd).map(|d| ((d as f32) * 0.13).sin()).collect();
        let k0: Vec<f32> = (0..hd).map(|d| ((d as f32) * 0.21 + 0.5).cos()).collect();
        let v0: Vec<f32> = (0..hd).map(|d| (d as f32) * 0.05 + 0.2).collect();
        let k1: Vec<f32> = (0..hd).map(|d| ((d as f32) * 0.17 - 0.3).sin()).collect();
        let v1: Vec<f32> = (0..hd).map(|d| -(d as f32) * 0.04 + 0.9).collect();

        let mut k_full = Vec::new();
        let mut v_full = Vec::new();
        k_full.extend_from_slice(&k0);
        v_full.extend_from_slice(&v0);
        for _ in 0..7 {
            k_full.extend_from_slice(&k1);
            v_full.extend_from_slice(&v1);
        }

        let mut k_merged = Vec::new();
        let mut v_merged = Vec::new();
        k_merged.extend_from_slice(&k0);
        v_merged.extend_from_slice(&v0);
        k_merged.extend_from_slice(&k1);
        v_merged.extend_from_slice(&v1);
        let bias = [0.0f32, 7.0f32.ln()];

        let scale = 1.0f32 / (hd as f32).sqrt();
        let out_full =
            attention_with_slot_bias_f64_ref(&q, &k_full, &v_full, None, 8, 1, 1, hd, scale);
        let out_merged = attention_with_slot_bias_f64_ref(
            &q,
            &k_merged,
            &v_merged,
            Some(&bias),
            2,
            1,
            1,
            hd,
            scale,
        );
        let max_err = out_full
            .iter()
            .zip(out_merged.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-6,
            "log(w_j) biased attention must match unmerged exact softmax: max_err={max_err}"
        );
    }

    #[test]
    fn frame_validate_rejects_overflow_and_i32_out_of_range_887() {
        // Exact `#887` wraparound witness: `(usize::MAX, 1, 1, 1)` MUST be rejected (never wrap to 2).
        let wrap_witness = BoundedMergeFrame {
            sinks: usize::MAX,
            summary_slots: 1,
            recent_window: 1,
            headroom: 1,
        };
        assert!(wrap_witness.checked_capacity().is_none());
        assert!(wrap_witness.checked_phys_cap().is_none());
        assert!(wrap_witness.validate().is_err());

        // Headroom `+ 16` boundary overflow (`i32::MAX - 15` fits capacity, overflows `i32::MAX` after `+ 16`).
        let near_i32 = BoundedMergeFrame {
            sinks: i32::MAX as usize - 18,
            summary_slots: 1,
            recent_window: 1,
            headroom: 1,
        };
        assert_eq!(near_i32.checked_capacity(), Some(i32::MAX as usize - 15));
        assert_eq!(near_i32.checked_phys_cap(), Some(i32::MAX as usize + 1));
        assert!(near_i32.validate().is_err());

        // Exact `i32::MAX` physical capacity passes `validate()`.
        let exact_i32 = BoundedMergeFrame {
            sinks: i32::MAX as usize - 19,
            summary_slots: 1,
            recent_window: 1,
            headroom: 1,
        };
        assert_eq!(exact_i32.checked_phys_cap(), Some(i32::MAX as usize));
        assert!(exact_i32.validate().is_ok());

        // Default canonical frame passes cleanly.
        let def = BoundedMergeFrame::default();
        assert!(def.validate().is_ok());
        assert_eq!(def.checked_capacity(), Some(2112));
        assert_eq!(def.checked_phys_cap(), Some(2128));
    }

    #[test]
    fn cpu_ref_compaction_timing_matches_lean_step_occ_887() {
        // Matches Lean `boundedMergeStepOcc defaultBoundedMergeFrame` at every single token:
        // token 2111 -> eff_pos = 2111 (0 compactions)
        // token 2112 -> eff_pos = 1600 (1 compaction, immediate post-append)
        // token 2113 -> eff_pos = 1601 (1 compaction)
        let frame = BoundedMergeFrame {
            sinks: 8,
            summary_slots: 16,
            recent_window: 8,
            headroom: 8,
        };
        assert_eq!(frame.capacity(), 40);
        assert_eq!(frame.post_compact_occ(), 32);

        let inv_freq = vec![1.0f32; 4];
        let mut state = BoundedMergeCpuRef::new(frame, 1, 8, 8);
        let k = vec![1.0f32; 8];
        let v = vec![0.5f32; 8];

        let mut lean_occ = 0usize;
        for t in 1..=90usize {
            state.append_token(&k, &v, &inv_freq);
            lean_occ = if lean_occ + 1 < frame.capacity() {
                lean_occ + 1
            } else {
                frame.post_compact_occ()
            };
            assert_eq!(
                state.eff_pos, lean_occ,
                "token {t}: Rust eff_pos={} != Lean boundedMergeStepOcc={lean_occ}",
                state.eff_pos
            );
            assert!(state.eff_pos < frame.capacity());
        }
        // Check exact canonical `2111 -> 1600 -> 1601` boundary on `BoundedMergeFrame::default()`!
        let def = BoundedMergeFrame::default();
        let mut big = BoundedMergeCpuRef::new(def, 1, 2, 0);
        let k2 = [1.0f32, 0.0f32];
        let v2 = [0.0f32, 1.0f32];
        for _ in 0..2111 {
            big.append_token(&k2, &v2, &[]);
        }
        assert_eq!(big.eff_pos, 2111);
        assert_eq!(big.compactions, 0);
        big.append_token(&k2, &v2, &[]);
        assert_eq!(big.eff_pos, 1600);
        assert_eq!(big.compactions, 1);
        big.append_token(&k2, &v2, &[]);
        assert_eq!(big.eff_pos, 1601);
        assert_eq!(big.compactions, 1);
    }

    #[test]
    fn frame_validate_enforces_cuda_grid_y_envelope_894() {
        let max_gy = CUDA_MAX_GRID_YZ as usize; // 65,535
        assert_eq!(max_gy, 65_535);

        // `summary_slots` (`M`) boundary: 65,535 passes, 65,536 rejected before allocation.
        assert!(BoundedMergeFrame {
            sinks: 64,
            summary_slots: max_gy,
            recent_window: 512,
            headroom: 512,
        }
        .validate()
        .is_ok());
        assert!(BoundedMergeFrame {
            sinks: 64,
            summary_slots: max_gy + 1,
            recent_window: 512,
            headroom: 512,
        }
        .validate()
        .is_err());

        // `recent_window` (`W`) boundary (#894 witness): 65,535 passes, 65,536 rejected.
        assert!(BoundedMergeFrame {
            sinks: 64,
            summary_slots: 1024,
            recent_window: max_gy,
            headroom: 512,
        }
        .validate()
        .is_ok());
        assert!(BoundedMergeFrame {
            sinks: 64,
            summary_slots: 1024,
            recent_window: max_gy + 1,
            headroom: 512,
        }
        .validate()
        .is_err());

        // `ceil(headroom / 8)` boundary: `65,535 * 8 = 524,280` passes, `524,281` rejected.
        assert!(BoundedMergeFrame {
            sinks: 64,
            summary_slots: 1024,
            recent_window: 512,
            headroom: max_gy * 8,
        }
        .validate()
        .is_ok());
        assert!(BoundedMergeFrame {
            sinks: 64,
            summary_slots: 1024,
            recent_window: 512,
            headroom: max_gy * 8 + 1,
        }
        .validate()
        .is_err());
    }

    #[test]
    fn q4_int8_fp16_scale_requant_error_bound_cpu_893() {
        // CPU regression test (runs in default CI!) verifying BOTH `#888`/`#893` coordinates:
        // K[0]=127, K[32]=127, K[64]=100, K[65]=120, scale=1.0, delta_pos=-512.
        fn f32_to_f16_rne(x: f32) -> f32 {
            let bits = x.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32;
            let frac = bits & 0x7F_FFFF;
            let new_exp = exp - 127 + 15;
            let rem = frac & 0x1FFF;
            let mut mant = (frac >> 13) as u16;
            if rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0) {
                mant += 1;
            }
            let h = if mant >= 0x400 {
                sign | (((new_exp + 1) as u16) << 10)
            } else {
                sign | ((new_exp as u16) << 10) | mant
            };
            let s = ((h & 0x8000) as u32) << 16;
            let e = (((h >> 10) & 0x1F) as i32 - 15 + 127) as u32;
            let f = (h & 0x03FF) as u32;
            f32::from_bits(s | (e << 23) | (f << 13))
        }

        let inv_freq: Vec<f32> = (0..32)
            .map(|i| 1.0f32 / 1_000_000.0f32.powf((2 * i) as f32 / 64.0))
            .collect();
        let mut k = vec![0.0f32; 256];
        k[0] = 127.0;
        k[32] = 127.0;
        k[64] = 100.0;
        k[65] = 120.0;
        apply_rotary_only_reattention_f32(&mut k, 64, &inv_freq, -512.0);
        // NoPE dims are bit-exact in FP32 staging
        assert_eq!(k[64].to_bits(), 100.0f32.to_bits());
        assert_eq!(k[65].to_bits(), 120.0f32.to_bits());

        let kmax = k.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
        let s_ideal = kmax / 127.0;
        let s_saved = f32_to_f16_rne(s_ideal);
        let delta_s = (s_saved - s_ideal).abs();
        assert_eq!(s_saved, 1102.0f32 / 1024.0); // exact FP16 1.076171875

        let quant = |v: f32| -> i8 { (v * (127.0 / kmax)).clamp(-127.0, 127.0).round() as i8 };
        let q64 = quant(k[64]);
        let q65 = quant(k[65]);
        assert_eq!(q64, 93);
        assert_eq!(q65, 111);

        let err64_saved = ((q64 as f32) * s_saved - 100.0).abs();
        let err65_pre = ((q65 as f32) * s_ideal - 120.0).abs();
        let err65_saved = ((q65 as f32) * s_saved - 120.0).abs();

        // K[64]=100 stays within half-LSB of saved scale; K[65]=120 stays within half-LSB before
        // FP16 scale rounding, EXCEEDS 0.5*s_saved after rounding, and strictly obeys the exact
        // triangle bound `0.5 * s_ideal + |q| * |s_saved - s_ideal|` (#893).
        assert!(err64_saved <= 0.5 * s_saved);
        assert!(err65_pre <= 0.5 * s_ideal);
        assert!(err65_saved > 0.5 * s_saved);
        assert!(err64_saved <= 0.5 * s_ideal + (q64.unsigned_abs() as f32) * delta_s + 1e-6);
        assert!(err65_saved <= 0.5 * s_ideal + (q65.unsigned_abs() as f32) * delta_s + 1e-6);
    }
}
