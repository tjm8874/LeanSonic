//! Clean-room Bounded-VRAM `O(1)` Sparse KV Offload (`BasinKV` / `OasisKV`, Issue #422).
//!
//! Keeps a fixed-size GPU KV working set `W = Sinks + Sparse + Local` (default `W = 2,048`
//! tokens per Global Full-Attention slot, independent of context length `L`), while offloading
//! historical KV blocks to bounded Host RAM (`INT8` default or `WHT-INT4` opt-in) indexed by
//! a compact `SphereIndex` (`WHT-INT4` centroid + `(r_rope, r_nope)` subspace radii with
//! Partial-RoPE weight `alpha = 0.25`) and `b + 1` 1-Hop successor propagation.
//!
//! Formal invariants proven in `spec/LeanSonic/Proofs/BasinKv.lean`:
//! - `active_gpu_tokens_bounded_o1`: `min(L, |Sinks| + |Sparse| + |Local|) <= W`
//! - `one_hop_preserves_length`, `one_hop_monotone`, `one_hop_promotes_successor`
//! - `wht_int4_d256_bytes` (`132 B/vec`), `wht_int4_d128_bytes` (`68 B/vec`)

/// Default fixed GPU working set (`W = 2,048` tokens/head, `BasinKv.lean` SSOT).
pub const DEFAULT_WORKING_SET: usize = crate::generated_spec::BASIN_KV_DEFAULT_WORKING_SET_SSOT;
/// Default Sink tokens kept permanently resident at positions `[0 .. sinks)` (`BasinKv.lean` SSOT).
pub const DEFAULT_SINKS: usize = crate::generated_spec::BASIN_KV_DEFAULT_SINKS_SSOT;
/// Default Local window for Inkling-2-Mini (`1,024` covers 100% of `kExtent = 1024` relative bias, `BasinKv.lean` SSOT).
pub const DEFAULT_INK2_LOCAL_WINDOW: usize =
    crate::generated_spec::BASIN_KV_DEFAULT_INK2_LOCAL_WINDOW_SSOT;
/// Default fixed GPU working set for Qwen3.8-Flash-Next (`1,920 = 128 Sinks + 44 * 32 Sparse + 384 Local`, `BasinKv.lean` SSOT).
/// Verified `2/2 PASS` on 128K Long Needle (`MARSH-527`, `CORAL-841`) while keeping `QSA KV VRAM = 96 MiB` O(1).
pub const DEFAULT_Q38_WORKING_SET: usize =
    crate::generated_spec::BASIN_KV_DEFAULT_Q38_WORKING_SET_SSOT;
/// Default Local window for Qwen3.8-Flash-Next (`384` tokens, `BasinKv.lean` SSOT).
pub const DEFAULT_Q38_LOCAL_WINDOW: usize =
    crate::generated_spec::BASIN_KV_DEFAULT_Q38_LOCAL_WINDOW_SSOT;
/// Default sparse block granularity (`32` tokens/block, `BasinKv.lean` SSOT).
pub const DEFAULT_BLOCK_SIZE: usize = crate::generated_spec::BASIN_KV_DEFAULT_BLOCK_SIZE_SSOT;
/// Default Partial-RoPE / NoPE subspace radius weight (`alpha = 0.25`).
pub const DEFAULT_ALPHA: f32 = 0.25;
/// Default Host RAM offload budget (`8 GiB`, `BasinKv.lean` SSOT).
pub const DEFAULT_HOST_BUDGET_BYTES: usize =
    crate::generated_spec::BASIN_KV_DEFAULT_HOST_BUDGET_BYTES_SSOT;
/// Maximum fraction of `working_set` (`W`) that `AuthorityKV` (`#697`, `arXiv:2612.14376`)
/// may pin for `Protected` (`system`/`developer`) spans: `1/4` (`<= 25%` of `W`, `BasinKv.lean` SSOT).
pub const AUTHORITY_MAX_PROTECTED_FRAC_DEN: usize =
    crate::generated_spec::BASIN_KV_AUTHORITY_MAX_PROTECTED_FRAC_DEN_SSOT;

/// Chat-role authority tier for `AuthorityKV` (`arXiv:2612.14376`, Issue `#697`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuthorityTier {
    /// Highest-authority instruction roles (`system`, `developer`): pinned against eviction
    /// up to `W / 4` (`<= 25%` of working set `W`).
    Protected,
    /// Standard conversational roles (`user`, `assistant`, `model`): normal SphereIndex scoring.
    Normal,
    /// Low-authority external/tool outputs (`tool`, `function`): evicted strictly before
    /// `Normal` and `Protected` blocks under sparse-budget pressure.
    Demoted,
}

impl AuthorityTier {
    /// Classify an OpenAI / ChatML role string into an [`AuthorityTier`].
    #[inline]
    pub fn from_role(role: &str) -> Self {
        match role.trim().to_ascii_lowercase().as_str() {
            "system" | "developer" => Self::Protected,
            "tool" | "function" => Self::Demoted,
            _ => Self::Normal,
        }
    }
}

/// Half-open prompt token span `[start, end)` tagged with its [`AuthorityTier`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoleSpan {
    pub start: usize,
    pub end: usize,
    pub tier: AuthorityTier,
}

/// Per-block authority classification derived from chat [`RoleSpan`]s (`#697`).
///
/// Enforces the `<= 25%` of `W` safe cap (`max_protected_blocks = (W / 4) / block_size`)
/// proven in `spec/LeanSonic/Proofs/BasinKv.lean` (`authority_kv_protected_non_eviction_and_capacity_697`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthorityKvMask {
    pub block_size: usize,
    pub max_protected_blocks: usize,
    /// Sorted, deduplicated block indices overlapping at least one `Protected` token.
    protected_blocks: Vec<usize>,
    /// Sorted, deduplicated block indices whose covered tokens are purely `Demoted`.
    demoted_blocks: Vec<usize>,
}

impl AuthorityKvMask {
    /// Build an `AuthorityKvMask` from token-level [`RoleSpan`]s for working set `working_set`
    /// and sparse block granularity `block_size`.
    pub fn from_role_spans(spans: &[RoleSpan], working_set: usize, block_size: usize) -> Self {
        let bs = block_size.max(1);
        let max_protected_blocks = crate::generated_low_ir::basin_max_protected_blocks_r2_ir(
            working_set as u64,
            bs as u64,
        ) as usize;

        let max_end = spans.iter().map(|s| s.end).max().unwrap_or(0);
        let n_blocks = max_end.div_ceil(bs);
        let mut has_protected = vec![false; n_blocks];
        let mut has_normal = vec![false; n_blocks];
        let mut has_demoted = vec![false; n_blocks];

        for span in spans {
            if span.start >= span.end {
                continue;
            }
            let b0 = span.start / bs;
            let b1 = (span.end - 1) / bs;
            for blk in b0..=b1 {
                match span.tier {
                    AuthorityTier::Protected => has_protected[blk] = true,
                    AuthorityTier::Normal => has_normal[blk] = true,
                    AuthorityTier::Demoted => has_demoted[blk] = true,
                }
            }
        }

        let mut protected_blocks = Vec::new();
        let mut demoted_blocks = Vec::new();
        for blk in 0..n_blocks {
            if has_protected[blk] {
                protected_blocks.push(blk);
            } else if has_demoted[blk] && !has_normal[blk] {
                demoted_blocks.push(blk);
            }
        }

        Self {
            block_size: bs,
            max_protected_blocks,
            protected_blocks,
            demoted_blocks,
        }
    }

    #[inline]
    pub fn is_protected_block(&self, blk: usize) -> bool {
        self.protected_blocks.binary_search(&blk).is_ok()
    }

    #[inline]
    pub fn is_demoted_block(&self, blk: usize) -> bool {
        self.demoted_blocks.binary_search(&blk).is_ok()
    }

    /// Candidate `Protected` blocks in `[sink_blocks .. cand_end)`, strictly capped to
    /// `min(k_keep, self.max_protected_blocks)`.
    pub fn capped_protected_candidates(
        &self,
        sink_blocks: usize,
        cand_end: usize,
        k_keep: usize,
    ) -> Vec<usize> {
        let cap = crate::generated_low_ir::basin_capped_protected_count_r2_ir(
            k_keep as u64,
            self.max_protected_blocks as u64,
        ) as usize;
        self.protected_blocks
            .iter()
            .copied()
            .filter(|&blk| blk >= sink_blocks && blk < cand_end)
            .take(cap)
            .collect()
    }
}

/// Host RAM KV quantization format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostKvFormat {
    /// Symmetric per-(token, head) INT8 + FP32 scale (`D + 4` B/vec).
    Int8,
    /// Orthogonal WHT + symmetric per-(token, head) INT4 + FP32 scale (`D / 2 + 4` B/vec).
    WhtInt4,
}

/// Configuration for opt-in `O(1)` Bounded-VRAM Sparse KV Offload (`--sparse-kv`).
#[derive(Clone, Copy, Debug)]
pub struct BasinKvConfig {
    pub enabled: bool,
    pub working_set: usize,
    pub sinks: usize,
    pub local_window: usize,
    pub block_size: usize,
    pub alpha: f32,
    pub host_format: HostKvFormat,
    pub host_budget_bytes: usize,
}

impl BasinKvConfig {
    /// Inkling-2-Mini default (`W = 2048 = 128 Sinks + 28 * 32 Sparse + 1024 Local`).
    pub fn ink2_default(enabled: bool) -> Self {
        Self {
            enabled,
            working_set: DEFAULT_WORKING_SET,
            sinks: DEFAULT_SINKS,
            local_window: DEFAULT_INK2_LOCAL_WINDOW,
            block_size: DEFAULT_BLOCK_SIZE,
            alpha: DEFAULT_ALPHA,
            host_format: HostKvFormat::Int8,
            host_budget_bytes: DEFAULT_HOST_BUDGET_BYTES,
        }
    }

    /// Qwen3.8-Flash-Next default (`W = 1920 = 128 Sinks + 44 * 32 Sparse + 384 Local`, `BasinKv.lean` SSOT).
    /// Matches `q38BasinKvDefaultLayoutR2` so wide prefill chunks and decode tokens stay within the
    /// exact `O(1)` BasinKV working set.
    pub fn q38_default(enabled: bool) -> Self {
        Self {
            enabled,
            working_set: DEFAULT_Q38_WORKING_SET,
            sinks: DEFAULT_SINKS,
            local_window: DEFAULT_Q38_LOCAL_WINDOW,
            block_size: DEFAULT_BLOCK_SIZE,
            alpha: DEFAULT_ALPHA,
            host_format: HostKvFormat::Int8,
            host_budget_bytes: DEFAULT_HOST_BUDGET_BYTES,
        }
    }

    fn apply_env_overrides(mut cfg: Self) -> Self {
        if let Ok(v) = std::env::var("LEANSONIC_SPARSE_KV_W") {
            if let Ok(w) = v.parse::<usize>() {
                cfg.working_set = crate::generated_low_ir::basin_env_align_working_set_r2_ir(
                    w as u64,
                    cfg.sinks as u64,
                    cfg.local_window as u64,
                    cfg.block_size as u64,
                ) as usize;
            }
        }
        if let Ok(v) = std::env::var("LEANSONIC_SPARSE_KV_ALPHA") {
            if let Ok(a) = v.parse::<f32>() {
                if a.is_finite() && a >= 0.0 {
                    cfg.alpha = a;
                }
            }
        }
        if let Ok(v) = std::env::var("LEANSONIC_SPARSE_KV_HOST_FORMAT") {
            if v.eq_ignore_ascii_case("wht4") || v.eq_ignore_ascii_case("wht-int4") {
                cfg.host_format = HostKvFormat::WhtInt4;
            }
        }
        if std::env::var("LEANSONIC_SPARSE_KV_WHT4").is_ok_and(|v| v == "1") {
            cfg.host_format = HostKvFormat::WhtInt4;
        }
        if let Ok(v) = std::env::var("LEANSONIC_SPARSE_KV_BUDGET_MIB") {
            if let Ok(mib) = v.parse::<usize>() {
                cfg.host_budget_bytes = mib.saturating_mul(1024 * 1024);
            }
        }
        cfg
    }

    /// Parse opt-in configuration from `LEANSONIC_SPARSE_KV*` environment variables (Inkling-2-Mini).
    pub fn from_env_ink2() -> Self {
        let enabled = std::env::var("LEANSONIC_SPARSE_KV")
            .ok()
            .is_some_and(|v| v != "0" && !v.is_empty() && !v.eq_ignore_ascii_case("false"));
        Self::apply_env_overrides(Self::ink2_default(enabled))
    }

    /// Parse opt-in configuration from `LEANSONIC_SPARSE_KV*` environment variables (Qwen3.8-Flash-Next).
    pub fn from_env_q38() -> Self {
        let enabled = std::env::var("LEANSONIC_SPARSE_KV")
            .ok()
            .is_some_and(|v| v != "0" && !v.is_empty() && !v.eq_ignore_ascii_case("false"));
        Self::apply_env_overrides(Self::q38_default(enabled))
    }

    /// Number of sparse blocks that fit in the fixed GPU working set `W` (Lean SSOT zero/overflow-safe).
    #[inline]
    pub fn sparse_blocks(&self) -> usize {
        crate::generated_low_ir::basin_sparse_blocks_r2_ir(
            self.working_set as u64,
            self.sinks as u64,
            self.local_window as u64,
            self.block_size as u64,
        ) as usize
    }

    /// Total fixed GPU working-set tokens `|Sinks| + |Sparse| + |Local| <= W` (Lean SSOT zero/overflow-safe).
    #[inline]
    pub fn working_set_tokens(&self) -> usize {
        crate::generated_low_ir::basin_working_set_tokens_r2_ir(
            self.working_set as u64,
            self.sinks as u64,
            self.local_window as u64,
            self.block_size as u64,
        ) as usize
    }

    /// Effective GPU KV occupancy `min(context_len, working_set_tokens)` (Lean SSOT O(1) bound).
    #[inline]
    pub fn active_gpu_tokens(&self, context_len: usize) -> usize {
        crate::generated_low_ir::basin_active_gpu_tokens_r2_ir(
            context_len as u64,
            self.working_set_tokens() as u64,
        ) as usize
    }

    /// Bytes per vector in Host RAM (`D + 4` for INT8, `D / 2 + 4` for WHT-INT4, Lean SSOT).
    #[inline]
    pub fn host_vec_bytes(&self, head_dim: usize) -> usize {
        crate::generated_low_ir::basin_host_vec_bytes_r2_ir(
            head_dim as u64,
            matches!(self.host_format, HostKvFormat::WhtInt4),
        ) as usize
    }
}

/// Exact IEEE-754 `nextafterf(x, -inf)` in pure Rust `std`.
#[inline]
pub fn nextafter_neg_inf(x: f32) -> f32 {
    if x.is_nan() || x == f32::NEG_INFINITY {
        return x;
    }
    if x == 0.0 {
        return -f32::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f32::from_bits(bits - 1)
    } else {
        f32::from_bits(bits + 1)
    }
}

/// Zero-VRAM 1-Hop successor propagation (`score'[b + 1] = max(score[b + 1], nextafter(score[b], -inf))`).
///
/// Sweeps right-to-left (`b = n-2 ..= 0`) so each block `b` propagates strictly 1 hop to `b + 1`
/// (preventing multi-hop cascading), matching `BasinKv.lean`'s `propagateOneHop`.
pub fn propagate_one_hop_f32(scores: &mut [f32]) {
    if scores.len() < 2 {
        return;
    }
    for b in (0..scores.len() - 1).rev() {
        let boosted = nextafter_neg_inf(scores[b]);
        if boosted > scores[b + 1] {
            scores[b + 1] = boosted;
        }
    }
}

/// Orthonormal Walsh-Hadamard Transform (`1 / sqrt(N)` scaled, self-inverse) for any power-of-2 `N`.
#[inline]
pub fn fwht_orthonormal(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two() && n >= 2);
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let u = x[j];
                let v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
    let inv_sqrt = 1.0f32 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= inv_sqrt;
    }
}

/// Pack symmetric 4-bit signed values `[-7..=7]` (stored as `q + 8` in `1..=15`) into `D / 2` bytes.
#[inline]
fn quantize_sym_i4(src: &[f32], out_packed: &mut [u8]) -> f32 {
    let mut amax = 0.0f32;
    for &v in src {
        amax = amax.max(v.abs());
    }
    if !amax.is_finite() || amax <= 1e-30 {
        out_packed.fill(0x88);
        return 0.0;
    }
    let scale = amax / 7.0;
    let inv = 7.0 / amax;
    for (i, dst) in out_packed.iter_mut().enumerate() {
        let q0 = (src[2 * i] * inv).round().clamp(-7.0, 7.0) as i32 + 8;
        let q1 = (src[2 * i + 1] * inv).round().clamp(-7.0, 7.0) as i32 + 8;
        *dst = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
    }
    scale
}

/// Dot product of `q_wht` (`[D]`) with a packed symmetric INT4 centroid (`[D / 2]`, `scale`).
#[inline]
fn dot_f32_sym_i4(q: &[f32], packed: &[u8], scale: f32) -> f32 {
    if scale == 0.0 {
        return 0.0;
    }
    let mut acc = 0.0f32;
    for (i, &byte) in packed.iter().enumerate() {
        let c0 = ((byte & 0x0F) as i32 - 8) as f32;
        let c1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
        acc += q[2 * i] * c0 + q[2 * i + 1] * c1;
    }
    acc * scale
}

/// Compact `SphereIndex` entry for one `(block, kv_head)` (`D/2 + 12` bytes).
#[derive(Clone, Debug)]
pub struct SphereBlock {
    /// WHT-rotated symmetric INT4 centroid (`D / 2` bytes).
    pub centroid_q4: Vec<u8>,
    /// Centroid FP32 dequantization scale.
    pub centroid_scale: f32,
    /// Bounding-sphere radius in the RoPE subspace `[0 .. rope_dim)`.
    pub r_rope: f32,
    /// Bounding-sphere radius in the NoPE subspace `[rope_dim .. head_dim)`.
    pub r_nope: f32,
}

impl SphereBlock {
    /// Build a `SphereBlock` from `keys` (`block_size` vectors of length `head_dim`),
    /// splitting subspace radii at `rope_dim` (`0` for Inkling-2-Mini pure NoPE Global far-attn,
    /// `64` for Qwen3.8 Partial-RoPE `D = 256`).
    pub fn build(keys: &[&[f32]], head_dim: usize, rope_dim: usize) -> Self {
        let mut centroid = vec![0.0f32; head_dim];
        let inv_n = if keys.is_empty() {
            0.0
        } else {
            1.0 / (keys.len() as f32)
        };
        for k in keys {
            for (c, &v) in centroid.iter_mut().zip(k.iter()) {
                *c += v;
            }
        }
        for c in &mut centroid {
            *c *= inv_n;
        }
        let mut r_rope = 0.0f32;
        let mut r_nope = 0.0f32;
        for k in keys {
            let mut d2_rope = 0.0f32;
            for i in 0..rope_dim.min(head_dim) {
                let d = k[i] - centroid[i];
                d2_rope += d * d;
            }
            let mut d2_nope = 0.0f32;
            for i in rope_dim.min(head_dim)..head_dim {
                let d = k[i] - centroid[i];
                d2_nope += d * d;
            }
            r_rope = r_rope.max(d2_rope.sqrt());
            r_nope = r_nope.max(d2_nope.sqrt());
        }
        fwht_orthonormal(&mut centroid);
        let mut centroid_q4 = vec![0u8; head_dim / 2];
        let centroid_scale = quantize_sym_i4(&centroid, &mut centroid_q4);
        Self {
            centroid_q4,
            centroid_scale,
            r_rope,
            r_nope,
        }
    }

    /// Score this block against WHT-rotated query `q_wht` and subspace norms `(q_rope_norm, q_nope_norm)`.
    #[inline]
    pub fn score(&self, q_wht: &[f32], q_rope_norm: f32, q_nope_norm: f32, alpha: f32) -> f32 {
        let center_dot = dot_f32_sym_i4(q_wht, &self.centroid_q4, self.centroid_scale);
        center_dot + alpha * (q_rope_norm * self.r_rope + q_nope_norm * self.r_nope)
    }
}

/// Pure-Rust IEEE-754 binary16 -> f32 conversion.
#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Pure-Rust f32 -> BF16 conversion (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xFF;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 && frac != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Pure-Rust IEEE-754 binary16 -> f32 conversion.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1F;
    let frac = (h as u32) & 0x03FF;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal binary16
            let mut e = 127 - 14;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Pure-Rust f32 -> IEEE-754 binary16 conversion (round-to-nearest-even).
#[inline]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        if frac != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = 1u32 << (shift - 1);
        let rounded = (mant + half + ((mant >> shift) & 1) - 1) >> shift;
        return sign | (rounded as u16);
    }
    let rounded = frac + 0x0000_0FFF + ((frac >> 13) & 1);
    if rounded >= 0x0080_0000 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Per-Global-slot Host RAM KV store + `SphereIndex` for `O(1)` Bounded-VRAM Sparse KV.
pub struct BasinKvHostSlot {
    pub cfg: BasinKvConfig,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub total_tokens: usize,
    /// Quantized K payloads (`INT8`: `n_kv * head_dim` B/tok, `WHT-INT4`: `n_kv * head_dim / 2` B/tok).
    k_codes: Vec<u8>,
    /// Quantized V payloads.
    v_codes: Vec<u8>,
    /// Per-(token, kv_head) FP32 scales (`n_kv` floats/tok).
    k_scales: Vec<f32>,
    v_scales: Vec<f32>,
    /// `SphereIndex`: `[n_blocks * n_kv]` indexed as `block * n_kv + h`.
    sphere_blocks: Vec<SphereBlock>,
    /// Rolling scratch for building the next `block_size`-token `SphereBlock` (`[block_size * n_kv * head_dim]`).
    pending_k_f32: Vec<f32>,
    pending_count: usize,
    /// Optional `AuthorityKV` role-span mask (`#697`). `None` preserves the exact 0-ULP default path.
    authority_mask: Option<AuthorityKvMask>,
}

impl BasinKvHostSlot {
    pub fn new(mut cfg: BasinKvConfig, n_kv: usize, head_dim: usize, rope_dim: usize) -> Self {
        // Normalize `block_size` to `>= 1` at construction so allocation, append, selection,
        // and working-set materialization all agree with Lean's `Nat.max blockSize 1` (`#1060`).
        cfg.block_size = cfg.block_size.max(1);
        Self {
            cfg,
            n_kv,
            head_dim,
            rope_dim,
            total_tokens: 0,
            k_codes: Vec::new(),
            v_codes: Vec::new(),
            k_scales: Vec::new(),
            v_scales: Vec::new(),
            sphere_blocks: Vec::new(),
            pending_k_f32: vec![0.0f32; cfg.block_size * n_kv * head_dim],
            pending_count: 0,
            authority_mask: None,
        }
    }

    /// Clear stored tokens when resetting a sequence.
    pub fn reset(&mut self) {
        self.total_tokens = 0;
        self.k_codes.clear();
        self.v_codes.clear();
        self.k_scales.clear();
        self.v_scales.clear();
        self.sphere_blocks.clear();
        self.pending_count = 0;
        self.authority_mask = None;
    }

    /// Attach chat-role [`RoleSpan`]s for `AuthorityKV` (`#697`) eviction protection.
    /// Passing an empty slice clears the mask (restoring the exact `0-ULP` default path).
    pub fn set_authority_role_spans(&mut self, spans: &[RoleSpan]) {
        if spans.is_empty() {
            self.authority_mask = None;
        } else {
            self.authority_mask = Some(AuthorityKvMask::from_role_spans(
                spans,
                self.cfg.working_set,
                self.cfg.block_size,
            ));
        }
    }

    /// Current Host RAM footprint in bytes (codes + scales + `SphereIndex`).
    pub fn host_bytes_used(&self) -> usize {
        let code_bytes = self.k_codes.len() + self.v_codes.len();
        let scale_bytes = (self.k_scales.len() + self.v_scales.len()) * 4;
        let idx_bytes = self.sphere_blocks.len() * (self.head_dim / 2 + 12);
        code_bytes + scale_bytes + idx_bytes
    }

    /// Bytes per `(token, kv_head)` code payload.
    #[inline]
    fn head_code_bytes(&self) -> usize {
        match self.cfg.host_format {
            HostKvFormat::Int8 => self.head_dim,
            HostKvFormat::WhtInt4 => self.head_dim / 2,
        }
    }

    /// Append `n_toks` FP16 rows (`[n_toks, n_kv * head_dim]`) into Host RAM and update `SphereIndex`.
    pub fn append_f16_rows(
        &mut self,
        k_f16: &[u16],
        v_f16: &[u16],
        n_toks: usize,
    ) -> Result<(), String> {
        let row_elems = self.n_kv * self.head_dim;
        debug_assert_eq!(k_f16.len(), n_toks * row_elems);
        debug_assert_eq!(v_f16.len(), n_toks * row_elems);

        let per_tok_code_bytes = self.n_kv * self.head_code_bytes();
        let add_bytes = n_toks * (2 * per_tok_code_bytes + 2 * self.n_kv * 4);
        if self.host_bytes_used().saturating_add(add_bytes) > self.cfg.host_budget_bytes {
            return Err(format!(
                "BasinKV host RAM budget exceeded ({} + {} > {} bytes)",
                self.host_bytes_used(),
                add_bytes,
                self.cfg.host_budget_bytes
            ));
        }

        self.k_codes.reserve(n_toks * per_tok_code_bytes);
        self.v_codes.reserve(n_toks * per_tok_code_bytes);
        self.k_scales.reserve(n_toks * self.n_kv);
        self.v_scales.reserve(n_toks * self.n_kv);

        let mut tmp_k = vec![0.0f32; self.head_dim];
        let mut tmp_v = vec![0.0f32; self.head_dim];
        let mut qbuf = vec![0u8; self.head_code_bytes()];

        for t in 0..n_toks {
            let row_off = t * row_elems;
            let pend_off = self.pending_count * row_elems;
            for h in 0..self.n_kv {
                let h_off = row_off + h * self.head_dim;
                for d in 0..self.head_dim {
                    let kf = f16_bits_to_f32(k_f16[h_off + d]);
                    let vf = f16_bits_to_f32(v_f16[h_off + d]);
                    tmp_k[d] = kf;
                    tmp_v[d] = vf;
                    self.pending_k_f32[pend_off + h * self.head_dim + d] = kf;
                }
                let ks = self.encode_vec(&mut tmp_k, &mut qbuf);
                self.k_codes.extend_from_slice(&qbuf);
                self.k_scales.push(ks);

                let vs = self.encode_vec(&mut tmp_v, &mut qbuf);
                self.v_codes.extend_from_slice(&qbuf);
                self.v_scales.push(vs);
            }
            self.total_tokens += 1;
            self.pending_count += 1;

            if self.pending_count == self.cfg.block_size {
                let mut refs: Vec<&[f32]> = Vec::with_capacity(self.cfg.block_size);
                for h in 0..self.n_kv {
                    refs.clear();
                    for bt in 0..self.cfg.block_size {
                        let start = (bt * self.n_kv + h) * self.head_dim;
                        refs.push(&self.pending_k_f32[start..start + self.head_dim]);
                    }
                    self.sphere_blocks.push(SphereBlock::build(
                        &refs,
                        self.head_dim,
                        self.rope_dim,
                    ));
                }
                self.pending_count = 0;
            }
        }
        Ok(())
    }

    #[inline]
    fn encode_vec(&self, vec: &mut [f32], out: &mut [u8]) -> f32 {
        match self.cfg.host_format {
            HostKvFormat::Int8 => {
                let mut amax = 0.0f32;
                for &v in vec.iter() {
                    amax = amax.max(v.abs());
                }
                if !amax.is_finite() || amax <= 1e-30 {
                    out.fill(0);
                    return 0.0;
                }
                let scale = amax / 127.0;
                let inv = 127.0 / amax;
                for (dst, &v) in out.iter_mut().zip(vec.iter()) {
                    *dst = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                }
                scale
            }
            HostKvFormat::WhtInt4 => {
                fwht_orthonormal(vec);
                quantize_sym_i4(vec, out)
            }
        }
    }

    #[inline]
    fn decode_vec_to_f16(&self, codes: &[u8], scale: f32, tmp: &mut [f32], out_f16: &mut [u16]) {
        if scale == 0.0 {
            out_f16.fill(0);
            return;
        }
        match self.cfg.host_format {
            HostKvFormat::Int8 => {
                for (dst, &c) in out_f16.iter_mut().zip(codes.iter()) {
                    *dst = f32_to_f16_bits((c as i8) as f32 * scale);
                }
            }
            HostKvFormat::WhtInt4 => {
                for (i, &byte) in codes.iter().enumerate() {
                    tmp[2 * i] = ((byte & 0x0F) as i32 - 8) as f32 * scale;
                    tmp[2 * i + 1] = (((byte >> 4) & 0x0F) as i32 - 8) as f32 * scale;
                }
                // WHT is self-inverse (orthonormal): applying FWHT recovers original space.
                fwht_orthonormal(tmp);
                for (dst, &v) in out_f16.iter_mut().zip(tmp.iter()) {
                    *dst = f32_to_f16_bits(v);
                }
            }
        }
    }

    /// Select up to `cfg.sparse_blocks()` historical block indices in `[sink_blocks .. cand_end)`
    /// using `SphereIndex` (`alpha`) + `b + 1` 1-Hop propagation, returned sorted chronologically.
    ///
    /// `q_per_kv_head`: `[n_kv]` query vectors (length `head_dim`), averaged across GQA group heads.
    pub fn select_top_k_blocks(
        &self,
        q_per_kv_head: &[Vec<f32>],
        total_tokens: usize,
        out_blocks: &mut Vec<usize>,
    ) {
        out_blocks.clear();
        let bs = self.cfg.block_size.max(1);
        let sink_blocks = self.cfg.sinks / bs;
        let cand_end = crate::generated_low_ir::basin_select_cand_end_r2_ir(
            total_tokens as u64,
            self.cfg.local_window as u64,
            self.cfg.block_size as u64,
            self.sphere_blocks.len() as u64,
            self.n_kv as u64,
        ) as usize;
        if cand_end <= sink_blocks {
            return;
        }
        let n_cand = cand_end - sink_blocks;
        let k_keep = self.cfg.sparse_blocks().min(n_cand);
        if k_keep == 0 {
            return;
        }

        // Precompute WHT-rotated query and subspace norms per KV head.
        let mut q_wht = vec![vec![0.0f32; self.head_dim]; self.n_kv];
        let mut q_rn = vec![0.0f32; self.n_kv];
        let mut q_nn = vec![0.0f32; self.n_kv];
        for h in 0..self.n_kv {
            let q = &q_per_kv_head[h];
            let mut r2 = 0.0f32;
            for &v in &q[..self.rope_dim.min(self.head_dim)] {
                r2 += v * v;
            }
            let mut n2 = 0.0f32;
            for &v in &q[self.rope_dim.min(self.head_dim)..self.head_dim] {
                n2 += v * v;
            }
            q_rn[h] = r2.sqrt();
            q_nn[h] = n2.sqrt();
            q_wht[h].copy_from_slice(q);
            fwht_orthonormal(&mut q_wht[h]);
        }

        // Per-head SphereIndex scoring + 1-Hop propagation + balanced per-head Top-K union:
        // guarantees every KV head (including specialized needle-retrieval heads with smaller
        // ||Q|| norms) receives dedicated slots in the fixed GPU sparse budget.
        let mut per_head_scores = vec![vec![f32::NEG_INFINITY; n_cand]; self.n_kv];
        let mut per_head_order = vec![vec![0usize; n_cand]; self.n_kv];
        for h in 0..self.n_kv {
            let scores = &mut per_head_scores[h];
            for (ci, sc) in scores.iter_mut().enumerate() {
                let blk = sink_blocks + ci;
                *sc = self.sphere_blocks[blk * self.n_kv + h].score(
                    &q_wht[h],
                    q_rn[h],
                    q_nn[h],
                    self.cfg.alpha,
                );
            }
            propagate_one_hop_f32(scores);

            let ord = &mut per_head_order[h];
            for (i, slot) in ord.iter_mut().enumerate() {
                *slot = i;
            }
            let head_pick = k_keep.min(n_cand);
            if head_pick < n_cand {
                ord.select_nth_unstable_by(head_pick - 1, |&a, &b| {
                    scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b))
                });
                ord[..head_pick].sort_unstable_by(|&a, &b| {
                    scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b))
                });
            } else {
                ord.sort_unstable_by(|&a, &b| {
                    scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b))
                });
            }
        }

        let mut chosen = vec![false; n_cand];
        if let Some(ref mask) = self.authority_mask {
            // AuthorityKV (`#697`, `arXiv:2612.14376`):
            // 1. Pin `Protected` (`system`/`developer`) candidate blocks first, strictly capped
            //    to `<= 25%` of `W` (`mask.max_protected_blocks`).
            for blk in mask.capped_protected_candidates(sink_blocks, cand_end, k_keep) {
                let ci = blk - sink_blocks;
                if !chosen[ci] {
                    chosen[ci] = true;
                    out_blocks.push(blk);
                }
            }
            // 2. Fill remaining sparse budget with non-demoted (`Normal`) blocks first so
            //    `Demoted` (`tool`) blocks are evicted strictly before `Normal` blocks.
            let mut rank = 0usize;
            while out_blocks.len() < k_keep && rank < n_cand {
                for ord in per_head_order.iter().take(self.n_kv) {
                    if out_blocks.len() >= k_keep {
                        break;
                    }
                    let ci = ord[rank];
                    let blk = sink_blocks + ci;
                    if !chosen[ci] && !mask.is_demoted_block(blk) {
                        chosen[ci] = true;
                        out_blocks.push(blk);
                    }
                }
                rank += 1;
            }
            // 3. If sparse capacity remains, admit highest-scoring `Demoted` (`tool`) blocks.
            let mut rank = 0usize;
            while out_blocks.len() < k_keep && rank < n_cand {
                for ord in per_head_order.iter().take(self.n_kv) {
                    if out_blocks.len() >= k_keep {
                        break;
                    }
                    let ci = ord[rank];
                    if !chosen[ci] {
                        chosen[ci] = true;
                        out_blocks.push(sink_blocks + ci);
                    }
                }
                rank += 1;
            }
        } else {
            let mut rank = 0usize;
            while out_blocks.len() < k_keep && rank < n_cand {
                for ord in per_head_order.iter().take(self.n_kv) {
                    if out_blocks.len() >= k_keep {
                        break;
                    }
                    let ci = ord[rank];
                    if !chosen[ci] {
                        chosen[ci] = true;
                        out_blocks.push(sink_blocks + ci);
                    }
                }
                rank += 1;
            }
        }
        out_blocks.sort_unstable();
    }

    /// Append `n_toks` BF16 rows (`[n_toks, n_kv * head_dim]`) into Host RAM and update `SphereIndex`.
    /// Preserves BF16 dynamic range without FP16 overflow (`#1241`, Muse-Glimmer Global NoPE layers).
    pub fn append_bf16_rows(
        &mut self,
        k_bf16: &[u16],
        v_bf16: &[u16],
        n_toks: usize,
    ) -> Result<(), String> {
        let row_elems = self.n_kv * self.head_dim;
        debug_assert_eq!(k_bf16.len(), n_toks * row_elems);
        debug_assert_eq!(v_bf16.len(), n_toks * row_elems);

        let per_tok_code_bytes = self.n_kv * self.head_code_bytes();
        let add_bytes = n_toks * (2 * per_tok_code_bytes + 2 * self.n_kv * 4);
        if self.host_bytes_used().saturating_add(add_bytes) > self.cfg.host_budget_bytes {
            return Err(format!(
                "BasinKV host RAM budget exceeded ({} + {} > {} bytes)",
                self.host_bytes_used(),
                add_bytes,
                self.cfg.host_budget_bytes
            ));
        }

        self.k_codes.reserve(n_toks * per_tok_code_bytes);
        self.v_codes.reserve(n_toks * per_tok_code_bytes);
        self.k_scales.reserve(n_toks * self.n_kv);
        self.v_scales.reserve(n_toks * self.n_kv);

        let mut tmp_k = vec![0.0f32; self.head_dim];
        let mut tmp_v = vec![0.0f32; self.head_dim];
        let mut qbuf = vec![0u8; self.head_code_bytes()];

        for t in 0..n_toks {
            let row_off = t * row_elems;
            let pend_off = self.pending_count * row_elems;
            for h in 0..self.n_kv {
                let h_off = row_off + h * self.head_dim;
                for d in 0..self.head_dim {
                    let kf = bf16_bits_to_f32(k_bf16[h_off + d]);
                    let vf = bf16_bits_to_f32(v_bf16[h_off + d]);
                    tmp_k[d] = kf;
                    tmp_v[d] = vf;
                    self.pending_k_f32[pend_off + h * self.head_dim + d] = kf;
                }
                let ks = self.encode_vec(&mut tmp_k, &mut qbuf);
                self.k_codes.extend_from_slice(&qbuf);
                self.k_scales.push(ks);

                let vs = self.encode_vec(&mut tmp_v, &mut qbuf);
                self.v_codes.extend_from_slice(&qbuf);
                self.v_scales.push(vs);
            }
            self.total_tokens += 1;
            self.pending_count += 1;

            if self.pending_count == self.cfg.block_size {
                let mut refs: Vec<&[f32]> = Vec::with_capacity(self.cfg.block_size);
                for h in 0..self.n_kv {
                    refs.clear();
                    for bt in 0..self.cfg.block_size {
                        let start = (bt * self.n_kv + h) * self.head_dim;
                        refs.push(&self.pending_k_f32[start..start + self.head_dim]);
                    }
                    self.sphere_blocks.push(SphereBlock::build(
                        &refs,
                        self.head_dim,
                        self.rope_dim,
                    ));
                }
                self.pending_count = 0;
            }
        }
        Ok(())
    }

    #[inline]
    fn decode_vec_to_bf16(&self, codes: &[u8], scale: f32, tmp: &mut [f32], out_bf16: &mut [u16]) {
        if scale == 0.0 {
            out_bf16.fill(0);
            return;
        }
        match self.cfg.host_format {
            HostKvFormat::Int8 => {
                for (dst, &c) in out_bf16.iter_mut().zip(codes.iter()) {
                    *dst = f32_to_bf16_bits((c as i8) as f32 * scale);
                }
            }
            HostKvFormat::WhtInt4 => {
                for (i, &byte) in codes.iter().enumerate() {
                    tmp[2 * i] = ((byte & 0x0F) as i32 - 8) as f32 * scale;
                    tmp[2 * i + 1] = (((byte >> 4) & 0x0F) as i32 - 8) as f32 * scale;
                }
                fwht_orthonormal(tmp);
                for (dst, &v) in out_bf16.iter_mut().zip(tmp.iter()) {
                    *dst = f32_to_bf16_bits(v);
                }
            }
        }
    }

    /// Materialize the fixed GPU working set (`Sinks + Sparse + Local`, `<= W` tokens) into
    /// contiguous `[eff_len, n_kv * head_dim]` BF16 buffers. Returns `eff_len`.
    pub fn materialize_working_set_bf16(
        &self,
        selected_blocks: &[usize],
        total_tokens: usize,
        out_k_bf16: &mut [u16],
        out_v_bf16: &mut [u16],
    ) -> usize {
        let row_elems = self.n_kv * self.head_dim;
        let h_bytes = self.head_code_bytes();
        let mut tmp = vec![0.0f32; self.head_dim];
        let mut dst_tok = 0usize;

        let mut copy_token = |src_tok: usize, dst_idx: usize| {
            let dst_base = dst_idx * row_elems;
            for h in 0..self.n_kv {
                let th = src_tok * self.n_kv + h;
                let c_off = th * h_bytes;
                let d_off = dst_base + h * self.head_dim;
                self.decode_vec_to_bf16(
                    &self.k_codes[c_off..c_off + h_bytes],
                    self.k_scales[th],
                    &mut tmp,
                    &mut out_k_bf16[d_off..d_off + self.head_dim],
                );
                self.decode_vec_to_bf16(
                    &self.v_codes[c_off..c_off + h_bytes],
                    self.v_scales[th],
                    &mut tmp,
                    &mut out_v_bf16[d_off..d_off + self.head_dim],
                );
            }
        };

        let sinks = self.cfg.sinks.min(total_tokens);
        for t in 0..sinks {
            copy_token(t, dst_tok);
            dst_tok += 1;
        }
        let bs = self.cfg.block_size;
        let local_start = total_tokens.saturating_sub(self.cfg.local_window);
        for &blk in selected_blocks {
            let t0 = blk * bs;
            let t1 = (t0 + bs).min(local_start);
            for t in t0..t1 {
                if dst_tok < self.cfg.working_set {
                    copy_token(t, dst_tok);
                    dst_tok += 1;
                }
            }
        }
        for t in local_start.max(sinks)..total_tokens {
            if dst_tok < self.cfg.working_set {
                copy_token(t, dst_tok);
                dst_tok += 1;
            }
        }
        dst_tok
    }

    /// Materialize the fixed GPU working set (`Sinks + Sparse + Local`, `<= W` tokens) into
    /// contiguous `[eff_len, n_kv * head_dim]` FP16 buffers. Returns `eff_len`.
    pub fn materialize_working_set_f16(
        &self,
        selected_blocks: &[usize],
        total_tokens: usize,
        out_k_f16: &mut [u16],
        out_v_f16: &mut [u16],
    ) -> usize {
        let row_elems = self.n_kv * self.head_dim;
        let h_bytes = self.head_code_bytes();
        let mut tmp = vec![0.0f32; self.head_dim];
        let mut dst_tok = 0usize;

        let mut copy_token = |src_tok: usize, dst_idx: usize| {
            let dst_base = dst_idx * row_elems;
            for h in 0..self.n_kv {
                let th = src_tok * self.n_kv + h;
                let c_off = th * h_bytes;
                let d_off = dst_base + h * self.head_dim;
                self.decode_vec_to_f16(
                    &self.k_codes[c_off..c_off + h_bytes],
                    self.k_scales[th],
                    &mut tmp,
                    &mut out_k_f16[d_off..d_off + self.head_dim],
                );
                self.decode_vec_to_f16(
                    &self.v_codes[c_off..c_off + h_bytes],
                    self.v_scales[th],
                    &mut tmp,
                    &mut out_v_f16[d_off..d_off + self.head_dim],
                );
            }
        };

        // 1. Sinks `[0 .. sinks)`
        let sinks = self.cfg.sinks.min(total_tokens);
        for t in 0..sinks {
            copy_token(t, dst_tok);
            dst_tok += 1;
        }
        // 2. Selected Top-K Sparse blocks (chronological order)
        let bs = self.cfg.block_size;
        let local_start = total_tokens.saturating_sub(self.cfg.local_window);
        for &blk in selected_blocks {
            let t0 = blk * bs;
            let t1 = (t0 + bs).min(local_start);
            for t in t0..t1 {
                if dst_tok < self.cfg.working_set {
                    copy_token(t, dst_tok);
                    dst_tok += 1;
                }
            }
        }
        // 3. Exact Local window `[local_start .. total_tokens)` (100% covers `kExtent = 1024`)
        for t in local_start.max(sinks)..total_tokens {
            if dst_tok < self.cfg.working_set {
                copy_token(t, dst_tok);
                dst_tok += 1;
            }
        }
        dst_tok
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip_and_working_set_bounded_1241() {
        let vals = [0.0f32, 1.0, -3.5, 1e20, -1e-20];
        for &v in &vals {
            let b = f32_to_bf16_bits(v);
            let r = bf16_bits_to_f32(b);
            assert!((r - v).abs() <= v.abs() * 0.01 + 1e-30);
        }
        let mut cfg = BasinKvConfig::ink2_default(true);
        cfg.working_set = 2048;
        cfg.sinks = 128;
        cfg.local_window = 1024;
        cfg.block_size = 32;
        let mut slot = BasinKvHostSlot::new(cfg, 2, 128, 0);
        let n_toks = 4096usize;
        let mut k = vec![0u16; n_toks * 2 * 128];
        let mut v = vec![0u16; n_toks * 2 * 128];
        for t in 0..n_toks {
            let val = if (2048..2080).contains(&t) {
                2.0f32
            } else {
                0.05f32
            };
            for i in 0..(2 * 128) {
                k[t * 256 + i] = f32_to_bf16_bits(val);
                v[t * 256 + i] = f32_to_bf16_bits((t as f32) * 0.01);
            }
        }
        slot.append_bf16_rows(&k, &v, n_toks).unwrap();
        let q = vec![vec![1.0f32; 128], vec![1.0f32; 128]];
        let mut sel = Vec::new();
        slot.select_top_k_blocks(&q, n_toks, &mut sel);
        assert!(sel.contains(&64));
        let mut out_k = vec![0u16; cfg.working_set * 2 * 128];
        let mut out_v = vec![0u16; cfg.working_set * 2 * 128];
        let eff = slot.materialize_working_set_bf16(&sel, n_toks, &mut out_k, &mut out_v);
        assert!(eff <= cfg.working_set);
        assert_eq!(eff, 2048);
    }

    #[test]
    fn sphere_index_alpha_025_recovers_partial_rope_recall_over_alpha_1() {
        // Synthetic Partial-RoPE D = 256 (64 RoPE + 192 NoPE) where NoPE radius is 2.70x centroid norm.
        // Block 3 holds the true needle matching `q` in both subspaces; distractor blocks have huge NoPE spread.
        let dim = 256usize;
        let rope_dim = 64usize;
        let mut q = vec![0.0f32; dim];
        for (i, v) in q.iter_mut().enumerate() {
            *v = if i < rope_dim { 1.0 } else { 0.5 };
        }
        let q_rope_norm = (rope_dim as f32).sqrt();
        let q_nope_norm = ((dim - rope_dim) as f32 * 0.25).sqrt();
        let mut q_wht = q.clone();
        fwht_orthonormal(&mut q_wht);

        // True needle block: tightly clustered around `q` (small r_nope).
        let mut needle_vecs = vec![vec![0.0f32; dim]; 32];
        for (t, v) in needle_vecs.iter_mut().enumerate() {
            for i in 0..dim {
                v[i] = q[i] * 0.8 + if i >= rope_dim && t == 0 { 0.1 } else { 0.0 };
            }
        }
        let needle_refs: Vec<&[f32]> = needle_vecs.iter().map(Vec::as_slice).collect();
        let needle_blk = SphereBlock::build(&needle_refs, dim, rope_dim);

        // Distractor block: orthogonal mean (0 dot) but huge 2.7x NoPE bounding radius.
        let mut dist_vecs = vec![vec![0.0f32; dim]; 32];
        for (t, v) in dist_vecs.iter_mut().enumerate() {
            let sign = if t % 2 == 0 { 1.0 } else { -1.0 };
            for x in &mut v[rope_dim..dim] {
                *x = sign * 2.2;
            }
        }
        let dist_refs: Vec<&[f32]> = dist_vecs.iter().map(Vec::as_slice).collect();
        let dist_blk = SphereBlock::build(&dist_refs, dim, rope_dim);

        let s_needle_a1 = needle_blk.score(&q_wht, q_rope_norm, q_nope_norm, 1.0);
        let s_dist_a1 = dist_blk.score(&q_wht, q_rope_norm, q_nope_norm, 1.0);
        assert!(
            s_dist_a1 > s_needle_a1,
            "at alpha=1.0, huge NoPE radius should falsely outscore true needle ({s_dist_a1} vs {s_needle_a1})"
        );

        let s_needle_a025 = needle_blk.score(&q_wht, q_rope_norm, q_nope_norm, 0.25);
        let s_dist_a025 = dist_blk.score(&q_wht, q_rope_norm, q_nope_norm, 0.25);
        assert!(
            s_needle_a025 > s_dist_a025,
            "at alpha=0.25, true needle must strictly beat distractor ({s_needle_a025} vs {s_dist_a025})"
        );
    }

    #[test]
    fn one_hop_propagation_promotes_boundary_successor_with_nextafter() {
        let mut scores = vec![1.0f32, 10.0, 2.0, 0.5, 5.0];
        let orig = scores.clone();
        propagate_one_hop_f32(&mut scores);

        // Index 0 untouched; every index monotonically non-decreasing.
        assert_eq!(scores[0], orig[0]);
        for i in 0..scores.len() {
            assert!(scores[i] >= orig[i]);
        }
        // Block 1 (score 10.0) promotes block 2 to nextafter(10.0, -inf) < 10.0,
        // without cascading 2 hops into block 3.
        assert_eq!(scores[2], nextafter_neg_inf(10.0));
        assert!(scores[2] < scores[1]);
        assert!(scores[2] > 9.999);
        assert_eq!(scores[3], nextafter_neg_inf(2.0));
        assert_eq!(scores[4], 5.0);
    }

    #[test]
    fn o1_working_set_vram_is_constant_across_128k_tokens() {
        let cfg = BasinKvConfig::ink2_default(true);
        assert_eq!(cfg.working_set_tokens(), 2048);
        assert_eq!(cfg.sparse_blocks(), 28);

        // Simulate 128K-token logical context: GPU working set stays bounded at <= W = 2048!
        let mut store = BasinKvHostSlot::new(cfg, 2, 128, 0);
        let row_elems = 2 * 128;
        let chunk_toks = 1024;
        let mut k_chunk = vec![0u16; chunk_toks * row_elems];
        let mut v_chunk = vec![0u16; chunk_toks * row_elems];
        for i in 0..chunk_toks * row_elems {
            let val = ((i % 97) as f32 - 48.0) * 0.02;
            k_chunk[i] = f32_to_f16_bits(val);
            v_chunk[i] = f32_to_f16_bits(-val * 0.5);
        }

        // Feed 4,096 tokens (128 blocks) and verify materialized GPU working set is O(1) <= 2048.
        for _ in 0..4 {
            store
                .append_f16_rows(&k_chunk, &v_chunk, chunk_toks)
                .unwrap();
        }
        assert_eq!(store.total_tokens, 4096);
        let q = vec![vec![0.1f32; 128]; 2];
        let mut sel = Vec::new();
        store.select_top_k_blocks(&q, store.total_tokens, &mut sel);
        assert_eq!(sel.len(), cfg.sparse_blocks());

        let mut out_k = vec![0u16; cfg.working_set * row_elems];
        let mut out_v = vec![0u16; cfg.working_set * row_elems];
        let eff =
            store.materialize_working_set_f16(&sel, store.total_tokens, &mut out_k, &mut out_v);
        assert_eq!(eff, 2048);
        assert!(eff <= cfg.working_set);
    }

    #[test]
    fn wht_int4_and_int8_host_kv_roundtrip_and_byte_budget() {
        let mut cfg = BasinKvConfig::ink2_default(true);
        cfg.host_format = HostKvFormat::WhtInt4;
        assert_eq!(cfg.host_vec_bytes(256), 132);
        assert_eq!(cfg.host_vec_bytes(128), 68);

        let mut store = BasinKvHostSlot::new(cfg, 1, 128, 0);
        let mut k_f16 = vec![0u16; 32 * 128];
        let mut v_f16 = vec![0u16; 32 * 128];
        for t in 0..32 {
            for d in 0..128 {
                let x = ((t * 17 + d * 13) % 61) as f32 * 0.03 - 0.9;
                k_f16[t * 128 + d] = f32_to_f16_bits(x);
                v_f16[t * 128 + d] = f32_to_f16_bits(x * 0.5);
            }
        }
        store.append_f16_rows(&k_f16, &v_f16, 32).unwrap();

        let mut out_k = vec![0u16; 32 * 128];
        let mut out_v = vec![0u16; 32 * 128];
        let eff = store.materialize_working_set_f16(&[], 32, &mut out_k, &mut out_v);
        assert_eq!(eff, 32);

        // Verify cosine similarity of WHT-INT4 roundtrip is > 0.97.
        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        for i in 0..32 * 128 {
            let a = f16_bits_to_f32(k_f16[i]) as f64;
            let b = f16_bits_to_f32(out_k[i]) as f64;
            dot += a * b;
            n1 += a * a;
            n2 += b * b;
        }
        let cos = dot / (n1.sqrt() * n2.sqrt());
        assert!(cos > 0.97, "WHT-INT4 roundtrip cosine too low: {cos}");
    }

    #[test]
    fn authority_kv_reversal_protects_system_over_tool_697() {
        // Synthetic multi-turn long context:
        // W = 512 (sinks = 64 -> 2 blocks, local = 128 -> 4 blocks, sparse = 10 blocks @ bs = 32).
        // Total = 640 + 512 = 1152 tokens (36 blocks; candidate range = blocks [2 .. 32), 30 blocks).
        // Block 2 (tokens 64..96) is `system` (`Protected`) with LOW similarity to query `q`.
        // Blocks 3..32 (tokens 96..1024) are `tool` (`Demoted`) with HIGH similarity distractors.
        let cfg = BasinKvConfig {
            enabled: true,
            working_set: 512,
            sinks: 64,
            local_window: 128,
            block_size: 32,
            alpha: 0.25,
            host_format: HostKvFormat::Int8,
            host_budget_bytes: 64 * 1024 * 1024,
        };
        assert_eq!(cfg.sparse_blocks(), 10);

        let hd = 64usize;
        let mut store = BasinKvHostSlot::new(cfg, 1, hd, 0);
        let q = vec![vec![1.0f32; hd]];
        let total_blocks = 36usize;
        let mut k_f16 = vec![0u16; total_blocks * 32 * hd];
        let v_f16 = vec![f32_to_f16_bits(0.1); total_blocks * 32 * hd];
        for blk in 0..total_blocks {
            // System block 2 has low dot product (-0.5); tool blocks 3..32 have strong dot (+2.0).
            let val = if blk == 2 { -0.5f32 } else { 2.0f32 };
            let h = f32_to_f16_bits(val);
            for t in 0..32 {
                let off = (blk * 32 + t) * hd;
                k_f16[off..off + hd].fill(h);
            }
        }
        store
            .append_f16_rows(&k_f16, &v_f16, total_blocks * 32)
            .unwrap();

        // 1. Without AuthorityKvMask: high-scoring tool distractors evict system block 2!
        let mut sel_off = Vec::new();
        store.select_top_k_blocks(&q, store.total_tokens, &mut sel_off);
        assert_eq!(sel_off.len(), 10);
        assert!(
            !sel_off.contains(&2),
            "baseline without AuthorityKV should evict low-score system block 2: {sel_off:?}"
        );

        // 2. With AuthorityKvMask (`system` Protected, `user` Normal at blk 3..5, `tool` Demoted at blk 5..32):
        //    - System block 2 MUST be 100% retained.
        //    - Normal user blocks 3, 4 MUST be retained before any Demoted tool blocks.
        //    - Total selected blocks still <= sparse_blocks (10).
        let spans = vec![
            RoleSpan {
                start: 0,
                end: 96,
                tier: AuthorityTier::Protected,
            },
            RoleSpan {
                start: 96,
                end: 160,
                tier: AuthorityTier::Normal,
            },
            RoleSpan {
                start: 160,
                end: total_blocks * 32,
                tier: AuthorityTier::Demoted,
            },
        ];
        store.set_authority_role_spans(&spans);
        let mut sel_on = Vec::new();
        store.select_top_k_blocks(&q, store.total_tokens, &mut sel_on);
        assert_eq!(sel_on.len(), 10);
        assert!(
            sel_on.contains(&2),
            "AuthorityKV must pin Protected system block 2 against tool eviction: {sel_on:?}"
        );
        assert!(sel_on.contains(&3) && sel_on.contains(&4));

        // 3. Clearing spans restores exact 0-ULP identical selection to baseline.
        store.set_authority_role_spans(&[]);
        let mut sel_cleared = Vec::new();
        store.select_top_k_blocks(&q, store.total_tokens, &mut sel_cleared);
        assert_eq!(sel_cleared, sel_off);
    }

    #[test]
    fn authority_kv_25pct_safe_cap_never_starves_working_set_697() {
        // W = 512, bs = 32 -> 25% safe cap = 128 tokens = 4 blocks max!
        // Even if an oversized `system` prompt spans 20 blocks [2..22), AuthorityKV MUST cap
        // protected pins at 4 blocks so sparse + local working set stays <= W and unstarved.
        let mask = AuthorityKvMask::from_role_spans(
            &[RoleSpan {
                start: 0,
                end: 22 * 32,
                tier: AuthorityTier::Protected,
            }],
            512,
            32,
        );
        assert_eq!(mask.max_protected_blocks, 4);
        let pinned = mask.capped_protected_candidates(2, 32, 10);
        assert_eq!(pinned.len(), 4);
        assert_eq!(pinned, vec![2, 3, 4, 5]);
        assert!(pinned.len() * 32 <= 512 / 4);
    }

    #[test]
    fn nvfp4_qsa_basin_store_zero_transcode_saves_71pct_vs_fp16_and_44pct_vs_int8() {
        // Issue #562: Zero-Transcode NVFP4 QSA BasinKV Host-RAM & PCIe store
        let mut store = Nvfp4QsaBasinStore::new(10, 2, 64 * 1024 * 1024);
        assert_eq!(Nvfp4QsaBasinStore::BYTES_PER_TOKEN_Q4, 5_760);
        // 5,760 B/tok vs 20,480 B/tok FP16 (-71.88%) and 10,320 B/tok INT8 (-44.19%)
        let fp16_bpt = 20_480usize;
        let int8_bpt = 10_320usize;
        assert!(Nvfp4QsaBasinStore::BYTES_PER_TOKEN_Q4 * 100 < fp16_bpt * 29);
        assert!(Nvfp4QsaBasinStore::BYTES_PER_TOKEN_Q4 * 100 < int8_bpt * 56);

        let k_codes = vec![0x3Au8; 2 * 128];
        let v_codes = vec![0xC5u8; 2 * 128];
        let k_scales = vec![0x3C00u16; 2 * 8];
        let v_scales = vec![0x3800u16; 2 * 8];
        for l in 0..10 {
            store
                .push_packed_token(l, &k_codes, &v_codes, &k_scales, &v_scales)
                .unwrap();
        }
        assert_eq!(store.host_bytes_used(), 5_760);
        // Zero-Transcode 0-ULP bit-exact fetch back for direct HtoD DMA into VRAM NVFP4 QSA slot
        let (rk, rv, rks, rvs) = store.fetch_packed_token(0, 0).unwrap();
        assert_eq!(rk, &k_codes[..]);
        assert_eq!(rv, &v_codes[..]);
        assert_eq!(rks, &k_scales[..]);
        assert_eq!(rvs, &v_scales[..]);
    }
}

/// Zero-Transcode BasinKV Host-RAM store sharing the exact 1:1 byte layout of `v2.17.0`
/// In-Place NVFP4 QSA Sparse KV (`128 B` packed E2M1 codes + `16 B` per-32 FP16 scales per
/// `(token, kv_head)` = `5,760 B/tok` across 10 QSA layers, `-71.9%` vs FP16 / `-44.2%` vs INT8,
/// Issue #562).
///
/// PCIe D2H / H2D transfers move the exact packed bytes directly into/out of VRAM QSA buffers
/// with zero reformatting, zero intermediate dequant buffers, and `0-ULP` Host↔VRAM parity.
#[derive(Debug, Clone)]
pub struct Nvfp4QsaBasinStore {
    n_qsa_layers: usize,
    n_kv: usize,
    host_budget_bytes: usize,
    k_codes: Vec<Vec<u8>>,   // [layer][tok * n_kv * 128]
    v_codes: Vec<Vec<u8>>,   // [layer][tok * n_kv * 128]
    k_scales: Vec<Vec<u16>>, // [layer][tok * n_kv * 8]
    v_scales: Vec<Vec<u16>>, // [layer][tok * n_kv * 8]
}

impl Nvfp4QsaBasinStore {
    /// Exact Qwen4-35B-A3B Zero-Transcode NVFP4 QSA bytes per token (`10 * 2 * (128 + 16) * 2`).
    pub const BYTES_PER_TOKEN_Q4: usize = 5_760;

    /// Hot Basin VRAM bytes per sequence at `W = 2,048` (`11.25 MiB/seq` vs `40.0 MiB/seq` FP16).
    pub const HOT_BASIN_BYTES_PER_SEQ_Q4: usize = 2048 * Self::BYTES_PER_TOKEN_Q4;

    pub fn new(n_qsa_layers: usize, n_kv: usize, host_budget_bytes: usize) -> Self {
        Self {
            n_qsa_layers,
            n_kv,
            host_budget_bytes,
            k_codes: vec![Vec::new(); n_qsa_layers],
            v_codes: vec![Vec::new(); n_qsa_layers],
            k_scales: vec![Vec::new(); n_qsa_layers],
            v_scales: vec![Vec::new(); n_qsa_layers],
        }
    }

    pub fn host_bytes_used(&self) -> usize {
        let mut tot = 0usize;
        for l in 0..self.n_qsa_layers {
            tot += self.k_codes[l].len()
                + self.v_codes[l].len()
                + (self.k_scales[l].len() + self.v_scales[l].len()) * 2;
        }
        tot
    }

    pub fn push_packed_token(
        &mut self,
        qsa_layer: usize,
        k_codes: &[u8],
        v_codes: &[u8],
        k_scales: &[u16],
        v_scales: &[u16],
    ) -> Result<(), String> {
        let c_len = self.n_kv * 128;
        let s_len = self.n_kv * 8;
        if qsa_layer >= self.n_qsa_layers
            || k_codes.len() != c_len
            || v_codes.len() != c_len
            || k_scales.len() != s_len
            || v_scales.len() != s_len
        {
            return Err("Nvfp4QsaBasinStore::push_packed_token shape mismatch".to_string());
        }
        let add_bytes = c_len * 2 + s_len * 4;
        if self.host_bytes_used().saturating_add(add_bytes) > self.host_budget_bytes {
            return Err("Nvfp4QsaBasinStore host RAM budget exceeded".to_string());
        }
        self.k_codes[qsa_layer].extend_from_slice(k_codes);
        self.v_codes[qsa_layer].extend_from_slice(v_codes);
        self.k_scales[qsa_layer].extend_from_slice(k_scales);
        self.v_scales[qsa_layer].extend_from_slice(v_scales);
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    pub fn fetch_packed_token(
        &self,
        qsa_layer: usize,
        tok_idx: usize,
    ) -> Option<(&[u8], &[u8], &[u16], &[u16])> {
        if qsa_layer >= self.n_qsa_layers {
            return None;
        }
        let c_len = self.n_kv * 128;
        let s_len = self.n_kv * 8;
        let c0 = tok_idx.checked_mul(c_len)?;
        let s0 = tok_idx.checked_mul(s_len)?;
        if c0 + c_len > self.k_codes[qsa_layer].len() || s0 + s_len > self.k_scales[qsa_layer].len()
        {
            return None;
        }
        Some((
            &self.k_codes[qsa_layer][c0..c0 + c_len],
            &self.v_codes[qsa_layer][c0..c0 + c_len],
            &self.k_scales[qsa_layer][s0..s0 + s_len],
            &self.v_scales[qsa_layer][s0..s0 + s_len],
        ))
    }
}

#[cfg(test)]
mod round2_ssot_tests {
    use super::*;

    #[test]
    fn basin_kv_r2_zero_block_size_and_overflow_never_panic() {
        let degenerate = BasinKvConfig {
            enabled: true,
            working_set: 2048,
            sinks: usize::MAX,
            local_window: 1024,
            block_size: 0,
            alpha: DEFAULT_ALPHA,
            host_format: HostKvFormat::WhtInt4,
            host_budget_bytes: DEFAULT_HOST_BUDGET_BYTES,
        };
        assert_eq!(degenerate.sparse_blocks(), 0);
        assert_eq!(degenerate.host_vec_bytes(256), 132);

        let slot = BasinKvHostSlot::new(degenerate, 0, 128, 64);
        let mut out = Vec::new();
        slot.select_top_k_blocks(&[], 4096, &mut out);
        assert!(out.is_empty());

        let q38 = BasinKvConfig::q38_default(true);
        assert_eq!(q38.working_set, 1920);
        assert_eq!(q38.sparse_blocks(), 44);
        assert_eq!(q38.working_set_tokens(), 1920);
        assert_eq!(q38.active_gpu_tokens(1_048_576), 1920);
    }

    #[test]
    fn basin_zero_append() {
        for b in [1, 0] {
            let mut cfg = BasinKvConfig::ink2_default(true);
            cfg.block_size = b;
            assert_eq!(cfg.working_set_tokens(), 2048);
            let mut slot = BasinKvHostSlot::new(cfg, 1, 128, 64);
            assert_eq!(slot.cfg.block_size, 1);
            slot.append_f16_rows(&[0; 128], &[0; 128], 1).unwrap();
            assert_eq!(slot.total_tokens, 1);

            let mut out = Vec::new();
            slot.select_top_k_blocks(&[vec![0.0f32; 128]], slot.total_tokens, &mut out);
            assert!(out.is_empty());

            let mut k_gpu = vec![0u16; 128];
            let mut v_gpu = vec![0u16; 128];
            let eff =
                slot.materialize_working_set_f16(&out, slot.total_tokens, &mut k_gpu, &mut v_gpu);
            assert_eq!(eff, 1);
        }
    }
}
