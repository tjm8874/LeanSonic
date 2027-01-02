//! `Qwen4-35B-A3B` Rollback-Free GDN Multi-Branch Tree Verification & Training-Free
//! Parent-Conditioned Tree Construction (Weaver Adaptation, `#532`).
//!
//! Clean-room design inspired by Oda et al., "Trees from Marginals: Autoregressive Drafting with
//! Factorized Priors" (`arXiv:2607.06763`), adapted to `LeanSonic`'s `0-ULP`, zero-extra-weights,
//! `B <= 16` single-Tensor-Core-tile Blackwell architecture:
//!
//! 1. **General `B <= 16` Rollback-Free GDN Tree Verify (`tree_mode == 1`)**:
//!    - Keeps pre-verify `ssm_state` (`S_0`, `60 MiB`) read-only (`0 B` pre-verify copy).
//!    - Stores up to `4` branch-point SSM states (`s_fork0..s_fork3`) in registers inside
//!      `q4_gdn_verify_8col` (`0 B` extra SMEM/VRAM, `STACK: 0`).
//!    - Places the **highest-probability main chain LAST** in topological DFS order so its leaf
//!      is always `t == B - 1`: whenever the main chain is fully accepted, `gdn_ssm0` ALREADY
//!      holds the exact `0-ULP` post-main-chain SSM state -> `O(1)` pointer swap (`0 us`, `0 B`
//!      copied, skipping `q4_rb_gdn_ssm_all` completely).
//! 2. **Training-Free Parent-Conditioned Multi-Branch Tree (`WeaverTreePlan::build_rollback_free`)**:
//!    - Combines three zero-training sources:
//!      (a) `DFlash 2` step-0 & step-1 `top-2` marginals (`0.000 ms` extra draft cost),
//!      (b) Context Suffix / n-gram parent-conditioned continuation from prompt+generated history,
//!      (c) Built-in Native 1-layer `MTP` autoregressive 1-step conditioning on low-confidence
//!      windows (`p_d1 < 0.22`).

use core::ffi::c_void;

use crate::cuda_ffi::check_cu;
use crate::generated_low_ir::{
    weaver_clamp_branch_tau_pct_ir, weaver_clamp_max_b_ir, weaver_clamp_max_depth_ir,
    weaver_pack_anc_nibble_ir, weaver_set_fork_nibble_ir, weaver_validate_topo_node_ir,
};
use crate::generated_spec::{
    PCTREE_BRANCH_TAU_DEFAULT_PCT_SSOT, PCTREE_MAX_DEPTH_DEFAULT_SSOT, Q4_VERIFY_MAX_B_SSOT,
    SPEC_VERIFY_WINDOW, WEAVER_FORK_SLOT_NONE_SSOT, WEAVER_MAX_FORK_SLOTS_SSOT,
};

use super::mtp::{Q4VerifySnap, Q4_VERIFY_MAX_B, VERIFY_FORWARD_WORDS};
use super::*;

/// Maximum distinct branch-point SSM fork slots supported in `q4_gdn_verify_8col` registers (Lean SSOT).
pub const WEAVER_MAX_FORK_SLOTS: usize = WEAVER_MAX_FORK_SLOTS_SSOT;

/// Opt-in PCTree (`#804`, `arXiv:2608.02123`) parent-conditioned draft tree policy configuration
/// and runtime audit counters (host-only, `0` verification kernel changes, `0-ULP`).
#[derive(Clone, Debug)]
pub struct PcTreeConfig {
    /// Opt-in flag (default `false`, SSOT: `ConfigSchema.speculative.pctree`).
    pub enabled: bool,
    /// Parent confidence threshold in percent (`10..=95`, default `65`).
    pub branch_tau_pct: u32,
    /// Maximum speculative tree depth (`2..=15`, default `7`).
    pub max_depth: u32,
    /// Optional verify budget override within `3..=16` (`LEANSONIC_PCTREE_MAX_B`).
    pub max_b_override: Option<usize>,
    /// Cumulative host tree-build time in microseconds.
    pub build_us_sum: f64,
    /// Number of PCTree multi-branch windows executed.
    pub windows: usize,
    /// Number of cold-start / linear fallback windows under PCTree.
    pub fallback_windows: usize,
    /// Total draft slots submitted across PCTree windows.
    pub tree_drafted: usize,
    /// Total draft tokens accepted across PCTree windows.
    pub tree_accepted: usize,
}

impl Default for PcTreeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            branch_tau_pct: PCTREE_BRANCH_TAU_DEFAULT_PCT_SSOT,
            max_depth: PCTREE_MAX_DEPTH_DEFAULT_SSOT,
            max_b_override: None,
            build_us_sum: 0.0,
            windows: 0,
            fallback_windows: 0,
            tree_drafted: 0,
            tree_accepted: 0,
        }
    }
}

impl PcTreeConfig {
    pub fn from_env() -> Self {
        let enabled = std::env::var("LEANSONIC_PCTREE")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let branch_tau_pct = weaver_clamp_branch_tau_pct_ir(
            std::env::var("LEANSONIC_PCTREE_BRANCH_TAU_PCT")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(PCTREE_BRANCH_TAU_DEFAULT_PCT_SSOT) as u64,
        ) as u32;
        let max_depth = weaver_clamp_max_depth_ir(
            std::env::var("LEANSONIC_PCTREE_MAX_DEPTH")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(PCTREE_MAX_DEPTH_DEFAULT_SSOT) as u64,
        ) as u32;
        let max_b_override = std::env::var("LEANSONIC_PCTREE_MAX_B")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|b| {
                weaver_clamp_max_b_ir(
                    b as u64,
                    SPEC_VERIFY_WINDOW.min(Q4_VERIFY_MAX_B_SSOT) as u64,
                ) as usize
            });
        Self {
            enabled,
            branch_tau_pct,
            max_depth,
            max_b_override,
            ..Self::default()
        }
    }

    pub fn reset_stats(&mut self) {
        self.build_us_sum = 0.0;
        self.windows = 0;
        self.fallback_windows = 0;
        self.tree_drafted = 0;
        self.tree_accepted = 0;
    }

    pub fn branch_tau(&self) -> f32 {
        (weaver_clamp_branch_tau_pct_ir(self.branch_tau_pct as u64) as f32) * 0.01
    }
}

/// Topologically ordered `B <= 16` multi-branch speculative verification tree plan.
#[derive(Clone, Debug)]
pub struct WeaverTreePlan {
    /// Node token IDs (`tokens[0] == cur_tok`, `1 <= tokens.len() <= Q4_VERIFY_MAX_B`).
    pub tokens: Vec<u32>,
    /// Parent row index for each node (`parent[0] = -1`, `0 <= parent[t] < t` for `t > 0`).
    pub parent: [i32; Q4_VERIFY_MAX_B],
    /// Logical depth from root (`depth[0] = 0`, `depth[t] = depth[parent[t]] + 1`).
    pub depth: [usize; Q4_VERIFY_MAX_B],
    /// Packed 4-bit ancestor physical row indices for depths `0..8` (`anc_lo[t]`) and `8..16` (`anc_hi[t]`).
    pub anc_lo: [u32; Q4_VERIFY_MAX_B],
    pub anc_hi: [u32; Q4_VERIFY_MAX_B],
    /// Packed 4-bit `s_fork[0..3]` save/load slot nibbles (`0xF` = none) for `q4_gdn_verify_8col`.
    pub fork_save_lo: u32,
    pub fork_save_hi: u32,
    pub fork_load_lo: u32,
    pub fork_load_hi: u32,
    /// Number of non-main (alt / MTP / suffix) nodes grafted into the tree.
    pub alt_nodes: usize,
    /// Row index of the main chain's terminal leaf (always `tokens.len() - 1` by DFS layout).
    pub main_leaf: usize,
}

impl WeaverTreePlan {
    /// Looks up the most recent token in `history` immediately following the bigram `(prev_tok, cur_tok)`.
    /// Scans at most the last `2048` tokens (`< 2 us` on CPU, `0` allocations).
    pub fn suffix_bigram_next(history: &[u32], prev_tok: u32, cur_tok: u32) -> Option<u32> {
        let len = history.len();
        if !crate::generated_low_ir::weaver_bigram_len_ok_1633_ir(len as u64) {
            return None;
        }
        let start = len.saturating_sub(2048);
        let mut i = len - 2;
        while crate::generated_low_ir::basin_cold_ram_cache_has_room_1633_ir(start as u64, i as u64)
        {
            if crate::generated_low_ir::basin_cold_eq_u64_1633_ir(history[i] as u64, cur_tok as u64)
                && crate::generated_low_ir::basin_cold_eq_u64_1633_ir(
                    history[i - 1] as u64,
                    prev_tok as u64,
                )
            {
                return Some(history[i + 1]);
            }
            i -= 1;
        }
        None
    }

    /// Builds a rollback-free, topologically ordered `B <= max_b` multi-branch tree where the
    /// highest-probability main chain is placed **LAST** in DFS order (`main_leaf == B - 1`).
    ///
    /// Returns `None` if no multi-branch tree can be constructed (caller falls back to linear verify).
    #[allow(clippy::too_many_arguments)]
    pub fn build_rollback_free(
        cur_tok: u32,
        main_drafts: &[u32],
        p_d1: f32,
        alt_step0: Option<(u32, f32)>,
        alt_step1: Option<(u32, f32)>,
        mtp_drafts: &[u32],
        history: &[u32],
        max_b: usize,
        cap: usize,
    ) -> Option<Self> {
        let b_limit = max_b.min(Q4_VERIFY_MAX_B);
        if !crate::generated_low_ir::weaver_bigram_len_ok_1633_ir(b_limit as u64)
            || !crate::generated_low_ir::basin_cold_nonzero_1633_ir(cap as u64)
        {
            return None;
        }
        let main_cap = main_drafts.len().min(cap).min(b_limit - 1);
        if crate::generated_low_ir::basin_cold_eq_u64_1633_ir(main_cap as u64, 0)
            && crate::generated_low_ir::basin_cold_eq_u64_1633_ir(mtp_drafts.len() as u64, 0)
        {
            return None;
        }

        // Determine primary chain (placed LAST for rollback-free GDN O(1) swap!).
        let primary: &[u32] =
            if crate::generated_low_ir::basin_cold_nonzero_1633_ir(main_cap as u64) {
                &main_drafts[..main_cap]
            } else {
                let mc = mtp_drafts.len().min(cap).min(b_limit - 1);
                &mtp_drafts[..mc]
            };
        if crate::generated_low_ir::basin_cold_eq_u64_1633_ir(primary.len() as u64, 0) {
            return None;
        }
        let primary_len = primary.len();
        let mut free_slots = b_limit.saturating_sub(1 + primary_len);
        if crate::generated_low_ir::basin_cold_eq_u64_1633_ir(free_slots as u64, 0) {
            return None;
        }

        // Collect secondary branches at root (`parent = 0`):
        //   1. Autoregressive MTP branch (when `main_cap > 0` and `mtp_drafts` diverges from `primary[0]`).
        //   2. Zero-cost `DFlash 2` `alt_step0` (`cf >= 0.14`) + parent-conditioned context suffix child.
        let mut root_branches: Vec<Vec<u32>> = Vec::with_capacity(2);
        let mut root_seen: Vec<u32> = vec![primary[0]];

        if crate::generated_low_ir::basin_cold_nonzero_1633_ir(main_cap as u64)
            && crate::generated_low_ir::basin_cold_nonzero_1633_ir(mtp_drafts.len() as u64)
            && crate::generated_low_ir::basin_cold_nonzero_1633_ir(free_slots as u64)
        {
            let m0 = mtp_drafts[0];
            if !root_seen.contains(&m0) {
                root_seen.push(m0);
                let mut br = vec![m0];
                free_slots -= 1;
                if crate::generated_low_ir::basin_cold_ram_cache_full_1633_ir(
                    mtp_drafts.len() as u64,
                    2,
                ) && crate::generated_low_ir::basin_cold_nonzero_1633_ir(free_slots as u64)
                    && crate::generated_low_ir::basin_cold_ram_cache_full_1633_ir(cap as u64, 2)
                {
                    br.push(mtp_drafts[1]);
                    free_slots -= 1;
                }
                root_branches.push(br);
            }
        }

        if let Some((a0, cf0)) = alt_step0 {
            if cf0 >= 0.20
                && !root_seen.contains(&a0)
                && crate::generated_low_ir::basin_cold_nonzero_1633_ir(free_slots as u64)
            {
                root_seen.push(a0);
                let mut br = vec![a0];
                free_slots -= 1;
                if crate::generated_low_ir::basin_cold_nonzero_1633_ir(free_slots as u64)
                    && crate::generated_low_ir::basin_cold_ram_cache_full_1633_ir(cap as u64, 2)
                {
                    if let Some(suf1) = Self::suffix_bigram_next(history, cur_tok, a0) {
                        br.push(suf1);
                        free_slots -= 1;
                    }
                }
                root_branches.push(br);
            }
        }

        // Collect secondary branch at `primary[0]` (depth 1 -> `alt_step1`, `cf >= 0.16`)
        // + parent-conditioned context suffix child!
        let mut step1_branch: Option<Vec<u32>> = None;
        if crate::generated_low_ir::basin_cold_nonzero_1633_ir(main_cap as u64)
            && crate::generated_low_ir::basin_cold_nonzero_1633_ir(free_slots as u64)
            && crate::generated_low_ir::basin_cold_ram_cache_full_1633_ir(cap as u64, 2)
        {
            if let Some((a1, cf1)) = alt_step1 {
                let p1_main = primary.get(1).copied();
                if p_d1 * cf1 >= 0.20 && Some(a1) != p1_main {
                    let mut br = vec![a1];
                    free_slots -= 1;
                    if crate::generated_low_ir::basin_cold_nonzero_1633_ir(free_slots as u64)
                        && crate::generated_low_ir::weaver_bigram_len_ok_1633_ir(cap as u64)
                    {
                        if let Some(suf2) = Self::suffix_bigram_next(history, primary[0], a1) {
                            br.push(suf2);
                            let _ = free_slots.saturating_sub(1);
                        }
                    }
                    step1_branch = Some(br);
                }
            }
        }

        if crate::generated_low_ir::basin_cold_eq_u64_1633_ir(root_branches.len() as u64, 0)
            && crate::generated_low_ir::basin_cold_eq_u64_1633_ir(
                u64::from(step1_branch.is_some()),
                0,
            )
        {
            return None;
        }

        // Emit nodes in rollback-free DFS topological order:
        //   0: root (`cur_tok`)
        //   1..: root secondary branches (each branching from 0)
        //   next: `primary[0]` (branching from 0)
        //   next: `step1_branch` (branching from `row(primary[0])`)
        //   last: `primary[1..]` (branching from `row(primary[0])`, ending at `B - 1`!)
        let mut tokens = Vec::with_capacity(b_limit);
        let mut parent = [-1i32; Q4_VERIFY_MAX_B];
        let mut depth = [0usize; Q4_VERIFY_MAX_B];
        let mut alt_nodes = 0usize;

        tokens.push(cur_tok);
        parent[0] = -1;
        depth[0] = 0;

        let push_node = |tokens: &mut Vec<u32>,
                         parent: &mut [i32; Q4_VERIFY_MAX_B],
                         depth: &mut [usize; Q4_VERIFY_MAX_B],
                         tok: u32,
                         par: usize|
         -> usize {
            let idx = tokens.len();
            tokens.push(tok);
            parent[idx] = par as i32;
            depth[idx] = depth[par] + 1;
            idx
        };

        for br in &root_branches {
            let mut par = 0usize;
            for &tok in br {
                par = push_node(&mut tokens, &mut parent, &mut depth, tok, par);
                alt_nodes += 1;
            }
        }

        let p0_row = push_node(&mut tokens, &mut parent, &mut depth, primary[0], 0);
        if let Some(br1) = &step1_branch {
            let mut par = p0_row;
            for &tok in br1 {
                par = push_node(&mut tokens, &mut parent, &mut depth, tok, par);
                alt_nodes += 1;
            }
        }

        let mut cur_par = p0_row;
        for &tok in &primary[1..] {
            cur_par = push_node(&mut tokens, &mut parent, &mut depth, tok, cur_par);
        }

        let b = tokens.len();
        debug_assert!(b <= b_limit);
        debug_assert_eq!(cur_par, b - 1);

        // Compute ancestor row packing (`anc_lo`, `anc_hi`) and `s_fork[0..3]` allocation.
        let mut anc_lo = [0u32; Q4_VERIFY_MAX_B];
        let mut anc_hi = [0u32; Q4_VERIFY_MAX_B];
        for t in 0..b {
            let mut chain = [0usize; Q4_VERIFY_MAX_B];
            let mut d = depth[t];
            let mut node = t;
            loop {
                chain[d] = node;
                if d == 0 {
                    break;
                }
                node = parent[node] as usize;
                d -= 1;
            }
            let mut lo = 0u32;
            let mut hi = 0u32;
            for (j, &r) in chain.iter().enumerate().take(depth[t] + 1) {
                if j < 8 {
                    lo |= (r as u32 & 0xF) << (j * 4);
                } else {
                    hi |= (r as u32 & 0xF) << ((j - 8) * 4);
                }
            }
            anc_lo[t] = lo;
            anc_hi[t] = hi;
        }

        // Assign `s_fork[0..3]` slots ONLY to nodes whose state must be reloaded by a non-consecutive child.
        let mut node_fork_slot = [0xFu32; Q4_VERIFY_MAX_B];
        let mut next_fork_slot = 0u32;
        for (t, &par) in parent.iter().enumerate().take(b).skip(1) {
            let p = par as usize;
            if p != t - 1 && node_fork_slot[p] == 0xF {
                if (next_fork_slot as usize) >= WEAVER_MAX_FORK_SLOTS {
                    return None;
                }
                node_fork_slot[p] = next_fork_slot;
                next_fork_slot += 1;
            }
        }

        let mut fork_save_lo = 0xFFFF_FFFFu32;
        let mut fork_save_hi = 0xFFFF_FFFFu32;
        let mut fork_load_lo = 0xFFFF_FFFFu32;
        let mut fork_load_hi = 0xFFFF_FFFFu32;
        for t in 0..b {
            let fs = node_fork_slot[t];
            if fs < 4 {
                if t < 8 {
                    fork_save_lo = (fork_save_lo & !(0xFu32 << (t * 4))) | (fs << (t * 4));
                } else {
                    fork_save_hi =
                        (fork_save_hi & !(0xFu32 << ((t - 8) * 4))) | (fs << ((t - 8) * 4));
                }
            }
            if t > 0 {
                let p = parent[t] as usize;
                if p != t - 1 {
                    let fl = node_fork_slot[p];
                    if t < 8 {
                        fork_load_lo = (fork_load_lo & !(0xFu32 << (t * 4))) | (fl << (t * 4));
                    } else {
                        fork_load_hi =
                            (fork_load_hi & !(0xFu32 << ((t - 8) * 4))) | (fl << ((t - 8) * 4));
                    }
                }
            }
        }

        Some(Self {
            tokens,
            parent,
            depth,
            anc_lo,
            anc_hi,
            fork_save_lo,
            fork_save_hi,
            fork_load_lo,
            fork_load_hi,
            alt_nodes,
            main_leaf: b - 1,
        })
    }

    /// TAPS budget-constrained prefix-conditioned tree pruning (`#533`, unified with
    /// `CurveKCostModel::taps_prune_prefix_tree` and discrete CUDA Graph buckets
    /// `TAPS_GRAPH_BUCKETS_C1`).
    ///
    /// Returns `None` when TAPS prunes all secondary branches (so caller runs the zero-overhead
    /// linear fast path without paying multi-branch verify overhead).
    #[allow(clippy::too_many_arguments)]
    pub fn build_taps_pruned(
        cur_tok: u32,
        main_drafts: &[u32],
        p_d1: f32,
        alt_step0: Option<(u32, f32)>,
        alt_step1: Option<(u32, f32)>,
        mtp_drafts: &[u32],
        history: &[u32],
        cost: &crate::spec_curvek::CurveKCostModel,
        max_budget: usize,
        cap: usize,
    ) -> Option<(Self, usize)> {
        use crate::spec_curvek::{TapsCandidateNode, TAPS_GRAPH_BUCKETS_C1};
        let b_limit = max_budget.min(Q4_VERIFY_MAX_B);
        if b_limit < 3 || cap < 1 {
            return None;
        }
        let main_cap = main_drafts.len().min(cap).min(b_limit - 1);
        if main_cap == 0 && mtp_drafts.is_empty() {
            return None;
        }

        // Build candidate tree with prefix-conditioned survival probabilities:
        //   0: root (`cur_tok`, q = 1.0)
        //   main chain nodes with decaying conditional probability anchored at `p_d1`
        //   secondary nodes (`mtp`, `alt_step0` + suffix, `alt_step1` + suffix)
        let mut cands = Vec::with_capacity(Q4_VERIFY_MAX_B);
        cands.push(TapsCandidateNode {
            parent: None,
            cond_prob: 1.0,
            token: cur_tok,
        });
        let primary: &[u32] = if main_cap > 0 {
            &main_drafts[..main_cap]
        } else {
            let mc = mtp_drafts.len().min(cap).min(b_limit - 1);
            &mtp_drafts[..mc]
        };
        let mut main_idx = Vec::with_capacity(primary.len());
        let p0 = (p_d1 as f64).clamp(0.05, 0.99);
        for (j, &tok) in primary.iter().enumerate() {
            let par = if j == 0 { 0 } else { main_idx[j - 1] };
            let cp = if j == 0 {
                p0
            } else {
                (p0 * 0.85).clamp(0.10, 0.95)
            };
            let id = cands.len();
            cands.push(TapsCandidateNode {
                parent: Some(par),
                cond_prob: cp,
                token: tok,
            });
            main_idx.push(id);
        }

        let mut mtp_cand_idx: Vec<usize> = Vec::new();
        if main_cap > 0 && !mtp_drafts.is_empty() && mtp_drafts[0] != primary[0] {
            let id0 = cands.len();
            cands.push(TapsCandidateNode {
                parent: Some(0),
                cond_prob: (1.0 - p0).clamp(0.15, 0.70) * 0.55,
                token: mtp_drafts[0],
            });
            mtp_cand_idx.push(id0);
            if mtp_drafts.len() >= 2 && cap >= 2 {
                let id1 = cands.len();
                cands.push(TapsCandidateNode {
                    parent: Some(id0),
                    cond_prob: 0.45,
                    token: mtp_drafts[1],
                });
                mtp_cand_idx.push(id1);
            }
        }

        let mut alt0_cand: Option<(usize, u32, f32)> = None;
        if let Some((a0, cf0)) = alt_step0 {
            if a0 != primary[0] && mtp_drafts.first().copied() != Some(a0) {
                let id0 = cands.len();
                cands.push(TapsCandidateNode {
                    parent: Some(0),
                    cond_prob: (cf0 as f64).clamp(0.0, 1.0),
                    token: a0,
                });
                alt0_cand = Some((id0, a0, cf0));
                if cap >= 2 {
                    if let Some(suf1) = Self::suffix_bigram_next(history, cur_tok, a0) {
                        cands.push(TapsCandidateNode {
                            parent: Some(id0),
                            cond_prob: 0.55,
                            token: suf1,
                        });
                    }
                }
            }
        }

        let mut alt1_cand: Option<(usize, u32, f32)> = None;
        if main_cap >= 1 && cap >= 2 {
            if let Some((a1, cf1)) = alt_step1 {
                if primary.get(1).copied() != Some(a1) {
                    let id1 = cands.len();
                    cands.push(TapsCandidateNode {
                        parent: Some(main_idx[0]),
                        cond_prob: (cf1 as f64).clamp(0.0, 1.0),
                        token: a1,
                    });
                    alt1_cand = Some((id1, a1, cf1));
                }
            }
        }

        let dec = cost.taps_prune_prefix_tree(&cands, 1, b_limit, TAPS_GRAPH_BUCKETS_C1);
        let kept_main: Vec<u32> = main_idx
            .iter()
            .filter(|id| dec.selected_indices.contains(id))
            .map(|&id| cands[id].token)
            .collect();
        let kept_mtp: Vec<u32> = mtp_cand_idx
            .iter()
            .filter(|id| dec.selected_indices.contains(id))
            .map(|&id| cands[id].token)
            .collect();
        let kept_alt0 = alt0_cand.and_then(|(id, tok, cf)| {
            dec.selected_indices
                .contains(&id)
                .then_some((tok, cf.max(0.25)))
        });
        let kept_alt1 = alt1_cand.and_then(|(id, tok, cf)| {
            dec.selected_indices
                .contains(&id)
                .then_some((tok, cf.max(0.95)))
        });

        // If TAPS pruned all secondary branches, fall back to linear verify (`0` tree overhead!).
        if kept_mtp.is_empty() && kept_alt0.is_none() && kept_alt1.is_none() {
            return None;
        }
        let plan = Self::build_rollback_free(
            cur_tok,
            &kept_main,
            p_d1.max(0.25),
            kept_alt0,
            kept_alt1,
            &kept_mtp,
            history,
            dec.budget_bucket,
            cap,
        )?;
        Some((plan, dec.budget_bucket))
    }

    /// Packs ancestor chains (`anc_lo`/`anc_hi`) and `s_fork[0..3]` register save/load nibbles
    /// for a validated rollback-free topological tree (`parent[0] = -1`, `0 <= parent[t] < t`,
    /// `main_leaf == tokens.len() - 1`).
    pub(super) fn pack_plan(
        tokens: Vec<u32>,
        parent: [i32; Q4_VERIFY_MAX_B],
        depth: [usize; Q4_VERIFY_MAX_B],
        alt_nodes: usize,
    ) -> Option<Self> {
        let b = tokens.len();
        if !(2..=Q4_VERIFY_MAX_B_SSOT).contains(&b) {
            return None;
        }
        // Issue #1056: Fail-closed topological & depth validation via Lean 4 LowRustIR BEFORE
        // indexing `chain[d]` or casting `parent[node] as usize` (eliminates OOB/negative-wrap panic).
        for t in 0..b {
            let par = parent[t];
            let par_nonneg = par >= 0;
            let par_u = if par_nonneg { par as usize } else { 0 };
            let par_depth = if par_nonneg && par_u < b {
                depth[par_u]
            } else {
                0
            };
            if !weaver_validate_topo_node_ir(
                t as u64,
                b as u64,
                par_u as u64,
                depth[t] as u64,
                par_depth as u64,
                par_nonneg,
            ) {
                return None;
            }
        }
        let mut anc_lo = [0u32; Q4_VERIFY_MAX_B];
        let mut anc_hi = [0u32; Q4_VERIFY_MAX_B];
        for t in 0..b {
            let mut chain = [0usize; Q4_VERIFY_MAX_B];
            let mut d = depth[t];
            let mut node = t;
            loop {
                chain[d] = node;
                if d == 0 {
                    break;
                }
                node = parent[node] as usize;
                d -= 1;
            }
            let mut lo = 0u64;
            let mut hi = 0u64;
            for (j, &r) in chain.iter().enumerate().take(depth[t] + 1) {
                if j < 8 {
                    lo = weaver_pack_anc_nibble_ir(lo, j as u64, r as u64);
                } else {
                    hi = weaver_pack_anc_nibble_ir(hi, (j - 8) as u64, r as u64);
                }
            }
            anc_lo[t] = lo as u32;
            anc_hi[t] = hi as u32;
        }
        let mut node_fork_slot = [WEAVER_FORK_SLOT_NONE_SSOT; Q4_VERIFY_MAX_B];
        let mut next_fork_slot = 0u32;
        for (t, &par) in parent.iter().enumerate().take(b).skip(1) {
            let p = par as usize;
            if p != t - 1 && node_fork_slot[p] == WEAVER_FORK_SLOT_NONE_SSOT {
                if (next_fork_slot as usize) >= WEAVER_MAX_FORK_SLOTS {
                    return None;
                }
                node_fork_slot[p] = next_fork_slot;
                next_fork_slot += 1;
            }
        }
        let mut fork_save_lo = 0xFFFF_FFFFu32;
        let mut fork_save_hi = 0xFFFF_FFFFu32;
        let mut fork_load_lo = 0xFFFF_FFFFu32;
        let mut fork_load_hi = 0xFFFF_FFFFu32;
        for t in 0..b {
            let fs = node_fork_slot[t];
            if (fs as usize) < WEAVER_MAX_FORK_SLOTS {
                if t < 8 {
                    fork_save_lo =
                        weaver_set_fork_nibble_ir(fork_save_lo as u64, t as u64, fs as u64) as u32;
                } else {
                    fork_save_hi =
                        weaver_set_fork_nibble_ir(fork_save_hi as u64, (t - 8) as u64, fs as u64)
                            as u32;
                }
            }
            if t > 0 {
                let p = parent[t] as usize;
                if p != t - 1 {
                    let fl = node_fork_slot[p];
                    if t < 8 {
                        fork_load_lo =
                            weaver_set_fork_nibble_ir(fork_load_lo as u64, t as u64, fl as u64)
                                as u32;
                    } else {
                        fork_load_hi = weaver_set_fork_nibble_ir(
                            fork_load_hi as u64,
                            (t - 8) as u64,
                            fl as u64,
                        ) as u32;
                    }
                }
            }
        }
        Some(Self {
            tokens,
            parent,
            depth,
            anc_lo,
            anc_hi,
            fork_save_lo,
            fork_save_hi,
            fork_load_lo,
            fork_load_hi,
            alt_nodes,
            main_leaf: b - 1,
        })
    }

    /// Issue `#804` — Clean-room **PCTree (`arXiv:2608.02123`)** parent-conditioned draft tree
    /// builder within single-tile `B <= 16` (`SPEC_VERIFY_MAX_B`), host-only (`0` SM cost,
    /// `0` verification kernel changes, `0-ULP` exact parity).
    ///
    /// Allocates per-node branching width vs depth from parent-conditioned survival probabilities
    /// `Q(u) = Q(parent(u)) * P_cond(u | parent(u))`:
    /// - High-confidence parents stay deep & narrow along the main chain (or fall back to zero-cost
    ///   linear verify when no sibling clears the pruning threshold).
    /// - Low-confidence parents allocate shallow, wide sibling branches (`alt_step0` with its TRUE
    ///   parent-conditioned child `alt0_child = P(tok_1 | alt_step0)` from DFlash2's bigram head,
    ///   optional autoregressive MTP branch, and online context suffix bigrams when history >= 8).
    /// - Highest-probability main chain is always emitted LAST in rollback-free DFS order
    ///   (`main_leaf == B - 1`), preserving Weaver's `O(1)` rollback-free GDN swap.
    #[allow(clippy::too_many_arguments)]
    pub fn build_pctree(
        cur_tok: u32,
        raw_marginals: &[(u32, f32)],
        alt_step0: Option<(u32, f32)>,
        alt0_child: Option<(u32, f32)>,
        mtp_drafts: &[u32],
        history: &[u32],
        max_b: usize,
        cap: usize,
        branch_tau: f32,
        max_depth: usize,
    ) -> Option<Self> {
        let b_limit = max_b
            .min(crate::generated_spec::SPEC_VERIFY_WINDOW)
            .min(Q4_VERIFY_MAX_B);
        let d_limit = max_depth
            .clamp(2, 15)
            .min(cap)
            .min(b_limit.saturating_sub(1));
        if b_limit < 3 || d_limit < 1 || (raw_marginals.is_empty() && mtp_drafts.is_empty()) {
            return None;
        }

        #[derive(Clone, Copy)]
        struct CandNode {
            parent: Option<usize>,
            tok: u32,
            q: f32,
            depth: usize,
            is_main: bool,
        }

        let mut cands: Vec<CandNode> = Vec::with_capacity(32);
        cands.push(CandNode {
            parent: None,
            tok: cur_tok,
            q: 1.0,
            depth: 0,
            is_main: true,
        });

        let has_raw = !raw_marginals.is_empty();
        let p_d1 = raw_marginals.first().map_or(0.0, |&(_, cf)| cf);
        let alt0_p = alt_step0.map_or(0.0, |(_, cf)| cf);
        // High-confidence parent with weak runner-up -> keep deep narrow linear fast path (`0` overhead).
        if has_raw && p_d1 >= branch_tau && alt0_p < 0.26 && mtp_drafts.is_empty() {
            return None;
        }

        // Choose primary chain (placed LAST in DFS for Weaver O(1) rollback-free GDN swap):
        // When DFlash2 step-0 confidence is below MTP's expected accuracy (`p_d1 < 0.45`) and MTP
        // fired, promote MTP to primary so its full-accept path gets rollback-free O(1) swap,
        // while keeping DFlash2's top-1 + alt0 -> alt0_child as parent-conditioned siblings!
        let mtp_as_primary = !mtp_drafts.is_empty() && (!has_raw || p_d1 < 0.45);
        let mut main_cands: Vec<usize> = Vec::with_capacity(d_limit);
        if mtp_as_primary {
            let mut q_run = 1.0f32;
            let mut par = 0usize;
            for (j, &tok) in mtp_drafts.iter().take(d_limit).enumerate() {
                q_run *= if j == 0 { 0.62 } else { 0.50 };
                let idx = cands.len();
                cands.push(CandNode {
                    parent: Some(par),
                    tok,
                    q: q_run,
                    depth: j + 1,
                    is_main: true,
                });
                main_cands.push(idx);
                par = idx;
            }
        } else {
            let mut q_run = 1.0f32;
            let mut par = 0usize;
            for (j, &(tok, cf)) in raw_marginals.iter().take(d_limit).enumerate() {
                q_run *= cf.clamp(0.02, 0.999);
                let idx = cands.len();
                cands.push(CandNode {
                    parent: Some(par),
                    tok,
                    q: q_run,
                    depth: j + 1,
                    is_main: true,
                });
                main_cands.push(idx);
                par = idx;
            }
        }
        if main_cands.is_empty() {
            return None;
        }
        let main0_tok = cands[main_cands[0]].tok;
        let mut root_seen: Vec<u32> = vec![main0_tok];

        // 2. Secondary DFlash2 or MTP branch under root `0`:
        if mtp_as_primary && has_raw {
            // Graft DFlash2's top-1 chain as secondary branch under root `0`!
            let (d0, cf0) = raw_marginals[0];
            if !root_seen.contains(&d0) && cf0 >= 0.14 {
                root_seen.push(d0);
                let idx0 = cands.len();
                cands.push(CandNode {
                    parent: Some(0),
                    tok: d0,
                    q: cf0,
                    depth: 1,
                    is_main: false,
                });
                if d_limit >= 2 {
                    if let Some(&(d1, cf1)) = raw_marginals.get(1) {
                        if cf0 * cf1 >= 0.14 {
                            cands.push(CandNode {
                                parent: Some(idx0),
                                tok: d1,
                                q: cf0 * cf1,
                                depth: 2,
                                is_main: false,
                            });
                        }
                    }
                }
            }
        } else if !mtp_as_primary && !mtp_drafts.is_empty() {
            let m0 = mtp_drafts[0];
            if !root_seen.contains(&m0) {
                root_seen.push(m0);
                let q_m0 = (1.0 - p_d1).clamp(0.20, 0.85) * 0.68;
                let idx0 = cands.len();
                cands.push(CandNode {
                    parent: Some(0),
                    tok: m0,
                    q: q_m0,
                    depth: 1,
                    is_main: false,
                });
                if mtp_drafts.len() >= 2 && d_limit >= 2 {
                    cands.push(CandNode {
                        parent: Some(idx0),
                        tok: mtp_drafts[1],
                        q: q_m0 * 0.48,
                        depth: 2,
                        is_main: false,
                    });
                }
            }
        }

        // 3. TRUE parent-conditioned `alt_step0 -> alt0_child` subtree under root `0`:
        //    `q4_df2_select` computes `alt0_child` via `pred[alt0] * sg * succ[cid1]`, i.e.,
        //    `P(tok_1 | alt_step0)` — attaching it under `alt_step0` (its true parent!) enables
        //    depth-2+ multi-token rescues whenever `alt_step0` beats `primary[0]`.
        if let Some((a0, cf0)) = alt_step0 {
            if cf0 >= 0.16 && !root_seen.contains(&a0) {
                root_seen.push(a0);
                let idx_a0 = cands.len();
                cands.push(CandNode {
                    parent: Some(0),
                    tok: a0,
                    q: cf0,
                    depth: 1,
                    is_main: false,
                });
                let mut a0_child_seen: Option<u32> = None;
                if d_limit >= 2 {
                    if let Some((c1, cf1)) = alt0_child {
                        if cf0 * cf1 >= 0.14 {
                            let idx_c1 = cands.len();
                            cands.push(CandNode {
                                parent: Some(idx_a0),
                                tok: c1,
                                q: cf0 * cf1,
                                depth: 2,
                                is_main: false,
                            });
                            a0_child_seen = Some(c1);
                            if history.len() >= 8 && d_limit >= 3 {
                                if let Some(suf2) = Self::suffix_bigram_next(history, a0, c1) {
                                    cands.push(CandNode {
                                        parent: Some(idx_c1),
                                        tok: suf2,
                                        q: cf0 * cf1 * 0.55,
                                        depth: 3,
                                        is_main: false,
                                    });
                                }
                            }
                        }
                    }
                    // Context bigram continuation under `alt_step0` (fallback skipped when history < 8).
                    if history.len() >= 8 {
                        if let Some(suf1) = Self::suffix_bigram_next(history, cur_tok, a0) {
                            if a0_child_seen != Some(suf1) {
                                cands.push(CandNode {
                                    parent: Some(idx_a0),
                                    tok: suf1,
                                    q: cf0 * 0.45,
                                    depth: 2,
                                    is_main: false,
                                });
                            }
                        }
                    }
                }
            }
        }

        // 4. Online context-suffix siblings (ONLY when sufficient history >= 8 exists; `#804` #4).
        if history.len() >= 8 {
            let prev_tok = history[history.len() - 2];
            if let Some(suf_r) = Self::suffix_bigram_next(history, prev_tok, cur_tok) {
                if !root_seen.contains(&suf_r) {
                    root_seen.push(suf_r);
                    cands.push(CandNode {
                        parent: Some(0),
                        tok: suf_r,
                        q: (1.0 - p_d1).clamp(0.10, 0.50) * 0.42,
                        depth: 1,
                        is_main: false,
                    });
                }
            }
            if d_limit >= 2 && has_raw && !mtp_as_primary {
                let p_d2 = raw_marginals.get(1).map_or(0.0, |&(_, cf)| cf);
                let main1_tok = raw_marginals.get(1).map(|&(t, _)| t);
                if p_d2 < branch_tau {
                    if let Some(suf_p0) = Self::suffix_bigram_next(history, cur_tok, main0_tok) {
                        if main1_tok != Some(suf_p0) {
                            cands.push(CandNode {
                                parent: Some(main_cands[0]),
                                tok: suf_p0,
                                q: p_d1 * (1.0 - p_d2).clamp(0.15, 0.65) * 0.48,
                                depth: 2,
                                is_main: false,
                            });
                        }
                    }
                }
            }
        }

        // 5. Greedy max-`Q(u)` budget allocation within `B <= b_limit` and `<= 4` fork slots.
        //    Prunes dead low-probability tails (`Q < min_q = 0.18`) to cut wasted verify rows!
        let n_cands = cands.len();
        let mut selected = vec![false; n_cands];
        let mut child_cnt = vec![0usize; n_cands];
        selected[0] = true;
        selected[main_cands[0]] = true;
        child_cnt[0] = 1;
        let mut sel_count = 2usize;
        let mut fork_nodes = 0usize;
        let min_q: f32 = std::env::var("LEANSONIC_PCTREE_MIN_Q")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.22);

        while sel_count < b_limit {
            let mut best_u: Option<usize> = None;
            let mut best_q = min_q;
            for (u, cn) in cands.iter().enumerate().skip(1) {
                if selected[u] || cn.depth > d_limit {
                    continue;
                }
                let Some(p) = cn.parent else { continue };
                if !selected[p] {
                    continue;
                }
                let adds_fork = child_cnt[p] == 1;
                if adds_fork && fork_nodes >= WEAVER_MAX_FORK_SLOTS {
                    continue;
                }
                if cn.q > best_q || (best_u.is_none() && cn.q >= best_q) {
                    best_q = cn.q;
                    best_u = Some(u);
                }
            }
            let Some(u) = best_u else { break };
            selected[u] = true;
            sel_count += 1;
            let p = cands[u].parent.unwrap();
            if child_cnt[p] == 1 {
                fork_nodes += 1;
            }
            child_cnt[p] += 1;
        }

        let alt_selected = (1..n_cands)
            .filter(|&u| selected[u] && !cands[u].is_main)
            .count();
        if alt_selected == 0 {
            return None;
        }

        // 6. Emit selected subtree in rollback-free DFS order (non-main children BEFORE main child)
        //    so the primary chain's terminal leaf is ALWAYS row `B - 1` (`main_leaf == B - 1`)!
        let mut tokens = Vec::with_capacity(sel_count);
        let mut parent = [-1i32; Q4_VERIFY_MAX_B];
        let mut depth = [0usize; Q4_VERIFY_MAX_B];
        let mut alt_nodes = 0usize;

        fn dfs_emit(
            u: usize,
            par_row: i32,
            cands: &[CandNode],
            selected: &[bool],
            tokens: &mut Vec<u32>,
            parent: &mut [i32; Q4_VERIFY_MAX_B],
            depth: &mut [usize; Q4_VERIFY_MAX_B],
            alt_nodes: &mut usize,
        ) {
            let row = tokens.len();
            tokens.push(cands[u].tok);
            parent[row] = par_row;
            depth[row] = if par_row < 0 {
                0
            } else {
                depth[par_row as usize] + 1
            };
            if u > 0 && !cands[u].is_main {
                *alt_nodes += 1;
            }
            // Emit non-main children first so main chain always finishes LAST (`B - 1`).
            for (v, cn) in cands.iter().enumerate() {
                if selected[v] && cn.parent == Some(u) && !cn.is_main {
                    dfs_emit(
                        v, row as i32, cands, selected, tokens, parent, depth, alt_nodes,
                    );
                }
            }
            for (v, cn) in cands.iter().enumerate() {
                if selected[v] && cn.parent == Some(u) && cn.is_main {
                    dfs_emit(
                        v, row as i32, cands, selected, tokens, parent, depth, alt_nodes,
                    );
                }
            }
        }

        dfs_emit(
            0,
            -1,
            &cands,
            &selected,
            &mut tokens,
            &mut parent,
            &mut depth,
            &mut alt_nodes,
        );
        Self::pack_plan(tokens, parent, depth, alt_nodes)
    }
}

impl Qwen4GpuEngine {
    /// Verifies a general `B <= 16` rollback-free multi-branch tree (`WeaverTreePlan`) in a single
    /// Tensor Core tile pass (`0-ULP == Solo`).
    ///
    /// Returns `(emitted_tokens, accepted_drafts, rescued_on_alt, rb_free_swap)`.
    pub fn verify_weaver_tree_tokens(
        &mut self,
        plan: &WeaverTreePlan,
    ) -> Result<(Vec<u32>, usize, bool, bool), String> {
        let b = plan.tokens.len();
        if !(2..=Q4_VERIFY_MAX_B).contains(&b) {
            return Err(format!("invalid weaver tree size b={b}"));
        }
        let base_pos = self.pos;
        if base_pos + b > self.max_ctx {
            return Err(format!(
                "Qwen4 KV cache full at pos {} + b={b} > max_ctx {}",
                base_pos, self.max_ctx
            ));
        }
        self.ctx.bind_current()?;
        self.wait_pending_gdn_commit()?;
        self.ensure_active_slot_kv_rw(base_pos, base_pos + b)?;
        self.ensure_verify_pf_scratch_1660(b.max(32))?;
        let need_logits_bytes = Q4_VERIFY_MAX_B * Q4_VOCAB * 4;
        if self
            .d_logits_c4
            .as_ref()
            .is_none_or(|buf| buf.byte_len < need_logits_bytes)
        {
            self.d_logits_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, need_logits_bytes)?);
        }
        let need_argmax_bytes = Q4_VERIFY_MAX_B * 4;
        if self
            .d_argmax_c4
            .as_ref()
            .is_none_or(|buf| buf.byte_len < need_argmax_bytes)
        {
            self.d_argmax_c4 = Some(DeviceBuf::alloc_zeroed(&self.ctx, need_argmax_bytes)?);
        }
        if self.verify_snap.is_none() {
            self.verify_snap = Some(Q4VerifySnap::alloc(&self.ctx, &self.layers, self.max_ctx)?);
        }
        if self.mtp.is_some() && base_pos >= 1 {
            let need_cur_commit = self
                .mtp
                .as_ref()
                .is_some_and(|mtp| mtp.committed_pos + mtp.pending_toks.len() < base_pos);
            if need_cur_commit {
                let d_hc_ptr = self.d_hc.ptr;
                self.enqueue_mtp_pending(d_hc_ptr, &[plan.tokens[0]])?;
            } else if let Some(mtp) = &self.mtp {
                if mtp.pending_toks.is_empty() {
                    if let AttnLayerGpu::Qsa { idx_raw_k_ring, .. } = &mtp.layer0.attn {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                    idx_raw_k_ring.ptr,
                                    mtp.d_ring_snap.ptr,
                                    idx_raw_k_ring.byte_len,
                                    self.ctx.compute_stream,
                                ),
                                "DtoD(mtp_ring_restore_weaver)",
                            )?;
                        }
                    }
                }
            }
        }

        let mut ple_hist_states = [(0i64, 0i64); Q4_VERIFY_MAX_B];
        let (m, head_sizes, head_offsets, fp8_lut) = {
            let ple = self.layers[1]
                .ple
                .as_ref()
                .ok_or("Qwen4 missing layer-1 PLE")?;
            (
                ple.multipliers,
                ple.head_sizes,
                ple.head_offsets,
                ple.fp8_lut,
            )
        };
        let h_ple_ptr = self.pf_scratch.as_ref().unwrap().h_ple_emb[0].host_ptr as *mut f32;
        let ple_host = unsafe { core::slice::from_raw_parts_mut(h_ple_ptr, b * Q4_D) };
        let h_mt_ptr = self.verify_snap.as_ref().unwrap().h_meta_toks.host_ptr as *mut i32;
        let d_metas_base = self.verify_snap.as_ref().unwrap().d_metas_packed.ptr;
        let h_mt_slice = unsafe { core::slice::from_raw_parts_mut(h_mt_ptr, VERIFY_FORWARD_WORDS) };

        let init_p1: i64 = self.ple_prev1;
        let init_p2: i64 = self.ple_prev2;
        for t in 0..b {
            let (cur_p1, cur_p2): (i64, i64) = if t == 0 {
                (init_p1, init_p2)
            } else {
                ple_hist_states[plan.parent[t] as usize]
            };
            let s0 = plan.tokens[t] as i64;
            let s1 = cur_p1;
            let s2 = cur_p2;
            ple_hist_states[t] = (s0, s1);

            let rope_pos = base_pos + plan.depth[t];
            h_mt_slice[t * 2] = plan.tokens[t] as i32;
            h_mt_slice[t * 2 + 1] = rope_pos as i32;
            h_mt_slice[128 + t] = plan.tokens[t] as i32;

            let dst = &mut ple_host[t * Q4_D..(t + 1) * Q4_D];
            for h in 0..16usize {
                let mixed = if h < 8 {
                    s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                } else {
                    s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
                };
                let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
                let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
                let _ = fp8_lut;
                self.layers[1].ple.as_ref().unwrap().read_row_f32(
                    &self.sharded,
                    shard_idx,
                    row_idx,
                    &mut dst[h * 128..(h + 1) * 128],
                )?;
            }
        }

        let pf = self.pf_scratch.as_ref().unwrap();
        let pf_tok_ids = pf.tok_ids.ptr;
        let pf_hc = pf.hc.ptr;
        let pf_ple_emb = pf.ple_emb.ptr;
        let logits_b = self.d_logits_c4.as_ref().unwrap().ptr;

        // Populate `d_metas_packed[32..105]` for `tree_mode == 1`.
        h_mt_slice[32] = 0;
        h_mt_slice[33] = b as i32;
        h_mt_slice[34] = 0;
        h_mt_slice[35] = 0;
        h_mt_slice[36] = 1; // tree_mode = 1 (general Weaver parent-array tree!)
        for t in 0..Q4_VERIFY_MAX_B {
            h_mt_slice[37 + t] = plan.parent[t];
            h_mt_slice[53 + t] = plan.anc_lo[t] as i32;
            h_mt_slice[69 + t] = plan.anc_hi[t] as i32;
            h_mt_slice[85 + t] = t as i32;
        }
        h_mt_slice[101] = plan.fork_save_lo as i32;
        h_mt_slice[102] = plan.fork_save_hi as i32;
        h_mt_slice[103] = plan.fork_load_lo as i32;
        h_mt_slice[104] = plan.fork_load_hi as i32;
        h_mt_slice[128 + b] = -1;

        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    d_metas_base,
                    h_mt_ptr.cast(),
                    105 * 4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(weaver_metas_packed)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    pf_tok_ids,
                    h_mt_ptr.add(128).cast(),
                    (b + 1) * 4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(weaver_tok_ids)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    pf_ple_emb,
                    h_ple_ptr.cast(),
                    b * Q4_D * 4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(weaver_ple_emb)",
            )?;
        }

        // Reuse existing `verify_graphs[par][b]` (ZERO new verify graphs needed!).
        let need_sparse = base_pos + b > 2048;
        if self.verify_sparse_active != need_sparse {
            if let Some(vs) = self.verify_snap.as_mut() {
                vs.clear_graphs();
            }
            self.verify_sparse_active = need_sparse;
        }
        let dual_lut_on = self.ensure_dual_lut_step_1664(b)?;
        let use_verify_graph = crate::generated_low_ir::q4_dual_lut_graph_allowed_1664_ir(
            self.active_slot as u64,
            self.spilled_layers as u64,
            dual_lut_on,
            self.graph_capture_failed,
            b as u64,
        ) && {
            #[cfg(test)]
            {
                !self.exact_cpu_topk_ref
            }
            #[cfg(not(test))]
            {
                true
            }
        };
        if use_verify_graph {
            let par = self.ssm_parity as usize;
            let has_g = self
                .verify_snap
                .as_ref()
                .and_then(|vs| vs.verify_graphs[par].get(b).and_then(|g| g.as_ref()))
                .is_some();
            if !has_g {
                self.ctx.sync_compute()?;
                match CapturedGraphExec::capture(&self.ctx, |_| self.record_verify_forward(b)) {
                    Ok(g) => {
                        self.verify_snap.as_mut().unwrap().verify_graphs[par][b] = Some(g);
                    }
                    Err(e) => {
                        eprintln!(
                            "[Qwen4GpuEngine] Verify CUDA Graph capture disabled for b={b} ({e})"
                        );
                        self.graph_capture_failed = true;
                    }
                }
            }
        }
        if use_verify_graph {
            let par = self.ssm_parity as usize;
            if let Some(g) = self
                .verify_snap
                .as_ref()
                .and_then(|vs| vs.verify_graphs[par].get(b).and_then(|x| x.as_ref()))
            {
                g.replay()?;
            } else {
                self.record_verify_forward(b)?;
            }
        } else {
            self.record_verify_forward(b)?;
        }
        if let Some(df2) = &mut self.dflash2 {
            if df2.aux_overlap_c1_eligible(b) {
                df2.mark_aux_precomputed_c1(b);
            }
        }
        if dual_lut_on {
            self.enqueue_dual_lut_window_ids_dtoh_1664()?;
        }
        self.ctx.sync_compute()?;
        if dual_lut_on {
            self.step_dual_lut_hot_promotion_1664(1)?;
        }

        // Read greedy predictions for all `b` tree nodes and walk the accepted path from root `0`.
        let mut preds_i32 = [0i32; Q4_VERIFY_MAX_B];
        unsafe {
            let hp = self.verify_snap.as_ref().unwrap().h_preds_pinned.host_ptr as *const i32;
            for (i, slot) in preds_i32.iter_mut().take(b).enumerate() {
                *slot = core::ptr::read_volatile(hp.add(i));
            }
        }

        let mut win_path = [0i32; Q4_VERIFY_MAX_B];
        let mut emitted = Vec::with_capacity(b);
        let mut cur = 0usize;
        let mut k_keep = 1usize;
        win_path[0] = 0;

        loop {
            let pred = preds_i32[cur] as u32;
            emitted.push(pred);
            let mut next_child = None;
            for c in (cur + 1)..b {
                if plan.parent[c] == cur as i32 && plan.tokens[c] == pred {
                    next_child = Some(c);
                    break;
                }
            }
            if let Some(c) = next_child {
                win_path[k_keep] = c as i32;
                k_keep += 1;
                cur = c;
            } else {
                break;
            }
        }

        let acc = k_keep - 1;
        let last_row = cur;
        // Rescued on alt branch iff we accepted at least 1 token and our winning leaf is NOT on
        // the primary chain (or passed through an alt node before reaching `last_row`).
        let main_start = b.saturating_sub(plan.depth[plan.main_leaf]);
        let rescued_alt = acc >= 1 && last_row < main_start;

        self.observe_tok_slice(&emitted);
        self.pos = base_pos + k_keep;
        let (p1, p2) = ple_hist_states[last_row];
        self.ple_prev1 = p1;
        self.ple_prev2 = p2;

        // Compact DFlash2 target taps & MTP pending hidden states along `win_path[0..k_keep]`.
        if self.dflash2.is_some() {
            let mut kept_toks = [0u32; Q4_VERIFY_MAX_B];
            for j in 0..k_keep {
                kept_toks[j] = plan.tokens[win_path[j] as usize];
            }
            let head_ref = self.target_head_ref();
            if let Some(df2) = &mut self.dflash2 {
                df2.note_tokens(&kept_toks[..k_keep], head_ref)?;
                for (j, &wp) in win_path.iter().enumerate().take(k_keep) {
                    let r = wp as usize;
                    if r != j {
                        df2.compact_branch_taps(j, r, 1)?;
                    }
                }
                df2.commit_taps(k_keep)?;
            }
        }
        if self.mtp.is_some() && acc > 0 {
            for j in 0..acc {
                let r = win_path[j] as usize;
                self.enqueue_mtp_pending(pf_hc + (r * Q4_HC_D * 4) as u64, &emitted[j..j + 1])?;
            }
        }

        let pf_x = self.pf_scratch.as_ref().unwrap().x.ptr;
        let used_cert_head = !self.allow_bitset_active
            && !self.certified_rounding
            && (self.sampling_temp > 0.0
                || (self.cert_head.is_some() && matches!(self.lm_head, DenseWeight::Bf16(_))));
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    self.d_hc.ptr,
                    pf_hc + (last_row * Q4_HC_D * 4) as u64,
                    Q4_HC_D * 4,
                    self.ctx.compute_stream,
                ),
                "DtoD(weaver_hc_keep)",
            )?;
            if used_cert_head {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_last_logits_x.ptr,
                        pf_x + (last_row * Q4_D * 4) as u64,
                        Q4_D * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(weaver_last_x_keep)",
                )?;
            } else {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                        self.d_logits.ptr,
                        logits_b + (last_row * Q4_VOCAB * 4) as u64,
                        Q4_VOCAB * 4,
                        self.ctx.compute_stream,
                    ),
                    "DtoD(weaver_logits_keep)",
                )?;
            }
        }
        self.logits_dirty.set(used_cert_head);
        self.logits_dirty_forbid
            .set(used_cert_head && self.forbid_thinking);
        self.logits_dirty_allow_bitset.set(false);

        // Only device offsets alias forward metadata. Preserve the host source until readback.
        unsafe {
            let commit = h_mt_ptr.add(VERIFY_FORWARD_WORDS);
            core::ptr::write_volatile(commit, last_row as i32);
            for (j, &r) in win_path.iter().enumerate() {
                core::ptr::write_volatile(commit.add(1 + j), r);
            }
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    d_metas_base + 35 * 4,
                    commit.cast(),
                    4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(weaver_last_row)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    d_metas_base + 85 * 4,
                    commit.add(1).cast(),
                    Q4_VERIFY_MAX_B * 4,
                    self.ctx.compute_stream,
                ),
                "HtoDAsync(weaver_win_path)",
            )?;
        }

        // Rollback-Free GDN Commit (`#532`):
        // Because the highest-probability main chain is placed LAST (`main_leaf == b - 1`),
        // whenever `last_row == b - 1` the dual-parity `gdn_ssm0` buffer ALREADY holds the
        // exact `0-ULP` post-winning-path SSM state -> O(1) pointer swap (`0 us`, `0 B` copied,
        // skipping `q4_rb_gdn_ssm_all` completely!) + `q4_rb_conv_qsa_all` (`7.9 us`)!
        self.weaver_rb_total += 1;
        let rb_free_swap = self.active_slot == 0 && last_row == b - 1;
        if rb_free_swap {
            self.weaver_rb_free_hits += 1;
            self.swap_ssm_with_verify_snap();
            self.ssm_parity ^= 1;
            let vsnap = self.verify_snap.as_ref().unwrap();
            let mut rbm = vsnap.d_rb_meta.ptr;
            let mut sm = d_metas_base;
            let mut kk = k_keep as i32;
            let mut a_cq: [*mut c_void; 3] = [
                (&mut rbm as *mut CUdeviceptr).cast(),
                (&mut sm as *mut CUdeviceptr).cast(),
                (&mut kk as *mut i32).cast(),
            ];
            self.launch(
                self.fns.rb_conv_qsa_all,
                32,
                (self.num_layers + 1) as u32,
                256,
                &mut a_cq,
            )?;
        } else {
            let par = self.ssm_parity as usize;
            let use_state_graph = crate::generated_low_ir::q4_dual_lut_graph_allowed_1664_ir(
                self.active_slot as u64,
                self.spilled_layers as u64,
                dual_lut_on,
                self.graph_capture_failed,
                b as u64,
            );
            if use_state_graph {
                let has_rg = self
                    .verify_snap
                    .as_ref()
                    .and_then(|vs| vs.rollback_graphs[par].get(k_keep).and_then(|g| g.as_ref()))
                    .is_some();
                if !has_rg {
                    self.ctx.sync_compute()?;
                    match CapturedGraphExec::capture(&self.ctx, |_| {
                        self.record_verify_rollback(k_keep)
                    }) {
                        Ok(g) => {
                            self.verify_snap.as_mut().unwrap().rollback_graphs[par][k_keep] =
                                Some(g);
                        }
                        Err(e) => {
                            eprintln!(
                                "[Qwen4GpuEngine] Rollback CUDA Graph capture disabled for k_keep={k_keep} ({e})"
                            );
                            self.graph_capture_failed = true;
                        }
                    }
                }
            }
            if use_state_graph {
                if let Some(rg) = self
                    .verify_snap
                    .as_ref()
                    .and_then(|vs| vs.rollback_graphs[par].get(k_keep).and_then(|x| x.as_ref()))
                {
                    rg.replay()?;
                } else {
                    self.record_verify_rollback(k_keep)?;
                }
            } else {
                self.record_verify_rollback(k_keep)?;
            }
        }

        Ok((emitted, acc, rescued_alt, rb_free_swap))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weaver_tree_builder_enforces_topo_order_and_main_leaf_last() {
        let history = [10u32, 20, 30, 40, 10, 99, 77, 100, 200, 300];
        let plan = WeaverTreePlan::build_rollback_free(
            10,
            &[20, 30, 40],
            0.90,
            Some((99, 0.25)),
            Some((88, 0.25)),
            &[],
            &history,
            8,
            7,
        )
        .expect("should build multi-branch tree");

        let b = plan.tokens.len();
        assert!(b <= 8);
        assert_eq!(plan.main_leaf, b - 1);
        assert_eq!(plan.tokens[0], 10);
        assert_eq!(plan.tokens[b - 1], 40);
        assert_eq!(plan.parent[0], -1);
        for t in 1..b {
            assert!(
                plan.parent[t] >= 0 && (plan.parent[t] as usize) < t,
                "topological parent invariant violated at t={t}: parent={}",
                plan.parent[t]
            );
            assert_eq!(plan.depth[t], plan.depth[plan.parent[t] as usize] + 1);
        }
        // Suffix bigram (10, 99) -> 77 must be grafted as child of 99!
        assert!(plan.tokens.contains(&77));
        let idx_99 = plan.tokens.iter().position(|&x| x == 99).unwrap();
        let idx_77 = plan.tokens.iter().position(|&x| x == 77).unwrap();
        assert_eq!(plan.parent[idx_77], idx_99 as i32);
    }

    #[test]
    fn pctree_attaches_alt0_child_to_true_parent_and_respects_b_le_16_804() {
        let history = [1u32, 2, 3, 4, 5, 6, 7, 10, 99, 88, 77];
        // Low-confidence parent (p_d1 = 0.42 < 0.65) -> shallow & wide tree with alt0 -> alt0_child.
        let raw_marginals = [(20u32, 0.42f32), (30, 0.70), (40, 0.60), (50, 0.25)];
        let plan = WeaverTreePlan::build_pctree(
            10,
            &raw_marginals,
            Some((99, 0.34)),
            Some((88, 0.65)),
            &[],
            &history,
            6,
            7,
            0.65,
            7,
        )
        .expect("PCTree must build parent-conditioned multi-branch tree");

        let b = plan.tokens.len();
        assert!((3..=6).contains(&b) && b <= crate::generated_spec::SPEC_VERIFY_WINDOW);
        assert_eq!(plan.main_leaf, b - 1);
        assert_eq!(plan.tokens[0], 10);
        // `alt0_child = 88` MUST be attached under its TRUE parent `alt_step0 = 99`, NOT `20`!
        let idx_99 = plan
            .tokens
            .iter()
            .position(|&x| x == 99)
            .expect("alt_step0 present");
        let idx_88 = plan
            .tokens
            .iter()
            .position(|&x| x == 88)
            .expect("alt0_child present");
        assert_eq!(plan.parent[idx_99], 0);
        assert_eq!(plan.parent[idx_88], idx_99 as i32);
        for t in 1..b {
            assert!(plan.parent[t] >= 0 && (plan.parent[t] as usize) < t);
            assert_eq!(plan.depth[t], plan.depth[plan.parent[t] as usize] + 1);
        }

        // High-confidence parent (p_d1 = 0.92 >= 0.65, weak runner-up 0.04) -> linear fallback (`None`).
        let high_conf = [(20u32, 0.92f32), (30, 0.88), (40, 0.85)];
        assert!(
            WeaverTreePlan::build_pctree(
                10,
                &high_conf,
                Some((99, 0.04)),
                Some((88, 0.50)),
                &[],
                &history,
                6,
                7,
                0.65,
                7,
            )
            .is_none(),
            "High-confidence parent must fall back to zero-overhead linear chain"
        );

        // Cold-start / empty marginals & empty MTP -> safe fallback (`None`).
        assert!(
            WeaverTreePlan::build_pctree(10, &[], None, None, &[], &[], 6, 7, 0.65, 7).is_none()
        );
    }

    #[test]
    fn red_green_1056_pack_plan_fail_closed_and_nibble_parity() {
        // Hazard 1: malformed `depth[t] >= b` (or >= 16) MUST fail closed `None` (never OOB panic!).
        let mut parent = [-1i32; Q4_VERIFY_MAX_B];
        let mut depth = [0usize; Q4_VERIFY_MAX_B];
        parent[0] = -1;
        parent[1] = 0;
        depth[1] = 20; // Previously panicked `index out of bounds: the len is 16 but the index is 20`!
        assert!(
            WeaverTreePlan::pack_plan(vec![10, 20], parent, depth, 0).is_none(),
            "depth[t] >= b must return None instead of panicking"
        );

        // Hazard 2: negative `parent[t]` for `t > 0` MUST fail closed `None` (never wrap to usize::MAX!).
        let mut bad_par = [-1i32; Q4_VERIFY_MAX_B];
        let mut ok_depth = [0usize; Q4_VERIFY_MAX_B];
        bad_par[0] = -1;
        bad_par[1] = -2;
        ok_depth[1] = 1;
        assert!(
            WeaverTreePlan::pack_plan(vec![10, 20], bad_par, ok_depth, 0).is_none(),
            "negative parent[t] for t > 0 must return None"
        );

        // Hazard 3: non-topological parent (`parent[1] >= 1`) or bad root (`parent[0] >= 0`) -> None.
        let mut cycle_par = [-1i32; Q4_VERIFY_MAX_B];
        cycle_par[0] = -1;
        cycle_par[1] = 1;
        assert!(WeaverTreePlan::pack_plan(vec![10, 20], cycle_par, ok_depth, 0).is_none());
        let bad_root = [0i32; Q4_VERIFY_MAX_B];
        assert!(WeaverTreePlan::pack_plan(vec![10, 20], bad_root, ok_depth, 0).is_none());

        // Valid branching tree (0 -> 1, 0 -> 2 -> 3): bit-exact anc_lo and fork_save/load nibbles!
        let mut valid_par = [-1i32; Q4_VERIFY_MAX_B];
        let mut valid_dep = [0usize; Q4_VERIFY_MAX_B];
        valid_par[0] = -1;
        valid_par[1] = 0;
        valid_dep[1] = 1;
        valid_par[2] = 0;
        valid_dep[2] = 1;
        valid_par[3] = 2;
        valid_dep[3] = 2;
        let plan = WeaverTreePlan::pack_plan(vec![10, 99, 20, 30], valid_par, valid_dep, 1)
            .expect("valid tree packs cleanly");
        // Node 3 chain is [0, 2, 3] -> nibbles 0 | (2 << 4) | (3 << 8) = 0x320.
        assert_eq!(plan.anc_lo[3], 0x320);
        // Node 0 forks at node 2 (parent 0 != 2 - 1), so slot 0 saved at t=0 and loaded at t=2.
        assert_eq!(plan.fork_save_lo & 0xF, 0);
        assert_eq!((plan.fork_load_lo >> 8) & 0xF, 0);
        // LowRustIR clamp bounds check.
        assert_eq!(weaver_clamp_branch_tau_pct_ir(0), 10);
        assert_eq!(weaver_clamp_branch_tau_pct_ir(100), 95);
        assert_eq!(weaver_clamp_max_depth_ir(1), 2);
        assert_eq!(weaver_clamp_max_depth_ir(99), 15);
        assert_eq!(weaver_clamp_max_b_ir(1, 16), 3);
        assert_eq!(weaver_clamp_max_b_ir(32, 16), 16);
    }
}
