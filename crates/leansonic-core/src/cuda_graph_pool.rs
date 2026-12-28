//! Issue `#1527` Phase 2: Unified CUDA Graph Lifecycle Pool (`GraphCachePool<K>` & `GraphBucketCache`).
//!
//! Consolidates `CapturedGraphExec` warmup, capture, replay, generation-based invalidation,
//! cold-capture EMA protection (`was_warm` / `!captured_this_step`), and pre-drop stream
//! synchronization (`#913`) across all 6 Blackwell model engines (`Qwen4`, `Qwen3.8`,
//! `Inkling-2`, `Muse-Glimmer`, `NemoChonk`, `Dory2`).
//!
//! Zero dynamic dispatch on hot paths, `+0 B` extra VRAM, strict `0-ULP` identity.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

use crate::cuda_ffi::{check_cu, CUstream, CapturedGraphExec, CudaContextHandle};

/// Outcome returned by a single `GraphCachePool` / `GraphBucketCache` execution step.
///
/// Callers feed `outcome.should_record_ema()` into `CurveK` / bucket timing EMAs so one-time
/// cold CUDA Graph capture spikes never distort online speculative-depth calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphExecOutcome {
    /// `true` when an already-captured graph was replayed on this step.
    pub was_warm: bool,
    /// `true` when a fresh graph was captured during this step (cold capture latency).
    pub captured_this_step: bool,
    /// Monotonic capture generation counter after this step.
    pub capture_gen: u64,
}

impl GraphExecOutcome {
    /// Returns `true` iff this step's wall-clock timing is safe to include in online EMA
    /// step-time calibration (excludes cold CUDA Graph capture steps).
    #[inline]
    pub const fn should_record_ema(self) -> bool {
        !self.captured_this_step
    }
}

struct CachedGraphEntry {
    exec: CapturedGraphExec,
    last_used_tick: u64,
}

/// Synchronizes `ctx.compute_stream` before dropping any `CapturedGraphExec` (`#913`) so
/// in-flight asynchronous graph replays never race against `cuGraphExecDestroy`.
#[inline]
fn sync_before_drop(ctx: Option<&CudaContextHandle>) -> Result<(), String> {
    if let Some(c) = ctx {
        unsafe {
            check_cu(
                (c.api.cuStreamSynchronize)(c.compute_stream),
                "cuStreamSynchronize(graph_pool_drop)",
            )?;
        }
    }
    Ok(())
}

/// Generic bounded-capacity CUDA Graph cache keyed by an arbitrary structural key `K`
/// (e.g. `(bucket_idx, kv_mode, pos_tier, num_loops)`).
pub struct GraphCachePool<K: Eq + Hash + Clone> {
    max_entries: usize,
    tick: u64,
    capture_gen: u64,
    hits: u64,
    captures: u64,
    eager_runs: u64,
    evictions: u64,
    entries: HashMap<K, CachedGraphEntry>,
}

impl<K: Eq + Hash + Clone> GraphCachePool<K> {
    /// Creates a new graph cache pool retaining at most `max_entries` captured graphs
    /// (`max_entries == 0` disables caching and always runs eagerly).
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            tick: 0,
            capture_gen: 0,
            hits: 0,
            captures: 0,
            eager_runs: 0,
            evictions: 0,
            entries: HashMap::with_capacity(max_entries.min(64)),
        }
    }

    #[inline]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn capture_gen(&self) -> u64 {
        self.capture_gen
    }

    #[inline]
    pub fn is_warm(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }

    #[inline]
    pub fn stats(&self) -> (u64, u64, u64, u64) {
        (self.hits, self.captures, self.eager_runs, self.evictions)
    }

    /// Replays a cached graph for `key` if present; otherwise captures (when `allow_capture &&
    /// max_entries > 0`) and replays it, or falls back to eager launch on `ctx.compute_stream`.
    pub fn run_or_capture<F>(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        key: K,
        allow_capture: bool,
        record_fn: F,
    ) -> Result<GraphExecOutcome, String>
    where
        F: FnOnce(CUstream) -> Result<(), String>,
    {
        self.tick = self.tick.wrapping_add(1);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used_tick = self.tick;
            entry.exec.replay()?;
            self.hits = self.hits.saturating_add(1);
            return Ok(GraphExecOutcome {
                was_warm: true,
                captured_this_step: false,
                capture_gen: self.capture_gen,
            });
        }

        if !allow_capture
            || crate::generated_low_ir::audit29_u64_eq_1615_ir(self.max_entries as u64, 0)
        {
            record_fn(ctx.compute_stream)?;
            self.eager_runs = self.eager_runs.saturating_add(1);
            return Ok(GraphExecOutcome {
                was_warm: false,
                captured_this_step: false,
                capture_gen: self.capture_gen,
            });
        }

        // Evict LRU entry before inserting when at capacity (with #913 pre-drop stream sync).
        if crate::generated_low_ir::graph_pool_needs_evict_1615_ir(
            self.entries.len() as u64,
            self.max_entries as u64,
        ) {
            if let Some(victim_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used_tick)
                .map(|(k, _)| k.clone())
            {
                sync_before_drop(Some(ctx.as_ref()))?;
                self.entries.remove(&victim_key);
                self.evictions = self.evictions.saturating_add(1);
            }
        }

        let exec = CapturedGraphExec::capture(ctx, record_fn)?;
        exec.replay()?;
        self.capture_gen = self.capture_gen.wrapping_add(1);
        self.captures = self.captures.saturating_add(1);
        self.entries.insert(
            key,
            CachedGraphEntry {
                exec,
                last_used_tick: self.tick,
            },
        );
        Ok(GraphExecOutcome {
            was_warm: false,
            captured_this_step: true,
            capture_gen: self.capture_gen,
        })
    }

    /// Invalidates a single key, synchronizing `ctx.compute_stream` before drop (`#913`).
    pub fn invalidate_key(
        &mut self,
        key: &K,
        ctx: Option<&CudaContextHandle>,
    ) -> Result<bool, String> {
        if !self.entries.contains_key(key) {
            return Ok(false);
        }
        sync_before_drop(ctx)?;
        self.entries.remove(key);
        self.capture_gen = self.capture_gen.wrapping_add(1);
        Ok(true)
    }

    /// Drops all captured graphs with `#913` pre-drop stream synchronization and advances `capture_gen`.
    pub fn invalidate_all(&mut self, ctx: Option<&CudaContextHandle>) -> Result<(), String> {
        if !self.entries.is_empty() {
            sync_before_drop(ctx)?;
            self.entries.clear();
        }
        self.capture_gen = self.capture_gen.wrapping_add(1);
        Ok(())
    }
}

/// Zero-allocation fixed-bucket CUDA Graph cache (`0..N`) for decode / speculative verify buckets.
///
/// Mirrors the hot-path layout used by `Muse-Glimmer`, `Dory2`, `Qwen4`, `Qwen3.8`, `Inkling-2`,
/// and `NemoChonk` with `0` heap lookups per step and unified `#913` drop/invalidation semantics.
pub struct GraphBucketCache<const N: usize> {
    slots: [Option<CapturedGraphExec>; N],
    capture_gen: u64,
    hits: u64,
    captures: u64,
    eager_runs: u64,
}

impl<const N: usize> Default for GraphBucketCache<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> GraphBucketCache<N> {
    pub fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            capture_gen: 0,
            hits: 0,
            captures: 0,
            eager_runs: 0,
        }
    }

    #[inline]
    pub fn capture_gen(&self) -> u64 {
        self.capture_gen
    }

    #[inline]
    pub fn is_warm(&self, bucket_idx: usize) -> bool {
        crate::generated_low_ir::graph_bucket_in_bounds_1615_ir(bucket_idx as u64, N as u64)
            && self.slots[bucket_idx].is_some()
    }

    #[inline]
    pub fn warm_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    #[inline]
    pub fn stats(&self) -> (u64, u64, u64) {
        (self.hits, self.captures, self.eager_runs)
    }

    /// Executes bucket `bucket_idx`: replays cached graph when warm, captures + replays on miss
    /// when `allow_capture`, or runs eagerly when `!allow_capture` / out-of-bounds.
    pub fn run_or_capture<F>(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
        bucket_idx: usize,
        allow_capture: bool,
        record_fn: F,
    ) -> Result<GraphExecOutcome, String>
    where
        F: FnOnce(CUstream) -> Result<(), String>,
    {
        let in_bounds =
            crate::generated_low_ir::graph_bucket_in_bounds_1615_ir(bucket_idx as u64, N as u64);
        if in_bounds {
            if let Some(exec) = self.slots[bucket_idx].as_ref() {
                exec.replay()?;
                self.hits = self.hits.saturating_add(1);
                return Ok(GraphExecOutcome {
                    was_warm: true,
                    captured_this_step: false,
                    capture_gen: self.capture_gen,
                });
            }
            if crate::generated_low_ir::graph_pool_should_capture_1615_ir(
                in_bounds,
                false,
                allow_capture,
            ) {
                let exec = CapturedGraphExec::capture(ctx, record_fn)?;
                exec.replay()?;
                self.slots[bucket_idx] = Some(exec);
                self.capture_gen = self.capture_gen.wrapping_add(1);
                self.captures = self.captures.saturating_add(1);
                return Ok(GraphExecOutcome {
                    was_warm: false,
                    captured_this_step: true,
                    capture_gen: self.capture_gen,
                });
            }
        }
        record_fn(ctx.compute_stream)?;
        self.eager_runs = self.eager_runs.saturating_add(1);
        Ok(GraphExecOutcome {
            was_warm: false,
            captured_this_step: false,
            capture_gen: self.capture_gen,
        })
    }

    /// Invalidates all buckets with `#913` pre-drop stream sync and advances `capture_gen`.
    pub fn invalidate_all(&mut self, ctx: Option<&CudaContextHandle>) -> Result<(), String> {
        if self.warm_count() > 0 {
            sync_before_drop(ctx)?;
            for s in &mut self.slots {
                *s = None;
            }
        }
        self.capture_gen = self.capture_gen.wrapping_add(1);
        Ok(())
    }
}

/// Pure Lean-contract state-machine model for `GraphCachePool` transitions (used by CPU Gate 3/5
/// verification without requiring a physical CUDA device).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphPoolModel<K: Eq + Hash + Clone> {
    max_entries: usize,
    tick: u64,
    capture_gen: u64,
    entries: HashMap<K, u64>,
}

impl<K: Eq + Hash + Clone> GraphPoolModel<K> {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            tick: 0,
            capture_gen: 0,
            entries: HashMap::new(),
        }
    }

    pub fn step(&mut self, key: K, allow_capture: bool) -> GraphExecOutcome {
        self.tick = self.tick.wrapping_add(1);
        if let Some(t) = self.entries.get_mut(&key) {
            *t = self.tick;
            return GraphExecOutcome {
                was_warm: true,
                captured_this_step: false,
                capture_gen: self.capture_gen,
            };
        }
        if !allow_capture || self.max_entries == 0 {
            return GraphExecOutcome {
                was_warm: false,
                captured_this_step: false,
                capture_gen: self.capture_gen,
            };
        }
        if self.entries.len() >= self.max_entries {
            if let Some(victim) = self
                .entries
                .iter()
                .min_by_key(|(_, &t)| t)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&victim);
            }
        }
        self.capture_gen = self.capture_gen.wrapping_add(1);
        self.entries.insert(key, self.tick);
        GraphExecOutcome {
            was_warm: false,
            captured_this_step: true,
            capture_gen: self.capture_gen,
        }
    }

    pub fn invalidate_all(&mut self) {
        self.entries.clear();
        self.capture_gen = self.capture_gen.wrapping_add(1);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn is_warm(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }

    pub fn capture_gen(&self) -> u64 {
        self.capture_gen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn red_green_1527_graph_pool_ema_guard_lru_and_generation_invariants() {
        let mut pool: GraphPoolModel<(u8, u8)> = GraphPoolModel::new(2);
        // Step 1: cold capture -> excluded from EMA (`should_record_ema == false`), gen bumps to 1.
        let o1 = pool.step((1, 0), true);
        assert!(!o1.was_warm);
        assert!(o1.captured_this_step);
        assert!(!o1.should_record_ema());
        assert_eq!(o1.capture_gen, 1);

        // Step 2: warm replay -> included in EMA (`should_record_ema == true`), gen unchanged.
        let o2 = pool.step((1, 0), true);
        assert!(o2.was_warm);
        assert!(!o2.captured_this_step);
        assert!(o2.should_record_ema());
        assert_eq!(o2.capture_gen, 1);

        // Step 3: fill second slot, then touch (1, 0) so (2, 0) becomes LRU.
        let _ = pool.step((2, 0), true);
        let _ = pool.step((1, 0), true);
        assert_eq!(pool.len(), 2);

        // Step 4: insert third key -> evicts LRU (2, 0), keeps (1, 0), capacity strictly <= 2.
        let o4 = pool.step((3, 0), true);
        assert_eq!(pool.len(), 2);
        assert!(pool.is_warm(&(1, 0)));
        assert!(!pool.is_warm(&(2, 0)));
        assert!(pool.is_warm(&(3, 0)));
        assert_eq!(o4.capture_gen, 3);

        // Step 5: eager fallback when allow_capture=false does not evict or bump gen.
        let o5 = pool.step((9, 9), false);
        assert!(!o5.was_warm && !o5.captured_this_step && o5.should_record_ema());
        assert_eq!(o5.capture_gen, 3);
        assert_eq!(pool.len(), 2);

        // Step 6: invalidate_all clears warm entries and advances generation.
        pool.invalidate_all();
        assert!(pool.is_empty());
        assert!(!pool.is_warm(&(1, 0)));
        assert_eq!(pool.capture_gen(), 4);
    }

    #[test]
    fn red_green_1527_zero_capacity_pool_fails_closed_to_eager() {
        let mut pool: GraphPoolModel<u32> = GraphPoolModel::new(0);
        let out = pool.step(42, true);
        assert!(!out.was_warm);
        assert!(!out.captured_this_step);
        assert!(pool.is_empty());
        assert_eq!(pool.capture_gen(), 0);
    }

    #[test]
    fn bucket_cache_default_empty_and_invalidate_bumps_gen() {
        let mut cache: GraphBucketCache<8> = GraphBucketCache::new();
        assert_eq!(cache.warm_count(), 0);
        assert!(!cache.is_warm(0));
        assert!(!cache.is_warm(99));
        cache.invalidate_all(None).unwrap();
        assert_eq!(cache.capture_gen(), 1);
    }
}
