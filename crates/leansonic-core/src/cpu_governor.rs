//! Pure-Rust `std` dynamic CPU pool governor (`--cpu-governor` / `LEANSONIC_CPU_GOVERNOR=1`, Issue #367).
//!
//! Monitors external host CPU busy cores on Linux via `/proc/stat` minus `/proc/self/stat` and
//! kernel page-reclaim threads (`kswapd*`, `kcompactd*`, `khugepaged`) every `600 ms`, takes the
//! 3-sample median, and adjusts `active_workers` (`floor..=max_workers`) by at most 1 worker per
//! tick with hysteresis. On non-Linux hosts it is a safe no-op.
//!
//! Because `qwen38_cpu_moe.rs` reduces every output row independently in fixed `g = 0..G-1` order,
//! dynamically varying `active_workers` between layers preserves `5-Way 0-ULP` bit-exactness.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

/// Configuration for the opt-in dynamic CPU worker governor.
#[derive(Debug, Clone, Copy)]
pub struct CpuGovernorConfig {
    pub enabled: bool,
    pub floor: usize,
    pub max_workers: usize,
    pub sample_interval_ms: u64,
}

impl CpuGovernorConfig {
    pub fn from_env(max_workers: usize) -> Self {
        let max_w = max_workers.max(1);
        let enabled = std::env::var("LEANSONIC_CPU_GOVERNOR")
            .ok()
            .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "on"));
        let floor = std::env::var("LEANSONIC_CPU_GOVERNOR_FLOOR")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| 2usize.min(max_w))
            .clamp(1, max_w);
        Self {
            enabled,
            floor,
            max_workers: max_w,
            sample_interval_ms: 600,
        }
    }
}

/// Exact 3-sample median (`0` allocations).
#[inline]
pub fn median3(a: u32, b: u32, c: u32) -> u32 {
    let lo = a.min(b);
    let hi = a.max(b);
    c.clamp(lo, hi)
}

/// Pure 1-step hysteresis worker update matching `cpu_governor_bounds_and_step` in `CpuAvxMoe.lean`.
///
/// - `external_busy_x100`: median external busy cores scaled by 100 (e.g. `250` = 2.50 cores).
/// - Yields 1 worker per tick when `desired < current`.
/// - Reclaims 1 worker per tick only when external load has calmed by at least `50` (`0.50` core
///   hysteresis margin) below the next worker slot.
/// - Strictly preserves `floor <= next <= max_workers` and `|next - current| <= 1`.
#[inline]
pub fn step_governor_workers(
    current: usize,
    floor: usize,
    max_workers: usize,
    external_busy_x100: u32,
) -> usize {
    let max_w = max_workers.max(1);
    let fl = floor.clamp(1, max_w);
    let cur = current.clamp(fl, max_w);
    let ext_cores = ((external_busy_x100 + 50) / 100) as usize;
    let desired = max_w.saturating_sub(ext_cores).clamp(fl, max_w);
    if desired < cur {
        cur.saturating_sub(1).max(fl)
    } else if desired > cur {
        // Hysteresis: require 0.50 core extra headroom before ramping back up
        let ext_with_margin = ((external_busy_x100.saturating_add(50) + 50) / 100) as usize;
        let calm_desired = max_w.saturating_sub(ext_with_margin).clamp(fl, max_w);
        if calm_desired > cur {
            (cur + 1).min(max_w)
        } else {
            cur
        }
    } else {
        cur
    }
}

/// Returns `true` for Linux kernel page-reclaim / compaction thread names that should be excluded
/// from external busy CPU ticks (clean-room insight from Basalt `#878`).
#[inline]
pub fn is_kernel_reclaim_comm(comm: &str) -> bool {
    comm.starts_with("kswapd") || comm.starts_with("kcompactd") || comm == "khugepaged"
}

/// Parses the first `cpu ...` aggregate line of `/proc/stat` into `(busy_ticks, total_ticks)`.
pub fn parse_proc_stat_cpu(content: &str) -> Option<(u64, u64)> {
    let line = content.lines().find(|l| l.starts_with("cpu "))?;
    let vals: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|tok| tok.parse::<u64>().ok())
        .collect();
    if vals.len() < 4 {
        return None;
    }
    let idle = vals[3] + vals.get(4).copied().unwrap_or(0);
    let total: u64 = vals.iter().copied().sum();
    Some((total.saturating_sub(idle), total))
}

/// Parses `utime + stime` and `comm` from a `/proc/<pid>/stat` line (handles spaces inside `(comm)`).
pub fn parse_proc_pid_stat(content: &str) -> Option<(&str, u64)> {
    let open = content.find('(')?;
    let close = content.rfind(')')?;
    if close <= open {
        return None;
    }
    let comm = &content[open + 1..close];
    let rest = content.get(close + 2..)?;
    // After ") ", field 0 is state, ..., field 11 is utime, field 12 is stime
    let mut it = rest.split_whitespace();
    let utime: u64 = it.nth(11)?.parse().ok()?;
    let stime: u64 = it.next()?.parse().ok()?;
    Some((comm, utime.saturating_add(stime)))
}

#[cfg(target_os = "linux")]
fn sample_linux_ticks() -> Option<(u64, u64, u64, usize)> {
    let stat_txt = std::fs::read_to_string("/proc/stat").ok()?;
    let (total_busy, total_all) = parse_proc_stat_cpu(&stat_txt)?;
    let n_cpus = stat_txt
        .lines()
        .skip(1)
        .filter(|l| l.starts_with("cpu") && l.as_bytes().get(3).is_some_and(|b| b.is_ascii_digit()))
        .count()
        .max(1);
    let self_txt = std::fs::read_to_string("/proc/self/stat").ok()?;
    let (_, self_ticks) = parse_proc_pid_stat(&self_txt)?;
    let mut reclaim_ticks = 0u64;
    if let Ok(entries) = std::fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(s) = name.to_str() else { continue };
            if !s.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let stat_path = entry.path().join("stat");
            if let Ok(txt) = std::fs::read_to_string(stat_path) {
                if let Some((comm, ticks)) = parse_proc_pid_stat(&txt) {
                    if is_kernel_reclaim_comm(comm) {
                        reclaim_ticks = reclaim_ticks.saturating_add(ticks);
                    }
                }
            }
        }
    }
    Some((
        total_busy,
        total_all,
        self_ticks.saturating_add(reclaim_ticks),
        n_cpus,
    ))
}

/// Handle to the background dynamic CPU governor thread.
pub struct CpuGovernor {
    active_workers: Arc<AtomicUsize>,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl CpuGovernor {
    /// Starts the governor if `cfg.enabled` is true; otherwise binds `active_workers` to `max_workers`.
    pub fn start(cfg: CpuGovernorConfig, active_workers: Arc<AtomicUsize>) -> Self {
        let max_w = cfg.max_workers.max(1);
        let floor = cfg.floor.clamp(1, max_w);
        active_workers.store(max_w, Ordering::Release);
        let shutdown = Arc::new(AtomicBool::new(false));
        if !cfg.enabled || max_w <= floor {
            return Self {
                active_workers,
                shutdown,
                handle: None,
            };
        }

        #[cfg(target_os = "linux")]
        let handle = {
            let aw = Arc::clone(&active_workers);
            let sd = Arc::clone(&shutdown);
            let interval = Duration::from_millis(cfg.sample_interval_ms.max(100));
            Some(std::thread::spawn(move || {
                let Some(mut prev) = sample_linux_ticks() else {
                    return;
                };
                let mut ring = [0u32; 3];
                let mut ring_idx = 0usize;
                let mut filled = 0usize;
                while !sd.load(Ordering::Acquire) {
                    std::thread::sleep(interval);
                    if sd.load(Ordering::Acquire) {
                        break;
                    }
                    let Some(cur) = sample_linux_ticks() else {
                        continue;
                    };
                    let d_busy = cur.0.saturating_sub(prev.0);
                    let d_all = cur.1.saturating_sub(prev.1);
                    let d_own = cur.2.saturating_sub(prev.2);
                    let n_cpus = cur.3 as u64;
                    prev = cur;
                    if d_all == 0 {
                        continue;
                    }
                    let d_ext = d_busy.saturating_sub(d_own);
                    let ext_x100 = ((d_ext.saturating_mul(n_cpus).saturating_mul(100)) / d_all)
                        .min(u32::MAX as u64) as u32;
                    ring[ring_idx] = ext_x100;
                    ring_idx = (ring_idx + 1) % 3;
                    if filled < 3 {
                        filled += 1;
                    }
                    let med = if filled == 3 {
                        median3(ring[0], ring[1], ring[2])
                    } else {
                        ext_x100
                    };
                    let cur_w = aw.load(Ordering::Acquire);
                    let next_w = step_governor_workers(cur_w, floor, max_w, med);
                    if next_w != cur_w {
                        aw.store(next_w, Ordering::Release);
                    }
                }
            }))
        };

        #[cfg(not(target_os = "linux"))]
        let handle = {
            let _ = Duration::from_millis(cfg.sample_interval_ms);
            None
        };

        Self {
            active_workers,
            shutdown,
            handle,
        }
    }

    pub fn active_workers(&self) -> usize {
        self.active_workers.load(Ordering::Acquire)
    }
}

impl Drop for CpuGovernor {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn governor_median3_and_step_hysteresis_bounds() {
        assert_eq!(median3(100, 400, 250), 250);
        assert_eq!(median3(500, 100, 100), 100);
        assert_eq!(median3(0, 300, 600), 300);

        // Ramp down 1 worker at a time under heavy external load, never below floor
        let mut w = 8;
        for _ in 0..12 {
            let next = step_governor_workers(w, 2, 8, 700);
            assert!((2..=8).contains(&next));
            assert!(w.abs_diff(next) <= 1);
            w = next;
        }
        assert_eq!(w, 2);

        // Hysteresis holds steady when external load is barely below current slot
        assert_eq!(step_governor_workers(4, 2, 8, 360), 4);
        // Ramps back up 1 worker at a time once external load drops clearly
        assert_eq!(step_governor_workers(4, 2, 8, 100), 5);
    }

    #[test]
    fn proc_stat_and_reclaim_parsers_handle_spaces_and_kswapd() {
        let stat = "cpu  1000 100 400 8000 500 0 0 0 0 0\ncpu0 500 50 200 4000 250 0 0 0 0 0\n";
        assert_eq!(parse_proc_stat_cpu(stat), Some((1500, 10000)));

        let p1 = "42 (kswapd0) S 2 0 0 0 -1 69238848 0 0 0 0 123 456 0 0 20 0 1 0 100 0 0\n";
        let (c1, t1) = parse_proc_pid_stat(p1).unwrap();
        assert_eq!(c1, "kswapd0");
        assert_eq!(t1, 579);
        assert!(is_kernel_reclaim_comm(c1));
        assert!(is_kernel_reclaim_comm("kcompactd0"));
        assert!(is_kernel_reclaim_comm("khugepaged"));
        assert!(!is_kernel_reclaim_comm("rustc"));

        let p2 = "99 (my worker (1)) R 1 2 3 4 5 0 0 0 0 0 10 20 0 0\n";
        let (c2, t2) = parse_proc_pid_stat(p2).unwrap();
        assert_eq!(c2, "my worker (1)");
        assert_eq!(t2, 30);
    }
}
