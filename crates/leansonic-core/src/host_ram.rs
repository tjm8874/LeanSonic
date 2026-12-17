//! Host & Linux cgroup v2/v1 available RAM probing (#664, #683).
//!
//! Shared across model loading (`qwen38_gpu`) and serving state caches (`PromptParkPool`)
//! so default memory budgets never exceed container cgroup limits or host `MemAvailable`.

use crate::generated_low_ir::{
    cgroup_avail_bytes_ir, cgroup_v1_limit_is_bounded_ir, effective_host_ram_bytes_ir,
    should_trim_heap_ir,
};
use crate::generated_spec::{
    CGROUP_V1_UNLIMITED_THRESHOLD_SSOT, HEAP_TRIM_MIN_DESTROYED_BYTES_SSOT,
};
use std::path::Path;

/// Linux cgroup v1 "unlimited" sentinel threshold (`>= 1 EiB` treated as unlimited; `#664`, `#1081` Lean SSOT).
pub const CGROUP_V1_UNLIMITED_THRESHOLD: u64 = CGROUP_V1_UNLIMITED_THRESHOLD_SSOT;

/// Combine `/proc/meminfo` `MemAvailable` with an optional Linux cgroup v2/v1 available limit
/// (`min(mem_avail, cgroup_avail)` when both are known; `#664`, `#1081` Lean SSOT).
pub fn effective_host_ram_bytes(mem_avail: usize, cgroup_avail: Option<usize>) -> usize {
    let (has_cg, cg) = match cgroup_avail {
        Some(v) => (true, v as u64),
        None => (false, 0u64),
    };
    effective_host_ram_bytes_ir(mem_avail as u64, has_cg, cg) as usize
}

/// Parse cgroup v2 `memory.max` and `memory.current` text into remaining available bytes (`#664`, `#1081`).
/// Returns `None` if `memory.max` is `"max"` or unparseable.
pub fn parse_cgroup_v2_available(max_txt: &str, current_txt: &str) -> Option<usize> {
    let max_s = max_txt.trim();
    if max_s.is_empty() || max_s.eq_ignore_ascii_case("max") {
        return None;
    }
    let limit = max_s.parse::<u64>().ok()?;
    let current = current_txt.trim().parse::<u64>().unwrap_or(0);
    Some(cgroup_avail_bytes_ir(limit, current).min(usize::MAX as u64) as usize)
}

/// Parse cgroup v1 `memory.limit_in_bytes` and `memory.usage_in_bytes` text into remaining
/// available bytes (`#664`, `#1081`). Returns `None` if the limit is unset / sentinel unlimited (`>= 1 EiB`).
pub fn parse_cgroup_v1_available(limit_txt: &str, usage_txt: &str) -> Option<usize> {
    let limit = limit_txt.trim().parse::<u64>().ok()?;
    if !cgroup_v1_limit_is_bounded_ir(limit) {
        return None;
    }
    let usage = usage_txt.trim().parse::<u64>().unwrap_or(0);
    Some(cgroup_avail_bytes_ir(limit, usage).min(usize::MAX as u64) as usize)
}

/// Read cgroup v2 (or v1 fallback) available memory bytes from a cgroup root directory
/// (production `/sys/fs/cgroup`, or a temporary mock directory in unit tests; #664).
pub fn read_cgroup_available_bytes_from_root(root: &Path) -> Option<usize> {
    // 1. cgroup v2 at root (`/sys/fs/cgroup/memory.max` + `memory.current`)
    if let Ok(max_txt) = std::fs::read_to_string(root.join("memory.max")) {
        let cur_txt = std::fs::read_to_string(root.join("memory.current")).unwrap_or_default();
        if let Some(avail) = parse_cgroup_v2_available(&max_txt, &cur_txt) {
            return Some(avail);
        }
    }
    // 2. cgroup v1 fallback (`/sys/fs/cgroup/memory/memory.limit_in_bytes` + `memory.usage_in_bytes`)
    let v1_dir = root.join("memory");
    if let Ok(lim_txt) = std::fs::read_to_string(v1_dir.join("memory.limit_in_bytes")) {
        let use_txt =
            std::fs::read_to_string(v1_dir.join("memory.usage_in_bytes")).unwrap_or_default();
        if let Some(avail) = parse_cgroup_v1_available(&lim_txt, &use_txt) {
            return Some(avail);
        }
    }
    None
}

fn read_proc_meminfo_available_bytes() -> Option<usize> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb_str) = rest.split_whitespace().next() {
                if let Ok(kb) = kb_str.parse::<usize>() {
                    return Some(kb.saturating_mul(1024));
                }
            }
        }
    }
    None
}

fn read_linux_cgroup_available_bytes() -> Option<usize> {
    let root = Path::new("/sys/fs/cgroup");
    if let Some(avail) = read_cgroup_available_bytes_from_root(root) {
        return Some(avail);
    }
    // Nested cgroup v2 hierarchy (`0::<rel_path>` in `/proc/self/cgroup`)
    if let Ok(cg_txt) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in cg_txt.lines() {
            if let Some(rel) = line.strip_prefix("0::") {
                let rel = rel.trim().trim_start_matches('/');
                if !rel.is_empty() {
                    if let Some(avail) = read_cgroup_available_bytes_from_root(&root.join(rel)) {
                        return Some(avail);
                    }
                }
            }
        }
    }
    None
}

/// Probe currently available Host/cgroup RAM in bytes (#683).
///
/// Returns `Some(min(MemAvailable, cgroup_avail))` on Linux hosts/containers where either
/// `/proc/meminfo` or `/sys/fs/cgroup` is readable, or `None` when neither probe is available
/// (e.g., non-Linux development hosts).
pub fn probe_available_host_ram_bytes() -> Option<usize> {
    let mem_avail = read_proc_meminfo_available_bytes();
    let cg_avail = read_linux_cgroup_available_bytes();
    match (mem_avail, cg_avail) {
        (Some(m), Some(c)) => Some(m.min(c)),
        (Some(m), None) => Some(m),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    }
}

/// Convenience helper returning `available_host_ram_bytes` (`0` when unavailable).
pub fn available_host_ram_bytes() -> usize {
    probe_available_host_ram_bytes().unwrap_or(0)
}

/// Minimum destroyed host buffer size (`8 MiB`) required before invoking Linux `glibc`
/// `malloc_trim(0)` (`#830`, `#1081` Lean SSOT).
pub const HEAP_TRIM_MIN_DESTROYED_BYTES: usize = HEAP_TRIM_MIN_DESTROYED_BYTES_SSOT;

/// Pure threshold predicate deciding whether a single aggregated eviction/drop destroyed
/// enough host memory (`>= 8 MiB`) to warrant trimming the Linux `glibc` heap (`#830`, `#1081` Lean SSOT).
#[inline]
pub const fn should_trim_heap(destroyed_bytes: usize) -> bool {
    should_trim_heap_ir(destroyed_bytes as u64)
}

/// Reclaim freed arena pages from Linux `glibc` `[heap]` back to the OS (`#830`).
///
/// Uses a zero-dependency `extern "C"` binding to `glibc`'s `malloc_trim(0)` on
/// `target_os = "linux", target_env = "gnu"`. Returns `true` if `malloc_trim(0)`
/// actually released pages back to the OS, and `false` on non-glibc / non-Linux
/// platforms (safe no-op).
#[inline]
pub fn release_free_heap_if_linux() -> bool {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        // SAFETY: `malloc_trim(0)` is a thread-safe glibc heap maintenance call that only
        // returns unused top/arena pages to the OS without invalidating any live allocation.
        unsafe { malloc_trim(0) != 0 }
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        false
    }
}

/// Parse `/proc/self/smaps` text and sum `Rss:` bytes across all `[heap]` mappings (`#830`).
pub fn parse_proc_smaps_heap_rss_bytes(smaps_txt: &str) -> Option<usize> {
    let mut in_heap = false;
    let mut saw_heap = false;
    let mut total_bytes: usize = 0;
    for line in smaps_txt.lines() {
        let first_tok = line.split_whitespace().next().unwrap_or("");
        if !first_tok.ends_with(':') {
            in_heap = line.trim_end().ends_with("[heap]");
            if in_heap {
                saw_heap = true;
            }
        } else if in_heap {
            if let Some(rest) = line.strip_prefix("Rss:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<usize>() {
                        total_bytes = total_bytes.saturating_add(kb.saturating_mul(1024));
                    }
                }
            }
        }
    }
    if saw_heap {
        Some(total_bytes)
    } else {
        None
    }
}

/// Probe the current process `[heap]` RSS in bytes via `/proc/self/smaps` on Linux (`#830`).
/// Returns `None` on non-Linux hosts or if `/proc/self/smaps` is unavailable.
pub fn probe_proc_self_heap_rss_bytes() -> Option<usize> {
    let txt = std::fs::read_to_string("/proc/self/smaps").ok()?;
    parse_proc_smaps_heap_rss_bytes(&txt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_trim_threshold_and_smaps_parser_830() {
        assert!(!should_trim_heap(0));
        assert!(!should_trim_heap(HEAP_TRIM_MIN_DESTROYED_BYTES - 1));
        assert!(should_trim_heap(HEAP_TRIM_MIN_DESTROYED_BYTES));
        assert!(should_trim_heap(32 * 1024 * 1024));

        let mock_smaps = "\
555555600000-555555700000 rw-p 00000000 00:00 0                          [heap]
Size:               1024 kB
Rss:                 512 kB
Pss:                 512 kB
7f0000000000-7f0000100000 rw-p 00000000 00:00 0
Size:               1024 kB
Rss:                1024 kB
";
        assert_eq!(
            parse_proc_smaps_heap_rss_bytes(mock_smaps),
            Some(512 * 1024)
        );
        assert_eq!(parse_proc_smaps_heap_rss_bytes(""), None);
    }

    /// Issue `#1081` Red→Green boundary test for `host_ram.rs` Lean SSOT (`1 EiB ± 1`, cgroup min, heap trim).
    #[test]
    fn red_green_1081_host_ram_lean_ssot_boundaries() {
        assert_eq!(CGROUP_V1_UNLIMITED_THRESHOLD, 1u64 << 60);
        assert_eq!(HEAP_TRIM_MIN_DESTROYED_BYTES, 8 * 1024 * 1024);

        let below = (CGROUP_V1_UNLIMITED_THRESHOLD - 1).to_string();
        let exact = CGROUP_V1_UNLIMITED_THRESHOLD.to_string();
        let above = (CGROUP_V1_UNLIMITED_THRESHOLD + 1).to_string();
        assert_eq!(
            parse_cgroup_v1_available(&below, "0"),
            Some((CGROUP_V1_UNLIMITED_THRESHOLD - 1) as usize)
        );
        assert_eq!(parse_cgroup_v1_available(&exact, "0"), None);
        assert_eq!(parse_cgroup_v1_available(&above, "0"), None);
        assert_eq!(parse_cgroup_v2_available("1000", "1500"), Some(0));
        assert_eq!(parse_cgroup_v2_available("max", "0"), None);

        assert_eq!(effective_host_ram_bytes(1000, Some(600)), 600);
        assert_eq!(effective_host_ram_bytes(400, Some(600)), 400);
        assert_eq!(effective_host_ram_bytes(0, Some(600)), 600);
        assert_eq!(effective_host_ram_bytes(1000, None), 1000);
        assert_eq!(
            effective_host_ram_bytes(usize::MAX, Some(usize::MAX)),
            usize::MAX
        );
    }
}
