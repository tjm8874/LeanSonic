//! Host & Linux cgroup v2/v1 available RAM probing (#664, #683).
//!
//! Shared across model loading (`qwen38_gpu`) and serving state caches (`PromptParkPool`)
//! so default memory budgets never exceed container cgroup limits or host `MemAvailable`.

use crate::generated_low_ir::{
    cgroup_avail_bytes_ir, cgroup_parent_min_step_1444_ir, cgroup_v1_limit_is_bounded_ir,
    effective_host_ram_bytes_ir, should_trim_heap_ir,
};
use crate::generated_spec::{
    CGROUP_V1_UNLIMITED_THRESHOLD_SSOT, HEAP_TRIM_MIN_DESTROYED_BYTES_SSOT,
};
use std::path::{Path, PathBuf};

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

/// Validate that a relative cgroup path extracted from `/proc/self/cgroup` contains no
/// traversal components (`..`), NUL bytes, or backslashes (`#1444`).
pub fn is_safe_cgroup_rel_path(rel: &str) -> bool {
    if rel.contains('\0') || rel.contains('\\') {
        return false;
    }
    for comp in rel.split('/') {
        if comp == ".." {
            return false;
        }
    }
    true
}

#[inline]
fn fold_cgroup_min(acc: Option<usize>, cur: Option<usize>) -> Option<usize> {
    match (acc, cur) {
        (None, None) => None,
        (Some(a), None) => Some(cgroup_parent_min_step_1444_ir(true, a as u64, false, 0) as usize),
        (None, Some(c)) => Some(cgroup_parent_min_step_1444_ir(false, 0, true, c as u64) as usize),
        (Some(a), Some(c)) => {
            Some(cgroup_parent_min_step_1444_ir(true, a as u64, true, c as u64) as usize)
        }
    }
}

fn read_cgroup_v2_dir_available(dir: &Path) -> Option<usize> {
    let max_txt = std::fs::read_to_string(dir.join("memory.max")).ok()?;
    let cur_txt = std::fs::read_to_string(dir.join("memory.current")).unwrap_or_default();
    parse_cgroup_v2_available(&max_txt, &cur_txt)
}

fn read_cgroup_v1_dir_available(dir: &Path) -> Option<usize> {
    let lim_txt = std::fs::read_to_string(dir.join("memory.limit_in_bytes")).ok()?;
    let use_txt = std::fs::read_to_string(dir.join("memory.usage_in_bytes")).unwrap_or_default();
    parse_cgroup_v1_available(&lim_txt, &use_txt)
}

/// Walk a cgroup v2 directory hierarchy from `root` down through every ancestor of `rel_path`
/// (e.g., `user.slice`, `user-1000.slice`, leaf) and return the tightest available memory limit
/// across the entire ancestor chain (`#1444`, Strata#11375 self-audit).
pub fn read_cgroup_v2_available_hierarchy(root: &Path, rel_path: &str) -> Option<usize> {
    let mut best = read_cgroup_v2_dir_available(root);
    let trimmed = rel_path.trim().trim_start_matches('/');
    if trimmed.is_empty() || !is_safe_cgroup_rel_path(trimmed) {
        return best;
    }
    let mut cur_dir: PathBuf = root.to_path_buf();
    for seg in trimmed.split('/').filter(|s| !s.is_empty() && *s != ".") {
        cur_dir.push(seg);
        best = fold_cgroup_min(best, read_cgroup_v2_dir_available(&cur_dir));
    }
    best
}

/// Walk a cgroup v1 `memory` controller hierarchy from `v1_mem_root` down through every ancestor
/// of `rel_path` and return the tightest available memory limit (`#1444`).
pub fn read_cgroup_v1_available_hierarchy(v1_mem_root: &Path, rel_path: &str) -> Option<usize> {
    let mut best = read_cgroup_v1_dir_available(v1_mem_root);
    let trimmed = rel_path.trim().trim_start_matches('/');
    if trimmed.is_empty() || !is_safe_cgroup_rel_path(trimmed) {
        return best;
    }
    let mut cur_dir: PathBuf = v1_mem_root.to_path_buf();
    for seg in trimmed.split('/').filter(|s| !s.is_empty() && *s != ".") {
        cur_dir.push(seg);
        best = fold_cgroup_min(best, read_cgroup_v1_dir_available(&cur_dir));
    }
    best
}

/// Parse `/proc/self/cgroup` content and walk both cgroup v2 (`0::<rel>`) and cgroup v1
/// (`<id>:...memory...:<rel>`) ancestor hierarchies under `root`, returning the minimum
/// available memory across all bounded ancestors (`#1444`).
pub fn read_cgroup_available_from_proc_text(root: &Path, proc_cgroup_txt: &str) -> Option<usize> {
    let mut best = read_cgroup_available_bytes_from_root(root);
    let v1_mem_root = root.join("memory");
    for line in proc_cgroup_txt.lines() {
        let mut parts = line.splitn(3, ':');
        let Some(_hier_id) = parts.next() else {
            continue;
        };
        let Some(controllers) = parts.next() else {
            continue;
        };
        let Some(rel) = parts.next() else {
            continue;
        };
        if controllers.is_empty() {
            // cgroup v2 unified hierarchy (`0::<rel_path>`)
            best = fold_cgroup_min(best, read_cgroup_v2_available_hierarchy(root, rel));
        } else if controllers.split(',').any(|c| c.trim() == "memory") {
            // cgroup v1 memory controller (`<id>:memory:<rel_path>`)
            best = fold_cgroup_min(best, read_cgroup_v1_available_hierarchy(&v1_mem_root, rel));
        }
    }
    best
}

fn read_linux_cgroup_available_bytes() -> Option<usize> {
    let root = Path::new("/sys/fs/cgroup");
    if let Ok(cg_txt) = std::fs::read_to_string("/proc/self/cgroup") {
        read_cgroup_available_from_proc_text(root, &cg_txt)
    } else {
        read_cgroup_available_bytes_from_root(root)
    }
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

    /// Gate 5 Real Red->Green (Issue #1444 / Strata#11375 self-audit):
    /// Walks cgroup v2 and v1 parent slices (`user.slice`, `user-1000.slice`) instead of
    /// stopping at root or inspecting only the leaf directory, and rejects `..` traversal.
    #[test]
    fn red_green_1444_cgroup_v2_v1_parent_hierarchy_recursive_min() {
        let base = std::env::temp_dir().join(format!(
            "leansonic_cgroup_1444_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&base);

        // 1. systemd cgroup v2: root=max, user.slice=16 GiB (used 2 GiB -> 14 GiB),
        //    user-1000.slice=8 GiB (used 1 GiB -> 7 GiB), leaf=max -> MUST return 7 GiB!
        let leaf_v2 = base.join("user.slice/user-1000.slice/session-42.scope");
        std::fs::create_dir_all(&leaf_v2).unwrap();
        std::fs::write(base.join("memory.max"), "max\n").unwrap();
        std::fs::write(
            base.join("user.slice/memory.max"),
            format!("{}\n", 16usize << 30),
        )
        .unwrap();
        std::fs::write(
            base.join("user.slice/memory.current"),
            format!("{}\n", 2usize << 30),
        )
        .unwrap();
        std::fs::write(
            base.join("user.slice/user-1000.slice/memory.max"),
            format!("{}\n", 8usize << 30),
        )
        .unwrap();
        std::fs::write(
            base.join("user.slice/user-1000.slice/memory.current"),
            format!("{}\n", 1usize << 30),
        )
        .unwrap();
        std::fs::write(leaf_v2.join("memory.max"), "max\n").unwrap();

        let proc_v2 = "0::/user.slice/user-1000.slice/session-42.scope\n";
        assert_eq!(
            read_cgroup_available_from_proc_text(&base, proc_v2),
            Some(7usize << 30)
        );

        // 2. Tighter leaf (3 GiB max, 1 GiB current -> 2 GiB) wins over parent 7 GiB
        std::fs::write(leaf_v2.join("memory.max"), format!("{}\n", 3usize << 30)).unwrap();
        std::fs::write(
            leaf_v2.join("memory.current"),
            format!("{}\n", 1usize << 30),
        )
        .unwrap();
        assert_eq!(
            read_cgroup_available_from_proc_text(&base, proc_v2),
            Some(2usize << 30)
        );

        // 3. Over-limit ancestor saturates to 0 bytes (never underflows)
        std::fs::write(
            base.join("user.slice/user-1000.slice/memory.current"),
            format!("{}\n", 9usize << 30),
        )
        .unwrap();
        assert_eq!(
            read_cgroup_available_from_proc_text(&base, proc_v2),
            Some(0)
        );

        // 4. cgroup v1 parent hierarchy (`4:memory:/kubepods/pod123/ctr456`)
        let v1_root = base.join("v1test");
        let v1_leaf = v1_root.join("memory/kubepods/pod123/ctr456");
        std::fs::create_dir_all(&v1_leaf).unwrap();
        std::fs::write(
            v1_root.join("memory/memory.limit_in_bytes"),
            format!("{}\n", CGROUP_V1_UNLIMITED_THRESHOLD + 4096),
        )
        .unwrap();
        std::fs::write(
            v1_root.join("memory/kubepods/memory.limit_in_bytes"),
            format!("{}\n", 12usize << 30),
        )
        .unwrap();
        std::fs::write(
            v1_root.join("memory/kubepods/memory.usage_in_bytes"),
            format!("{}\n", 4usize << 30),
        )
        .unwrap();
        std::fs::write(
            v1_leaf.join("memory.limit_in_bytes"),
            format!("{}\n", CGROUP_V1_UNLIMITED_THRESHOLD),
        )
        .unwrap();
        let proc_v1 = "4:cpu,memory:/kubepods/pod123/ctr456\n";
        assert_eq!(
            read_cgroup_available_from_proc_text(&v1_root, proc_v1),
            Some(8usize << 30)
        );

        // 5. Path traversal (`..`, `\`, NUL) rejected fail-closed
        assert!(!is_safe_cgroup_rel_path("../etc/passwd"));
        assert!(!is_safe_cgroup_rel_path("user.slice/../../root"));
        assert!(!is_safe_cgroup_rel_path("user.slice\\bad"));
        assert!(!is_safe_cgroup_rel_path("user.slice\0bad"));
        assert!(is_safe_cgroup_rel_path("user.slice/user-1000.slice"));
        assert_eq!(
            read_cgroup_v2_available_hierarchy(&v1_root, "../../outside"),
            None
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
