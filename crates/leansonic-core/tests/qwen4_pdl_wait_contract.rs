//! Static transitive contract: every Qwen4 kernel passed to `launch_pdl*` calls `q4_pdl_wait()`.

#[test]
fn all_qwen4_pdl_launched_kernels_call_pdl_wait() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::Path;

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mod_rs =
        fs::read_to_string(root.join("crates/leansonic-core/src/blocks/gdn_qsa_moe/mod.rs"))
            .expect("read blocks/gdn_qsa_moe/mod.rs");

    // Map Q4Kernels struct field name -> CUDA kernel symbol name from `load("...")`.
    let mut field_to_sym: BTreeMap<String, String> = BTreeMap::new();
    let lines: Vec<&str> = mod_rs.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        if let Some(pos) = line.find("load(\"") {
            let rest = &line[pos + 6..];
            if let Some(end) = rest.find('"') {
                let sym = rest[..end].to_string();
                let before = line[..pos].trim();
                let field = if let Some(c) = before.strip_suffix(':') {
                    c.trim().to_string()
                } else if before.starts_with("let ") && i > 0 {
                    // Handle block initializer: `field: { \n let f = load("sym")?; ... }`
                    let prev = lines[i - 1].trim();
                    prev.strip_suffix(": {")
                        .or_else(|| prev.strip_suffix(":{"))
                        .unwrap_or("")
                        .trim()
                        .to_string()
                } else {
                    String::new()
                };
                if !field.is_empty() && field.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                {
                    field_to_sym.insert(field, sym);
                }
            }
        }
    }

    // Parse all `q4_*` `__global__` and `__device__` function bodies in `kernels/include/qwen4/*.cuh`
    // and `kernels/blocks/{mixer,ffn}/*.cuh`.
    let mut funcs: BTreeMap<String, String> = BTreeMap::new();
    for cuh_dir in [
        root.join("kernels/include/qwen4"),
        root.join("kernels/blocks/mixer"),
        root.join("kernels/blocks/ffn"),
    ] {
        for entry in fs::read_dir(&cuh_dir).expect("read cuh dir") {
            let p = entry.expect("dir entry").path();
            if p.extension().and_then(|s| s.to_str()) != Some("cuh") {
                continue;
            }
            let txt = fs::read_to_string(&p).expect("read cuh");
            let bytes = txt.as_bytes();
            let mut idx = 0usize;
            while let Some(rel) = txt[idx..].find("q4_") {
                let start = idx + rel;
                idx = start + 3;
                let mut end = start + 3;
                while end < bytes.len()
                    && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_')
                {
                    end += 1;
                }
                let name = &txt[start..end];
                let mut cur = end;
                while cur < bytes.len() && bytes[cur].is_ascii_whitespace() {
                    cur += 1;
                }
                if cur >= bytes.len() || bytes[cur] != b'(' {
                    continue;
                }
                let line_start = txt[..start].rfind('\n').map_or(0, |n| n + 1);
                let prefix_start = line_start.saturating_sub(120);
                let prefix = &txt[prefix_start..start];
                if !prefix.contains("__global__") && !prefix.contains("__device__") {
                    continue;
                }
                // Match parameter list parens.
                let mut pdepth = 0usize;
                while cur < bytes.len() {
                    if bytes[cur] == b'(' {
                        pdepth += 1;
                    } else if bytes[cur] == b')' {
                        pdepth -= 1;
                        if pdepth == 0 {
                            cur += 1;
                            break;
                        }
                    }
                    cur += 1;
                }
                let Some(b_rel) = txt[cur..].find('{') else {
                    continue;
                };
                let b_start = cur + b_rel;
                if b_start - cur > 600 || txt[cur..b_start].contains(';') {
                    continue;
                }
                let mut bdepth = 0usize;
                let mut b_end = b_start;
                while b_end < bytes.len() {
                    if bytes[b_end] == b'{' {
                        bdepth += 1;
                    } else if bytes[b_end] == b'}' {
                        bdepth -= 1;
                        if bdepth == 0 {
                            b_end += 1;
                            break;
                        }
                    }
                    b_end += 1;
                }
                funcs.insert(name.to_string(), txt[b_start..b_end].to_string());
            }
        }
    }

    fn calls_pdl_wait(
        name: &str,
        funcs: &BTreeMap<String, String>,
        seen: &mut BTreeSet<String>,
    ) -> bool {
        if !seen.insert(name.to_string()) {
            return false;
        }
        let Some(body) = funcs.get(name) else {
            return false;
        };
        if body.contains("pdl_wait") || body.contains("griddepcontrol.wait") {
            return true;
        }
        let bytes = body.as_bytes();
        let mut idx = 0usize;
        while let Some(rel) = body[idx..].find("q4_") {
            let start = idx + rel;
            idx = start + 3;
            let mut end = start + 3;
            while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                end += 1;
            }
            let callee = &body[start..end];
            if callee != name && calls_pdl_wait(callee, funcs, seen) {
                return true;
            }
        }
        false
    }

    // Collect every kernel symbol passed to `launch_pdl*` in Qwen4 Rust sources.
    let mut pdl_syms: BTreeMap<String, String> = BTreeMap::new();
    let mut stack = vec![root.join("crates/leansonic-core/src")];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("read src dir") {
            let p = entry.expect("entry").path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if p.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            let s = p.to_string_lossy();
            if !s.contains("qwen4") && !s.contains("gdn_qsa_moe") {
                continue;
            }
            let txt = fs::read_to_string(&p).expect("read rs");
            let mut idx = 0usize;
            while let Some(rel) = txt[idx..].find("launch_pdl") {
                let start = idx + rel;
                idx = start + 10;
                // Skip function definitions (`fn launch_pdl`).
                if txt[start.saturating_sub(4)..start].contains("fn ") {
                    continue;
                }
                let call_end = txt[start..].find(';').map_or(txt.len(), |off| start + off);
                let call_slice = &txt[start..call_end.min(start + 350)];
                let mut fidx = 0usize;
                while let Some(frel) = call_slice[fidx..].find("self.fns.") {
                    let fstart = fidx + frel + 9;
                    let mut fend = fstart;
                    let fb = call_slice.as_bytes();
                    while fend < fb.len() && (fb[fend].is_ascii_alphanumeric() || fb[fend] == b'_')
                    {
                        fend += 1;
                    }
                    let fld = &call_slice[fstart..fend];
                    fidx = fend;
                    if let Some(sym) = field_to_sym.get(fld) {
                        let line = txt[..start].bytes().filter(|&b| b == b'\n').count() + 1;
                        pdl_syms
                            .entry(sym.clone())
                            .or_insert_with(|| format!("{}:{line}", p.display()));
                    }
                }
            }
        }
    }

    assert!(
        pdl_syms.len() >= 100,
        "expected >= 100 PDL-launched Qwen4 kernels, parsed only {}",
        pdl_syms.len()
    );
    let mut missing = Vec::new();
    for (sym, loc) in &pdl_syms {
        if !funcs.contains_key(sym) {
            missing.push(format!("{sym} (unparsed definition, launched at {loc})"));
        } else if !calls_pdl_wait(sym, &funcs, &mut BTreeSet::new()) {
            missing.push(format!("{sym} (missing q4_pdl_wait(), launched at {loc})"));
        }
    }
    assert!(
        missing.is_empty(),
        "Qwen4 kernels launched via launch_pdl* MUST call q4_pdl_wait() before global accesses:\n{}",
        missing.join("\n")
    );
}
