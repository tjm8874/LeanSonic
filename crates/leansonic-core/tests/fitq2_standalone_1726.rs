//! Gate 5 Standalone Extraction, Zero-Dependency Isolation, Formal Proof, and Planted-Fault
//! Container v2 Verification for `crates/leansonic-fitq2` (`Issue #1726`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use leansonic_core::generated_low_ir::{
    fitq2_imma_tile_m_1726_ir, fitq2_inline_rot_out_1726_ir, fitq2_needs_xor80_1726_ir,
    mg_fitq2_host_mapped_embed_1726_ir,
};
use leansonic_fitq2::{
    fitq2_code_by_name,
    format::{
        check_ring_pad_bits, decode_ring_q, decode_tile_q, FITQ2_ALIGN_BYTES,
        FITQ2_SHARD_ALIGN_BYTES,
    },
    Fitq2Checkpoint,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("mkdir");
    for entry in fs::read_dir(src).expect("readdir") {
        let entry = entry.expect("entry");
        let name = entry.file_name();
        let name_s = name.to_string_lossy();
        if matches!(name_s.as_ref(), "target" | ".git" | ".DS_Store") {
            continue;
        }
        let sp = entry.path();
        let dp = dst.join(&name);
        if sp.is_dir() {
            copy_dir_recursive(&sp, &dp);
        } else {
            fs::copy(&sp, &dp).expect("copy file");
        }
    }
}

/// Builds a normative 16 KiB-aligned `safetensors` shard whose `8 + header_len` equals `data_offset`
/// (`256 B` aligned by default, or mutated for negative-control alignment tests).
fn write_synthetic_fitq2_shard(
    path: &Path,
    target_data_offset: usize,
    target_total_bytes: usize,
    tensors: &[(&str, &str, &[usize], &[u8])],
) {
    let mut cur = 0usize;
    let mut entries = Vec::new();
    let mut payload = Vec::new();
    for &(name, dtype, shape, data) in tensors {
        let start = cur;
        let end = start + data.len();
        payload.extend_from_slice(data);
        cur = end;
        let shape_s = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    let base_hdr = format!("{{{}}}", entries.join(","));
    assert!(
        8 + base_hdr.len() <= target_data_offset,
        "header {} + 8 > target_data_offset {target_data_offset}",
        base_hdr.len()
    );
    let pad_spaces = target_data_offset - 8 - base_hdr.len();
    let mut hdr_bytes = base_hdr.into_bytes();
    hdr_bytes.resize(hdr_bytes.len() + pad_spaces, b' ');

    let mut file_bytes = Vec::with_capacity(target_total_bytes);
    file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_bytes);
    assert_eq!(file_bytes.len(), target_data_offset);
    file_bytes.extend_from_slice(&payload);
    assert!(file_bytes.len() <= target_total_bytes);
    file_bytes.resize(target_total_bytes, 0u8);
    fs::write(path, &file_bytes).expect("write shard");
}

#[test]
fn fitq2_1726_low_ir_ssot_contracts_and_planted_container_faults_fail_closed() {
    // 1. Verify LowRustIR SSOT helpers emitted from Fitq2Resident1726.lean
    assert_eq!(fitq2_imma_tile_m_1726_ir(2), 16);
    assert_eq!(fitq2_imma_tile_m_1726_ir(16), 16);
    assert_eq!(fitq2_imma_tile_m_1726_ir(17), 64);
    assert_eq!(fitq2_imma_tile_m_1726_ir(512), 64);
    for cid in 0..=11 {
        assert!(!fitq2_needs_xor80_1726_ir(cid));
    }
    for cid in 12..=14 {
        assert!(fitq2_needs_xor80_1726_ir(cid));
    }
    assert_eq!(fitq2_inline_rot_out_1726_ir(64), 64);
    assert_eq!(fitq2_inline_rot_out_1726_ir(128), 128);
    assert_eq!(fitq2_inline_rot_out_1726_ir(256), 1);
    assert!(mg_fitq2_host_mapped_embed_1726_ir(16 * 1024 * 1024 * 1024));
    assert!(!mg_fitq2_host_mapped_embed_1726_ir(32 * 1024 * 1024 * 1024));

    // 2. Build a valid synthetic FITQ 2.0 Container v2 checkpoint & verify round-trip open
    let tmp = std::env::temp_dir().join(format!("ls_fitq2_ckpt_gate5_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir tmp");

    let fq3 = fitq2_code_by_name("fq3").unwrap();
    let streams = vec![0u8; 8 * 16 * fq3.w_words * 4]; // [K/16=8, N/16=16, W=24] -> N=256, K=128
    let s_row = vec![0u8; 256 * 4];
    let sign_bits = vec![0xA5u8; 16]; // 128 bits = 4 u32
    let shard_path = tmp.join("shard_000.safetensors");
    write_synthetic_fitq2_shard(
        &shard_path,
        512,
        FITQ2_SHARD_ALIGN_BYTES,
        &[
            ("w.streams", "U8", &[8, 16, 24 * 4], &streams),
            ("w.s_row", "F32", &[256], &s_row),
            ("s0.bits", "U32", &[4], &sign_bits),
        ],
    );
    let manifest_ok = format!(
        r#"{{
  "format": "FITQ",
  "version": 2,
  "tile_order": "input_major",
  "meta": {{
    "a8_block_size": 128,
    "shards": [
      {{"file": "shard_000.safetensors", "bytes": {}, "data_offset": 512}}
    ]
  }},
  "tensors": {{
    "s0": {{
      "kind": "signs",
      "n": 128,
      "block": 128,
      "shard": 0,
      "shape": [4],
      "parts": {{"bits": "s0.bits"}}
    }},
    "blk.weight": {{
      "kind": "packed",
      "code": "fq3",
      "unit": 0.13,
      "rot_in": 128,
      "rot_out": 64,
      "sign_in": "s0",
      "shard": 0,
      "shape": [256, 128],
      "parts": {{"streams": "w.streams", "s_row": "w.s_row"}}
    }}
  }}
}}"#,
        FITQ2_SHARD_ALIGN_BYTES
    );
    fs::write(tmp.join("fitq_manifest.json"), &manifest_ok).unwrap();
    let ckpt = Fitq2Checkpoint::open(&tmp).expect("valid Container v2 must open");
    let (_, _, st_read) = ckpt.read_part_bytes("blk.weight", "streams").unwrap();
    assert_eq!(st_read.len(), streams.len());
    let mut q256 = [0u8; 256];
    decode_tile_q(&vec![0u32; fq3.w_words], fq3, &mut q256).expect("valid zero tile");

    // 3. Planted Fault A: `data_offset` not 256B-aligned (`520 % 256 != 0`) -> MUST FAIL CLOSED!
    assert_ne!(520 % FITQ2_ALIGN_BYTES, 0);
    write_synthetic_fitq2_shard(
        &shard_path,
        520,
        FITQ2_SHARD_ALIGN_BYTES,
        &[
            ("w.streams", "U8", &[8, 16, 24 * 4], &streams),
            ("w.s_row", "F32", &[256], &s_row),
            ("s0.bits", "U32", &[4], &sign_bits),
        ],
    );
    let bad_off = manifest_ok.replace("\"data_offset\": 512", "\"data_offset\": 520");
    fs::write(tmp.join("fitq_manifest.json"), &bad_off).unwrap();
    assert!(
        Fitq2Checkpoint::open(&tmp).is_err(),
        "must reject non-256B-aligned data_offset"
    );

    // 4. Planted Fault B: `bytes` not 16KiB-aligned (`16640 % 16384 != 0`) -> MUST FAIL CLOSED!
    write_synthetic_fitq2_shard(
        &shard_path,
        512,
        FITQ2_SHARD_ALIGN_BYTES + 256,
        &[
            ("w.streams", "U8", &[8, 16, 24 * 4], &streams),
            ("w.s_row", "F32", &[256], &s_row),
            ("s0.bits", "U32", &[4], &sign_bits),
        ],
    );
    let bad_sz = manifest_ok.replace(
        &format!("\"bytes\": {FITQ2_SHARD_ALIGN_BYTES}"),
        &format!("\"bytes\": {}", FITQ2_SHARD_ALIGN_BYTES + 256),
    );
    fs::write(tmp.join("fitq_manifest.json"), &bad_sz).unwrap();
    assert!(
        Fitq2Checkpoint::open(&tmp).is_err(),
        "must reject non-16KiB-aligned shard bytes"
    );

    // 5. Planted Fault C: Truncated shard file (`actual_len != declared_bytes`) -> MUST FAIL CLOSED!
    fs::write(&shard_path, vec![0u8; 1024]).unwrap();
    fs::write(tmp.join("fitq_manifest.json"), &manifest_ok).unwrap();
    assert!(
        Fitq2Checkpoint::open(&tmp).is_err(),
        "must reject truncated shard file"
    );

    // 6. Planted Fault D: Non-zero coarse/fine short-ring padding bits -> MUST FAIL CLOSED!
    let fq1p25 = fitq2_code_by_name("fq1p25").unwrap();
    let (wc, wf) = fq1p25.ring_word_counts(160 / fq1p25.v); // ns=20, ks_c=10 -> 200 bits -> wc=7 (24 pad bits!)
    let mut bad_words = vec![0u32; wc + wf];
    bad_words[wc - 1] = 1u32; // corrupt LSB pad bit!
    assert!(!check_ring_pad_bits(&bad_words, 160, fq1p25));
    let mut q_short = vec![0u8; 160];
    assert!(decode_ring_q(&bad_words, 160, fq1p25, &mut q_short).is_err());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn fitq2_crate_compiles_and_verifies_standalone_outside_workspace() {
    let root = workspace_root();
    let src_crate = root.join("crates").join("leansonic-fitq2");
    assert!(src_crate.join("Cargo.toml").is_file());
    assert!(src_crate
        .join("formal")
        .join("Fitq2Invariants.lean")
        .is_file());
    assert!(src_crate.join("kernels").join("fitq2_sm120.cu").is_file());

    // 1. Static zero-dependency & zero-reverse-coupling audit
    let cargo_toml = fs::read_to_string(src_crate.join("Cargo.toml")).unwrap();
    assert!(
        !cargo_toml.contains("leansonic-core") && !cargo_toml.contains("leansonic-tuner"),
        "standalone leansonic-fitq2 must have zero dependency on leansonic-core/tuner"
    );
    let after_deps = cargo_toml
        .split("[dependencies]")
        .nth(1)
        .expect("[dependencies] section")
        .split('[')
        .next()
        .unwrap_or("")
        .trim();
    assert!(
        after_deps
            .lines()
            .all(|l| l.trim().is_empty() || l.trim().starts_with('#')),
        "[dependencies] in leansonic-fitq2/Cargo.toml must be strictly empty, got: {after_deps}"
    );

    // 2. Copy `crates/leansonic-fitq2` to an isolated external temp directory & run `cargo test`
    let ext_dir =
        std::env::temp_dir().join(format!("ls_fitq2_isolated_ext_{}", std::process::id()));
    let _ = fs::remove_dir_all(&ext_dir);
    copy_dir_recursive(&src_crate, &ext_dir);

    let out = Command::new("cargo")
        .arg("test")
        .arg("--manifest-path")
        .arg(ext_dir.join("Cargo.toml"))
        .env("CARGO_TARGET_DIR", ext_dir.join("target"))
        .output()
        .expect("run standalone cargo test");
    assert!(
        out.status.success(),
        "standalone `cargo test` outside workspace failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // 3. When `lean` is installed on PATH, verify standalone `lean formal/Fitq2Invariants.lean`
    if let Ok(lean_ver) = Command::new("lean").arg("--version").output() {
        if lean_ver.status.success() {
            let lean_out = Command::new("lean")
                .arg(ext_dir.join("formal").join("Fitq2Invariants.lean"))
                .current_dir(&ext_dir)
                .output()
                .expect("run standalone lean");
            assert!(
                lean_out.status.success(),
                "standalone `lean formal/Fitq2Invariants.lean` failed:\nstdout={}\nstderr={}",
                String::from_utf8_lossy(&lean_out.stdout),
                String::from_utf8_lossy(&lean_out.stderr)
            );
        }
    }

    let _ = fs::remove_dir_all(&ext_dir);
}

#[test]
fn fitq2_1748_group_sign_mismatch_rejected_and_same_content_alias_accepted() {
    use leansonic_core::generated_low_ir::{fitq2_group_compat_1748_ir, fitq2_imma_tile_m_1741_ir};
    use leansonic_fitq2::device_abi::{
        Fitq2CudaBackend, Fitq2DeviceBuffer, Fitq2DevicePtr, Fitq2Stream,
    };
    use leansonic_fitq2::format::{quantize_a8_block128_ties_even, rotate_input_f32};
    use leansonic_fitq2::runtime::{fitq2_group_compat_1748, fitq2_imma_tile_m_1741};
    use leansonic_fitq2::Fitq2GpuGroup;

    // 0. Exhaustive 3-way Lean LowRustIR == standalone crate differential parity (`#1748`, `#1741`)
    for k0 in [128u64, 256] {
        for k1 in [128u64, 256] {
            for r0 in [1u64, 64, 128] {
                for r1 in [1u64, 64, 128] {
                    for sm in [false, true] {
                        assert_eq!(
                            fitq2_group_compat_1748(k0, r0, k1, r1, sm),
                            fitq2_group_compat_1748_ir(k0, r0, k1, r1, sm),
                            "standalone vs Lean LowRustIR drift at ({k0},{r0},{k1},{r1},{sm})"
                        );
                    }
                }
            }
        }
    }
    for m in 0u64..=80 {
        assert_eq!(fitq2_imma_tile_m_1741(m), fitq2_imma_tile_m_1741_ir(m));
    }

    struct MemBuf {
        ptr: Fitq2DevicePtr,
        bytes: Vec<u8>,
    }
    impl Fitq2DeviceBuffer for MemBuf {
        fn device_ptr(&self) -> Fitq2DevicePtr {
            self.ptr
        }
        fn byte_len(&self) -> usize {
            self.bytes.len()
        }
    }
    struct MemBackend(std::cell::Cell<u64>);
    impl Fitq2CudaBackend for MemBackend {
        type Buffer = MemBuf;
        fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buffer, String> {
            let p = self.0.get();
            self.0.set(p + 4096);
            Ok(MemBuf {
                ptr: p,
                bytes: bytes.to_vec(),
            })
        }
        fn alloc_zeroed(&self, n_bytes: usize) -> Result<Self::Buffer, String> {
            self.upload_bytes(&vec![0u8; n_bytes])
        }
        fn download_bytes(&self, _src: Fitq2DevicePtr, _dst: &mut [u8]) -> Result<(), String> {
            Ok(())
        }
        fn launch_fitq2_kernel(
            &self,
            _stream: Fitq2Stream,
            _kernel_name: &str,
            _grid: (u32, u32, u32),
            _block: (u32, u32, u32),
            _shared_mem_bytes: u32,
            _params: &mut [*mut core::ffi::c_void],
        ) -> Result<(), String> {
            Ok(())
        }
    }

    // 1. Direct SSOT LowRustIR predicate checks (`fitq2_group_compat_1748_ir`)
    assert!(fitq2_group_compat_1748_ir(128, 128, 128, 128, true));
    assert!(!fitq2_group_compat_1748_ir(128, 128, 128, 128, false));
    assert!(fitq2_group_compat_1748_ir(128, 1, 128, 1, false));
    assert!(!fitq2_group_compat_1748_ir(128, 128, 256, 128, true));
    assert!(!fitq2_group_compat_1748_ir(128, 128, 128, 64, true));

    // 2. Build synthetic 128x128 fq3 checkpoint with `s_zero`, `s_zero_alias`, and `s_bit0_flip`
    let tmp = std::env::temp_dir().join(format!("ls_fitq2_1748_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir tmp");

    let fq3 = fitq2_code_by_name("fq3").unwrap();
    let streams = vec![0u8; 8 * 8 * fq3.w_words * 4]; // [K/16=8, N/16=8, W=24] -> 128x128
    let s_row = vec![0u8; 128 * 4];
    let sign_zero = vec![0u8; 16]; // 128 bits all 0
    let mut sign_flip = vec![0u8; 16];
    sign_flip[0] = 0x01; // flip bit 0 -> negates input coordinate 0

    let shard = tmp.join("shard_000.safetensors");
    write_synthetic_fitq2_shard(
        &shard,
        1024,
        65_536,
        &[
            ("m0.streams", "U8", &[8, 8, fq3.w_words * 4], &streams),
            ("m0.s_row", "F32", &[128], &s_row),
            ("m1.streams", "U8", &[8, 8, fq3.w_words * 4], &streams),
            ("m1.s_row", "F32", &[128], &s_row),
            ("m2.streams", "U8", &[8, 8, fq3.w_words * 4], &streams),
            ("m2.s_row", "F32", &[128], &s_row),
            ("s_zero.bits", "U32", &[4], &sign_zero),
            ("s_zero_alias.bits", "U32", &[4], &sign_zero),
            ("s_flip.bits", "U32", &[4], &sign_flip),
        ],
    );
    let manifest = r#"{
  "format": "FITQ",
  "version": 2,
  "tile_order": "input_major",
  "meta": {
    "a8_block_size": 128,
    "shards": [
      {"file": "shard_000.safetensors", "bytes": 65536, "data_offset": 1024}
    ]
  },
  "tensors": {
    "m0": {
      "kind": "packed", "code": "fq3", "unit": 0.13, "shape": [128, 128],
      "rot_in": 128, "rot_out": 1, "sign_in": "s_zero", "shard": 0,
      "parts": {"streams": "m0.streams", "s_row": "m0.s_row"}
    },
    "m1": {
      "kind": "packed", "code": "fq3", "unit": 0.13, "shape": [128, 128],
      "rot_in": 128, "rot_out": 1, "sign_in": "s_zero_alias", "shard": 0,
      "parts": {"streams": "m1.streams", "s_row": "m1.s_row"}
    },
    "m2": {
      "kind": "packed", "code": "fq3", "unit": 0.13, "shape": [128, 128],
      "rot_in": 128, "rot_out": 1, "sign_in": "s_flip", "shard": 0,
      "parts": {"streams": "m2.streams", "s_row": "m2.s_row"}
    },
    "s_zero": {
      "kind": "signs", "n": 128, "block": 128, "shard": 0, "shape": [4],
      "parts": {"bits": "s_zero.bits"}
    },
    "s_zero_alias": {
      "kind": "signs", "n": 128, "block": 128, "shard": 0, "shape": [4],
      "parts": {"bits": "s_zero_alias.bits"}
    },
    "s_flip": {
      "kind": "signs", "n": 128, "block": 128, "shard": 0, "shape": [4],
      "parts": {"bits": "s_flip.bits"}
    }
  }
}"#;
    fs::write(tmp.join("fitq_manifest.json"), manifest).expect("write manifest");

    let ckpt = Fitq2Checkpoint::open(&tmp).expect("open 1748 ckpt");
    let backend = MemBackend(std::cell::Cell::new(0x10000));

    // Same content saved under distinct names (`s_zero` vs `s_zero_alias`): MUST succeed!
    let grp_ok = Fitq2GpuGroup::load_from_checkpoint(&backend, &ckpt, &["m0", "m1"])
        .expect("identical sign content under distinct names must group cleanly");
    assert_eq!(grp_ok.matrices.len(), 2);

    // Differing sign bits (`s_zero` vs `s_flip`): MUST be rejected fail-closed in BOTH orders!
    let err_fwd = Fitq2GpuGroup::load_from_checkpoint(&backend, &ckpt, &["m0", "m2"])
        .err()
        .expect("mismatched sign_in (m0, m2) MUST be rejected");
    assert!(
        err_fwd.contains("sign_in_match=false"),
        "unexpected err_fwd: {err_fwd}"
    );
    let err_rev = Fitq2GpuGroup::load_from_checkpoint(&backend, &ckpt, &["m2", "m0"])
        .err()
        .expect("mismatched sign_in (m2, m0) MUST be rejected");
    assert!(
        err_rev.contains("sign_in_match=false"),
        "unexpected err_rev: {err_rev}"
    );

    // 3. Verify separate per-matrix rotation + Block-128 quantization reproduces the exact
    //    `+127` (`+16,256`) vs `-127` (`-16,256`) divergence on x = (1, 0, ..., 0).
    let mut x = vec![0.0f32; 128];
    x[0] = 1.0;
    let s0_u32 = [0u32; 4];
    let s1_u32 = [1u32, 0, 0, 0];
    let r0 = rotate_input_f32(&x, &s0_u32, 128).unwrap();
    let r1 = rotate_input_f32(&x, &s1_u32, 128).unwrap();
    let (mut q0, mut q1) = ([0i8; 128], [0i8; 128]);
    let (mut sc0, mut sc1) = ([0.0f32; 1], [0.0f32; 1]);
    let (mut sm0, mut sm1) = ([0i32; 1], [0i32; 1]);
    quantize_a8_block128_ties_even(&r0, &mut q0, &mut sc0, &mut sm0).unwrap();
    quantize_a8_block128_ties_even(&r1, &mut q1, &mut sc1, &mut sm1).unwrap();
    assert!(q0.iter().all(|&v| v == 127));
    assert!(q1.iter().all(|&v| v == -127));
    assert_eq!(sm0[0], 16_256);
    assert_eq!(sm1[0], -16_256);

    let _ = fs::remove_dir_all(&tmp);
}
