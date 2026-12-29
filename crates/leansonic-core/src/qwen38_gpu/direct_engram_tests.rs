use super::*;
use std::io::{Seek, SeekFrom, Write};

#[test]
fn mapped_raw_and_dictionary_parameters_use_the_same_row_api() {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("leansonic-engram-{}-{stamp}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let rows = Q38_PLE_SHARD_ROWS as usize;
    let bytes = rows * 10;
    // A constant dictionary has no index bits. Encode the represented length in its header.
    let mut frame = crate::qwen38_pack::encode(&0x8081u16.to_le_bytes()).unwrap();
    frame[8..16].copy_from_slice(&((rows * 5) as u64).to_le_bytes());
    let n = frame.len();
    let end = bytes + n;
    let header = format!(
        r#"{{"raw":{{"dtype":"BF16","shape":[{rows},5],"data_offsets":[0,{bytes}]}},"encoded.q38dict1":{{"dtype":"U8","shape":[{n}],"data_offsets":[{bytes},{end}]}}}}"#
    );
    let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    f.seek(SeekFrom::Current(bytes as i64 - 10)).unwrap();
    for word in [1, 2, 3, 4, 5u16] {
        f.write_all(&word.to_le_bytes()).unwrap();
    }
    f.write_all(&frame).unwrap();
    drop(f);
    let st = ShardedSafeTensors::open_dir(&dir).unwrap();
    let raw = PleParameter::open(&st, "raw", false).unwrap();
    let packed = PleParameter::open(&st, "encoded", false).unwrap();
    assert_eq!(raw.row(&st, rows - 1).unwrap(), [1, 2, 3, 4, 5]);
    assert_eq!(packed.row(&st, rows - 1).unwrap(), [0x8081; 5]);
    assert!(raw.row(&st, rows).is_err());
    assert!(packed.row(&st, rows).is_err());
    assert!(PleParameter::open(&st, "missing", false).is_err());
    drop(st);
    std::fs::remove_dir_all(&dir).unwrap();
}

fn build_q38tile4_blob(rows: usize, sc_dict: &[u16], bi_dict: &[u16], seed: u64) -> Vec<u8> {
    assert!(rows > 0 && rows.is_multiple_of(4));
    let mut out = Vec::from(*b"Q38TILE4");
    out.extend_from_slice(&(rows as u32).to_le_bytes());
    out.extend_from_slice(&(sc_dict.len() as u16).to_le_bytes());
    out.extend_from_slice(&(bi_dict.len() as u16).to_le_bytes());
    for &w in sc_dict {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &w in bi_dict {
        out.extend_from_slice(&w.to_le_bytes());
    }
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next_u32 = || -> u32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as u32
    };
    for _tile in 0..(rows / 4) {
        for _ in 0..320 {
            out.push((next_u32() & 0xff) as u8);
        }
        let pack_codes = |codes: &[usize; 20]| -> [u8; 25] {
            let mut plane = [0u8; 25];
            for (i, &c) in codes.iter().enumerate() {
                let bit = i * 10;
                let off = bit / 8;
                let sh = bit % 8;
                let cur = u32::from_le_bytes([
                    plane[off],
                    plane[off + 1],
                    *plane.get(off + 2).unwrap_or(&0),
                    0,
                ]) | (((c as u32) & 0x3ff) << sh);
                let bytes = cur.to_le_bytes();
                plane[off] = bytes[0];
                plane[off + 1] = bytes[1];
                if off + 2 < 25 {
                    plane[off + 2] = bytes[2];
                }
            }
            plane
        };
        let sc_codes: [usize; 20] = std::array::from_fn(|_| (next_u32() as usize) % sc_dict.len());
        let bi_codes: [usize; 20] = std::array::from_fn(|_| (next_u32() as usize) % bi_dict.len());
        out.extend_from_slice(&pack_codes(&sc_codes));
        out.extend_from_slice(&pack_codes(&bi_codes));
    }
    out
}

#[cfg(unix)]
fn run_engram_gpu_0ulp_and_exact_size(fault: bool) -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "leansonic-engram-gpu-{}-{stamp}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).map_err(|e| e.to_string())?;

    let rows = 8usize; // 2 tiles -> covers both even and odd 370B tile alignments
    let n_shards = 16usize;
    // Include normal, negative, zero, and subnormal BF16 words to verify non-FTZ `fma.rn.f32`!
    let odd_sc_dict = [0x3c00u16, 0xbc00, 0x0001]; // 3 entries -> scale_end % 4 != 0
    let even_sc_dict = [0x3f80u16, 0xbf80, 0x007f, 0x8001]; // 4 entries -> bias_end % 4 == 0
    let bi_dict = [0x0000u16, 0x3800, 0xb800, 0x0002, 0x8002];

    let mut raw_blobs: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    for s in 0..n_shards {
        match s % 4 {
            0 | 1 => {
                let sc = if s % 2 == 0 {
                    &odd_sc_dict[..]
                } else {
                    &even_sc_dict[..]
                };
                let blob = build_q38tile4_blob(rows, sc, &bi_dict, (s as u64) + 1);
                let len = blob.len();
                raw_blobs.push((format!("s{s}.q38tile4"), "U8".into(), vec![len], blob));
            }
            2 => {
                // Raw BF16 `Planes`
                let w: Vec<u8> = (0..rows * 80)
                    .map(|i| ((i * 37 + s * 13) & 0xff) as u8)
                    .collect();
                let mut sc = Vec::with_capacity(rows * 10);
                let mut bi = Vec::with_capacity(rows * 10);
                for i in 0..(rows * 5) {
                    sc.extend_from_slice(&even_sc_dict[(i + s) % even_sc_dict.len()].to_le_bytes());
                    bi.extend_from_slice(&bi_dict[(i * 3 + s) % bi_dict.len()].to_le_bytes());
                }
                raw_blobs.push((format!("s{s}.weight"), "U32".into(), vec![rows, 20], w));
                raw_blobs.push((format!("s{s}.scales"), "BF16".into(), vec![rows, 5], sc));
                raw_blobs.push((format!("s{s}.biases"), "BF16".into(), vec![rows, 5], bi));
            }
            _ => {
                // `Q38DICT1` `Planes` (both multi-entry `bits > 0` and 1-entry `bits == 0`)
                let w: Vec<u8> = (0..rows * 80)
                    .map(|i| ((i * 53 + s * 7) & 0xff) as u8)
                    .collect();
                let mut raw_sc = Vec::with_capacity(rows * 10);
                for i in 0..(rows * 5) {
                    raw_sc.extend_from_slice(&odd_sc_dict[i % odd_sc_dict.len()].to_le_bytes());
                }
                let raw_bi: Vec<u8> = [0x3c00u16; 40]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let sc_frame = crate::qwen38_pack::encode(&raw_sc).unwrap();
                let bi_frame = crate::qwen38_pack::encode(&raw_bi).unwrap();
                raw_blobs.push((format!("s{s}.weight"), "U32".into(), vec![rows, 20], w));
                raw_blobs.push((
                    format!("s{s}.scales.q38dict1"),
                    "U8".into(),
                    vec![sc_frame.len()],
                    sc_frame,
                ));
                raw_blobs.push((
                    format!("s{s}.biases.q38dict1"),
                    "U8".into(),
                    vec![bi_frame.len()],
                    bi_frame,
                ));
            }
        }
    }

    let mut cur_off = 0usize;
    let mut header_entries = Vec::new();
    for (name, dtype, shape, data) in &raw_blobs {
        let next_off = cur_off + data.len();
        let shape_str: Vec<String> = shape.iter().map(usize::to_string).collect();
        header_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{cur_off},{next_off}]}}",
            shape_str.join(",")
        ));
        cur_off = next_off;
    }
    let header = format!("{{{}}}", header_entries.join(","));
    let mut f = std::fs::File::create(dir.join("model.safetensors")).map_err(|e| e.to_string())?;
    f.write_all(&(header.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
    for (_, _, _, data) in &raw_blobs {
        f.write_all(data).map_err(|e| e.to_string())?;
    }
    drop(f);

    let st = ShardedSafeTensors::open_dir(&dir).map_err(|e| e.to_string())?;
    let mut shards: Vec<PleShard> = Vec::with_capacity(n_shards);
    for s in 0..n_shards {
        match s % 4 {
            0 | 1 => {
                shards.push(PleShard::Tiled(engram_tile::TiledShard::open(
                    &st,
                    &format!("s{s}.q38tile4"),
                    rows,
                )?));
            }
            2 => {
                shards.push(PleShard::Planes {
                    weights: EngramBytes::Mapped(st.tensor_range(&format!("s{s}.weight")).unwrap()),
                    scales: PleParameter {
                        bytes: EngramBytes::Mapped(
                            st.tensor_range(&format!("s{s}.scales")).unwrap(),
                        ),
                        dictionary: false,
                    },
                    biases: PleParameter {
                        bytes: EngramBytes::Mapped(
                            st.tensor_range(&format!("s{s}.biases")).unwrap(),
                        ),
                        dictionary: false,
                    },
                });
            }
            _ => {
                shards.push(PleShard::Planes {
                    weights: EngramBytes::Mapped(st.tensor_range(&format!("s{s}.weight")).unwrap()),
                    scales: PleParameter {
                        bytes: EngramBytes::Mapped(
                            st.tensor_range(&format!("s{s}.scales.q38dict1")).unwrap(),
                        ),
                        dictionary: true,
                    },
                    biases: PleParameter {
                        bytes: EngramBytes::Mapped(
                            st.tensor_range(&format!("s{s}.biases.q38dict1")).unwrap(),
                        ),
                        dictionary: true,
                    },
                });
            }
        }
    }

    // Place even shards in VRAM and odd shards in CUDA Pinned Host RAM (`DEVICEMAP`).
    for (s, shard) in shards.iter_mut().enumerate() {
        if s % 2 == 0 {
            assert!(shard.upload_to_vram(&ctx, &st)?);
        }
    }
    let mut rem_entries: Vec<&mut EngramBytes> = Vec::new();
    for shard in &mut shards {
        if !shard.is_vram() {
            shard.push_entries(&mut rem_entries);
        }
    }
    make_pinned(&ctx, &st, &mut rem_entries, 4);

    let mut dict_pool = Vec::new();
    let mut descs = Vec::with_capacity(n_shards);
    for shard in &shards {
        descs.push(shard.build_gpu_desc(&st, rows, &mut dict_pool)?.unwrap());
    }

    // Planted-Fault Red Control: shrink shard 0's exact-size VRAM buffer by 80 bytes and query its last row!
    let mut undersized_guard: Option<DeviceBuf> = None;
    if fault {
        let full_bytes = shards[0].bytes(&st);
        let short = DeviceBuf::from_host_bytes(
            &ctx,
            &st.get("s0.q38tile4").unwrap().data[..full_bytes - 80],
        )?;
        descs[0].w_ptr = short.ptr;
        undersized_guard = Some(short);
    }

    let multipliers = [
        -6_364_136_223_846_793_005i64,
        1_442_695_040_888_963_407,
        -2_266_404_186_210_603_139,
    ];
    let head_sizes: [i64; 16] = std::array::from_fn(|_| rows as i64);
    let head_offsets: [i64; 16] = std::array::from_fn(|h| (h * rows) as i64);
    let meta = Q38PleMetaGpu {
        multipliers: [
            if fault { 0 } else { multipliers[0] },
            if fault { 0 } else { multipliers[1] },
            if fault { 0 } else { multipliers[2] },
            0,
        ],
        head_sizes,
        head_offsets: if fault {
            let mut offs = head_offsets;
            offs[0] = (rows - 1) as i64; // Deterministically hits the missing 80B tail of shard 0!
            offs
        } else {
            head_offsets
        },
        shard_rows: rows as i64,
        num_shards: n_shards as u32,
        _pad: 0,
    };

    let tokens: [u32; 8] = [
        17,
        999,
        Q38_PLE_EOS_ID as u32,
        42,
        0,
        Q38_PLE_EOS_ID as u32,
        Q38_PLE_EOS_ID as u32,
        123_456,
    ];
    let b_count = tokens.len();
    let mut eg = GpuEngramEngine::new(
        &ctx,
        b_count,
        &meta,
        descs,
        &dict_pool,
        8,
        8,
        crate::qwen38_engram::CUDA_ENGRAM_SRC,
    )?;

    let mut p2 = Q38_PLE_EOS_ID;
    let mut p1 = Q38_PLE_EOS_ID;
    let mut host_tri_bytes = Vec::with_capacity(b_count * 16);
    let mut cpu_ref = vec![0.0f32; b_count * Q38_D];

    for (b, &tok) in tokens.iter().enumerate() {
        let s0 = tok as i64;
        let s1 = p1;
        let s2 = p2;
        if s0 == Q38_PLE_EOS_ID {
            p2 = Q38_PLE_EOS_ID;
            p1 = Q38_PLE_EOS_ID;
        } else {
            p2 = p1;
            p1 = s0;
        }
        for v in [tok as i32, s0 as i32, s1 as i32, s2 as i32] {
            host_tri_bytes.extend_from_slice(&v.to_le_bytes());
        }
        if !fault {
            for h in 0..16usize {
                let mixed = if h < 8 {
                    s0.wrapping_mul(multipliers[0]) ^ s1.wrapping_mul(multipliers[1])
                } else {
                    s0.wrapping_mul(multipliers[0])
                        ^ s1.wrapping_mul(multipliers[1])
                        ^ s2.wrapping_mul(multipliers[2])
                };
                let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                let s_idx = (gid / (rows as i64)) as usize;
                let r_idx = (gid % (rows as i64)) as usize;
                let (w_row, scales, biases) = match &shards[s_idx] {
                    PleShard::Tiled(ts) => ts.row(&st, r_idx)?,
                    PleShard::Planes {
                        weights,
                        scales,
                        biases,
                    } => {
                        let w = weights.get(&st).as_chunks::<80>().0.get(r_idx).unwrap();
                        let decode_p = |p: &PleParameter| -> [u16; 5] {
                            let d = p.bytes.get(&st);
                            if p.dictionary {
                                let f = crate::qwen38_pack::Frame::open(d, rows * 5).unwrap();
                                std::array::from_fn(|g| f.word(r_idx * 5 + g).unwrap())
                            } else {
                                let c = d.as_chunks::<10>().0.get(r_idx).unwrap();
                                std::array::from_fn(|g| {
                                    u16::from_le_bytes([c[2 * g], c[2 * g + 1]])
                                })
                            }
                        };
                        (w, decode_p(scales), decode_p(biases))
                    }
                };
                let out_h = &mut cpu_ref[b * Q38_D + h * 160..b * Q38_D + (h + 1) * 160];
                for g in 0..5usize {
                    let sc = bf16_to_f32(scales[g]);
                    let bi = bf16_to_f32(biases[g]);
                    for wi in 0..4usize {
                        let off = (g * 4 + wi) * 4;
                        let word = u32::from_le_bytes(w_row[off..off + 4].try_into().unwrap());
                        let base = g * 32 + wi * 8;
                        for j in 0..8usize {
                            let nib = ((word >> (4 * j)) & 0xf) as f32;
                            out_h[base + j] = nib.mul_add(sc, bi);
                        }
                    }
                }
            }
        }
    }

    let d_tri = DeviceBuf::from_host_bytes(&ctx, &host_tri_bytes)?;
    let d_out = DeviceBuf::alloc_zeroed(&ctx, b_count * Q38_D * 4)?;
    unsafe {
        check_cu(
            (ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
            "sync before engram gather test",
        )?;
    }
    eg.launch_gather(eg.ple_stream, false, false, d_tri.ptr, b_count, d_out.ptr)?;
    eg.sync_ple_stream()?;

    if !fault {
        let mut gpu_out = vec![0.0f32; b_count * Q38_D];
        d_out.copy_to_host_f32(&mut gpu_out)?;
        for (idx, (&g, &r)) in gpu_out.iter().zip(&cpu_ref).enumerate() {
            assert_eq!(
                g.to_bits(),
                r.to_bits(),
                "0-ULP mismatch at idx={idx} (tok={}, h={}, ch={}): gpu={g} ({:#010x}) vs cpu={r} ({:#010x})",
                idx / Q38_D,
                (idx % Q38_D) / 160,
                idx % 160,
                g.to_bits(),
                r.to_bits(),
            );
        }

        // Also verify live VRAM -> Pinned demotion preserves 0-ULP bitwise identity!
        for (s, shard) in shards.iter_mut().enumerate() {
            if shard.is_vram() {
                assert!(shard.demote_vram_to_pinned(&ctx, &st, &mut eg.host_descs[s])?);
            }
        }
        eg.refresh_descs()?;
        let d_out2 = DeviceBuf::alloc_zeroed(&ctx, b_count * Q38_D * 4)?;
        eg.launch_gather(eg.ple_stream, true, false, d_tri.ptr, b_count, d_out2.ptr)?;
        eg.sync_ple_stream()?;
        let mut gpu_out2 = vec![0.0f32; b_count * Q38_D];
        d_out2.copy_to_host_f32(&mut gpu_out2)?;
        for (idx, (&g, &r)) in gpu_out2.iter().zip(&cpu_ref).enumerate() {
            assert_eq!(
                g.to_bits(),
                r.to_bits(),
                "post-demotion 0-ULP mismatch at idx={idx}"
            );
        }
    }

    drop(undersized_guard);
    drop(eg);
    drop(shards);
    drop(st);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(unix)]
#[test]
#[ignore = "requires an sm_120 CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
fn exact_size_qwen38_engram_gather_0ulp() -> Result<(), String> {
    run_engram_gpu_0ulp_and_exact_size(false)?;
    run_engram_unpack_compact16_0ulp_and_exact_size(false)
}

#[cfg(unix)]
#[test]
#[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds access"]
fn exact_size_qwen38_engram_red_control() -> Result<(), String> {
    let _ = run_engram_gpu_0ulp_and_exact_size(true);
    Ok(())
}

#[cfg(unix)]
#[test]
#[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds access"]
fn exact_size_qwen38_engram_unpack_red_control() -> Result<(), String> {
    let _ = run_engram_unpack_compact16_0ulp_and_exact_size(true);
    Ok(())
}

#[cfg(unix)]
fn run_engram_unpack_compact16_0ulp_and_exact_size(fault: bool) -> Result<(), String> {
    let ctx = CudaContextHandle::init(0)?;
    let meta = Q38PleMetaGpu {
        multipliers: [1, 1, 1, 0],
        head_sizes: [4; 16],
        head_offsets: [0; 16],
        shard_rows: 4,
        num_shards: 1,
        _pad: 0,
    };
    let eg = GpuEngramEngine::new(
        &ctx,
        1,
        &meta,
        vec![Q38ShardGpuDesc::default()],
        &[0u8; 16],
        0,
        1,
        crate::qwen38_engram::CUDA_ENGRAM_SRC,
    )?;
    let mut compact = vec![0u8; COMPACT16_PLE_BYTES];
    let mut cpu_ref = vec![0.0f32; Q38_D];
    let sample_bf16 = [0x3c00u16, 0xbc00, 0x0001, 0x8002, 0x3f80];
    for h in 0..16usize {
        let base = h * 112;
        for i in 0..80usize {
            compact[base + i] = ((h * 31 + i * 17) & 0xff) as u8;
        }
        let mut sc = [0u16; 5];
        let mut bi = [0u16; 5];
        for g in 0..5usize {
            sc[g] = sample_bf16[(h + g) % 5];
            bi[g] = sample_bf16[(h * 2 + g + 1) % 5];
            compact[base + 80 + 2 * g..base + 82 + 2 * g].copy_from_slice(&sc[g].to_le_bytes());
            compact[base + 90 + 2 * g..base + 92 + 2 * g].copy_from_slice(&bi[g].to_le_bytes());
            let sc_f = bf16_to_f32(sc[g]);
            let bi_f = bf16_to_f32(bi[g]);
            for wi in 0..4usize {
                let off = base + (g * 4 + wi) * 4;
                let word = u32::from_le_bytes(compact[off..off + 4].try_into().unwrap());
                for j in 0..8usize {
                    let nib = ((word >> (4 * j)) & 0xf) as f32;
                    cpu_ref[h * 160 + g * 32 + wi * 8 + j] = nib.mul_add(sc_f, bi_f);
                }
            }
        }
    }
    let in_len = if fault {
        COMPACT16_PLE_BYTES - 32
    } else {
        COMPACT16_PLE_BYTES
    };
    let d_in = DeviceBuf::from_host_bytes(&ctx, &compact[..in_len])?;
    let d_out = DeviceBuf::alloc_zeroed(&ctx, Q38_D * 4)?;
    unsafe {
        check_cu(
            (ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
            "sync before unpack_compact16",
        )?;
    }
    eg.launch_unpack_compact16(eg.ple_stream, true, d_in.ptr, d_out.ptr)?;
    eg.sync_ple_stream()?;
    if !fault {
        let mut gpu_out = vec![0.0f32; Q38_D];
        d_out.copy_to_host_f32(&mut gpu_out)?;
        for (idx, (&g, &r)) in gpu_out.iter().zip(&cpu_ref).enumerate() {
            assert_eq!(
                g.to_bits(),
                r.to_bits(),
                "unpack_compact16 0-ULP mismatch at {idx}"
            );
        }
    }
    Ok(())
}
