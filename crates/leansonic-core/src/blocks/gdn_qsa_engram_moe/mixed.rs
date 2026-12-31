//! Profile-guided per-expert Z24 placement across GDDR7 VRAM and pinned host memory (`#248`, `#262`, `#314`).
//! Spilled single-PCIe-read routing inspired by TensorFold (`ashhart/TensorFold`, MIT — PR #5602 by `@shantanugoel`).
use super::*;

pub(crate) const EMBEDDED_CALIBRATED_19L: &str =
    include_str!("../../../profiles/q38_calibrated_19layers.txt");
pub(crate) const EXPERT_BYTES: usize = crate::generated_spec::Q38_MIXED_EXPERT_BYTES_1650_SSOT; // 972,800 B per projection (`2.78 MiB` across 3 projs)
pub(crate) const TABLE_BYTES: usize = crate::generated_spec::Q38_MIXED_TABLE_BYTES_1650_SSOT; // 4,096 B per projection

pub(crate) enum LayerExpertPlan {
    FullVram,
    Mixed(Vec<bool>),
}

pub(crate) struct MixedPlacementPlan {
    pub layers: Vec<LayerExpertPlan>,
}

pub(crate) fn parse_profile_lists(text: &str) -> Result<Vec<Vec<usize>>, String> {
    let mut out = Vec::with_capacity(Q38_LAYERS);
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() && out.len() == Q38_LAYERS {
            break;
        }
        let mut row = Vec::with_capacity(256);
        let mut seen = [false; Q38_EXP];
        for tok in trimmed.split_whitespace() {
            let id: usize = tok
                .parse()
                .map_err(|_| format!("invalid expert index `{tok}`"))?;
            if id >= Q38_EXP || seen[id] {
                return Err(format!(
                    "invalid or duplicate expert {id} in layer {}",
                    out.len()
                ));
            }
            seen[id] = true;
            row.push(id);
        }
        out.push(row);
    }
    if out.len() != Q38_LAYERS {
        return Err(format!(
            "expected {Q38_LAYERS} profile rows, got {}",
            out.len()
        ));
    }
    Ok(out)
}

pub(crate) fn build_mask_with_quota(cal_ids: &[usize], quota: usize) -> Vec<bool> {
    let mut selected = vec![false; Q38_EXP];
    let mut chosen = 0usize;
    for &id in cal_ids {
        if chosen >= quota {
            break;
        }
        if !selected[id] {
            selected[id] = true;
            chosen += 1;
        }
    }
    if chosen < quota {
        for slot in selected.iter_mut() {
            if chosen >= quota {
                break;
            }
            if !*slot {
                *slot = true;
                chosen += 1;
            }
        }
    }
    selected
}

impl MixedPlacementPlan {
    pub(crate) fn plan_for_device(
        ctx: &CudaContextHandle,
        vram_reserve_bytes: usize,
        host_ram_reserve_bytes: usize,
        max_vram_layers: usize,
        force_compact: bool,
        disable_z24: bool,
    ) -> Result<Option<Self>, String> {
        if force_compact || disable_z24 {
            return Ok(None);
        }
        if std::env::var("LEANSONIC_NO_MIXED")
            .map(|v| v == "1")
            .unwrap_or(false)
        {
            return Ok(None);
        }

        if let Ok(profile_env) = std::env::var("Q38_EXPERT_PROFILE") {
            if profile_env.eq_ignore_ascii_case("none") || profile_env == "0" {
                return Ok(None);
            }
            if !profile_env.eq_ignore_ascii_case("auto") {
                let text = std::fs::read_to_string(&profile_env)
                    .map_err(|e| format!("read Q38_EXPERT_PROFILE `{profile_env}`: {e}"))?;
                let lists = parse_profile_lists(&text)?;
                let mut total_hot = 0usize;
                let mut layers = Vec::with_capacity(Q38_LAYERS);
                for row in lists {
                    total_hot += row.len();
                    let mut mask = vec![false; Q38_EXP];
                    for id in row {
                        mask[id] = true;
                    }
                    layers.push(LayerExpertPlan::Mixed(mask));
                }
                let needed_vram = 3 * (total_hot * EXPERT_BYTES + Q38_LAYERS * TABLE_BYTES);
                let needed_host = 3 * (Q38_LAYERS * Q38_EXP - total_hot) * EXPERT_BYTES;
                let (free_vram, _) = ctx.mem_info()?;
                let topo = if ctx
                    .device_attr(crate::cuda_ffi::CU_DEVICE_ATTRIBUTE_INTEGRATED)
                    .unwrap_or(0)
                    != 0
                {
                    crate::generated_sku_portability::MemoryTopology::UnifiedMemory
                } else {
                    crate::generated_sku_portability::MemoryTopology::DiscreteVram
                };
                if !crate::vram_admission::memory_plan_fits(
                    free_vram,
                    available_host_ram_bytes(),
                    needed_vram,
                    needed_host,
                    vram_reserve_bytes,
                    host_ram_reserve_bytes,
                    topo,
                ) {
                    return Err(
                        "Q38_EXPERT_PROFILE exceeds available VRAM or pinned host RAM budget"
                            .into(),
                    );
                }
                return Ok(Some(Self { layers }));
            }
        }

        let (free_vram, _) = ctx.mem_info()?;
        let topo = if ctx
            .device_attr(crate::cuda_ffi::CU_DEVICE_ATTRIBUTE_INTEGRATED)
            .unwrap_or(0)
            != 0
        {
            crate::generated_sku_portability::MemoryTopology::UnifiedMemory
        } else {
            crate::generated_sku_portability::MemoryTopology::DiscreteVram
        };
        let table_overhead = 3 * Q38_LAYERS * TABLE_BYTES; // ~576 KiB
                                                           // Leave an extra `64 MiB` allocator alignment slack across per-layer allocations.
        let slack = 64 * 1024 * 1024;
        let (eff_vram_avail, _) = crate::vram_admission::effective_memory_budget(
            free_vram,
            available_host_ram_bytes(),
            vram_reserve_bytes.saturating_add(table_overhead + slack),
            host_ram_reserve_bytes,
            topo,
        );
        let max_hot_total =
            (eff_vram_avail / (3 * EXPERT_BYTES)).min(max_vram_layers.saturating_mul(Q38_EXP));

        // All 48 layers fit cleanly as contiguous `SwitchMlpTier::Vram`!
        if max_hot_total >= Q38_LAYERS * Q38_EXP {
            return Ok(None);
        }
        // Too little VRAM or host RAM for pinned spillover -> let engine fall back cleanly.
        if max_hot_total < Q38_LAYERS * 16 {
            return Ok(None);
        }
        let cold_total = Q38_LAYERS * Q38_EXP - max_hot_total;
        let needed_vram = 3 * max_hot_total * EXPERT_BYTES + table_overhead + slack;
        let needed_host = 3 * cold_total * EXPERT_BYTES;
        if !crate::vram_admission::memory_plan_fits(
            free_vram,
            available_host_ram_bytes(),
            needed_vram,
            needed_host,
            vram_reserve_bytes,
            host_ram_reserve_bytes,
            topo,
        ) {
            return Ok(None);
        }

        let cal_lists = parse_profile_lists(EMBEDDED_CALIBRATED_19L)?;

        // Near-full VRAM (e.g. `RTX PRO 5000 72GB` with `--spec K` reserving VRAM for MTP):
        // Keep early layers `100%` contiguous `FullVram` and apply calibrated `Mixed` only to the trailing `3` layers!
        if max_hot_total >= 44 * Q38_EXP {
            let full_layers = (max_hot_total / Q38_EXP)
                .saturating_sub(1)
                .min(Q38_LAYERS - 1);
            let rem_layers = Q38_LAYERS - full_layers;
            let rem_hot = max_hot_total.saturating_sub(full_layers * Q38_EXP);
            let base_q = (rem_hot / rem_layers).min(Q38_EXP - 1);
            let extra_q = rem_hot % rem_layers;
            let mut layers = Vec::with_capacity(Q38_LAYERS);
            for (l, cal) in cal_lists.iter().enumerate() {
                if l < full_layers {
                    layers.push(LayerExpertPlan::FullVram);
                } else {
                    let idx = l - full_layers;
                    let q = (base_q + usize::from(idx < extra_q)).min(Q38_EXP - 1);
                    layers.push(LayerExpertPlan::Mixed(build_mask_with_quota(cal, q)));
                }
            }
            return Ok(Some(Self { layers }));
        }

        // Spilled GPUs (`32 GB` `RTX PRO 4500`, `16 GB` `RTX 5070 Ti` / `5060 Ti`):
        // Spread hot VRAM quota evenly across all `48` layers in calibrated router-frequency order!
        let base_q = max_hot_total / Q38_LAYERS;
        let extra_q = max_hot_total % Q38_LAYERS;
        let mut layers = Vec::with_capacity(Q38_LAYERS);
        for (l, cal) in cal_lists.iter().enumerate() {
            let q = (base_q + usize::from(l < extra_q)).min(Q38_EXP - 1);
            layers.push(LayerExpertPlan::Mixed(build_mask_with_quota(cal, q)));
        }
        Ok(Some(Self { layers }))
    }
}

pub(crate) enum HotExpertSlab {
    Vram(DeviceBuf),
    HostPinned { _backing: PinnedHostBuf },
}

pub(crate) struct MixedExperts {
    pub(crate) hot: HotExpertSlab,
    pub(crate) _cold: PinnedHostBuf,
    pub(crate) pointers: DeviceBuf,
    pub(crate) bases: Z24LayerBases,
    /// Per-expert `(gate_host_ptr, up_host_ptr, down_host_ptr)` for host-pinned experts; `(0, 0, 0)` for VRAM hot experts.
    pub(crate) cold_host_ptrs: Box<[(u64, u64, u64); Q38_EXP]>,
}

impl MixedExperts {
    #[inline]
    pub(crate) fn hot_vram_range(&self) -> (u64, u64) {
        match &self.hot {
            HotExpertSlab::Vram(hot) => (hot.ptr, hot.ptr + hot.byte_len as u64),
            HotExpertSlab::HostPinned { .. } => (0, 0),
        }
    }

    #[inline]
    pub(crate) fn pointers_ptr(&self) -> u64 {
        self.pointers.ptr
    }

    #[inline]
    pub(crate) fn cold_host_ptrs(&self) -> &[(u64, u64, u64); Q38_EXP] {
        &self.cold_host_ptrs
    }

    /// Move this layer's hot experts to pinned RAM without changing Z24 bytes or expert IDs.
    /// The caller has synchronized both streams and released graphs using the old table.
    pub(crate) fn pin_hot_experts(
        &mut self,
        ctx: &Arc<CudaContextHandle>,
    ) -> Result<usize, String> {
        let HotExpertSlab::Vram(hot) = &self.hot else {
            return Ok(0);
        };
        let count = hot.byte_len / (3 * EXPERT_BYTES);
        if count == 0 {
            return Ok(0);
        }
        let pinned = PinnedHostBuf::alloc_uninit(ctx, hot.byte_len)?;
        let mut table = vec![0u8; self.pointers.byte_len];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(pinned.host_ptr.cast(), hot.ptr, hot.byte_len),
                "DtoH(mixed experts for KV growth)",
            )?;
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    table.as_mut_ptr().cast(),
                    self.pointers.ptr,
                    table.len(),
                ),
                "DtoH(mixed expert table)",
            )?;
        }
        let end = hot.ptr + hot.byte_len as u64;
        let mut new_cold_host = self.cold_host_ptrs.clone();
        for (idx, entry) in table.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let address = u64::from_ne_bytes(*entry);
            if (hot.ptr..end).contains(&address) {
                let off = address - hot.ptr;
                *entry = (pinned.dev_ptr + off).to_ne_bytes();
                let proj = idx / Q38_EXP;
                let ex = idx % Q38_EXP;
                let hptr = pinned.host_ptr as u64 + off;
                match proj {
                    0 => new_cold_host[ex].0 = hptr,
                    1 => new_cold_host[ex].1 = hptr,
                    2 => new_cold_host[ex].2 = hptr,
                    _ => {}
                }
            }
        }
        // Publish both replacements only after every fallible allocation and copy succeeds.
        let pointers = DeviceBuf::from_host_bytes(ctx, &table)?;
        // The pageable upload can return after staging on the legacy stream.
        // Finish it before exposing the replacement to the non-blocking compute stream.
        ctx.sync_stream(core::ptr::null_mut())?;
        self.pointers = pointers;
        self.cold_host_ptrs = new_cold_host;
        self.hot = HotExpertSlab::HostPinned { _backing: pinned };
        Ok(count)
    }

    pub(crate) fn load(
        ctx: &Arc<CudaContextHandle>,
        selected: &[bool],
        layer: usize,
        projections: [(ExpertWeight, ExpertParameter, ExpertParameter); 3],
        low: &mut [u32],
        high: &mut [u32],
    ) -> Result<Self, String> {
        let hot_count = selected.iter().filter(|&&hot| hot).count();
        let cold_count = Q38_EXP - hot_count;
        let hot = DeviceBuf::alloc_uninit(ctx, (3 * hot_count * EXPERT_BYTES).max(16))?;
        let cold = PinnedHostBuf::alloc_uninit(ctx, (3 * cold_count * EXPERT_BYTES).max(16))?;
        let mut pointers = Vec::with_capacity(3 * TABLE_BYTES);
        let mut bases = [0u32; 3];
        let mut staging = vec![0u8; hot_count * EXPERT_BYTES];
        let host = unsafe {
            core::slice::from_raw_parts_mut(
                cold.host_ptr.cast::<core::mem::MaybeUninit<u8>>(),
                cold.byte_len,
            )
        };
        for (proj, (weights, scales, biases)) in projections.into_iter().enumerate() {
            let weights = weights.whole()?;
            let scales = scales.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
            let biases = biases.bytes(0, SW_GROUPS_PER_PROJ * 2)?;
            let (sc, bi) = pack_z24_sb_slice(&scales, &biases, low, high).ok_or_else(|| {
                format!("layer {layer}, projection {proj} exceeds Z24 exponent span")
            })?;
            bases[proj] = u32::from(sc) | (u32::from(bi) << 8);
            let planes = [
                weights.as_ref(),
                u32_slice_bytes(low),
                u32_slice_bytes(high),
            ];
            let sizes = [
                EX_W_BYTES,
                SW_Z24_LO_BYTES / Q38_EXP,
                SW_Z24_HI_BYTES / Q38_EXP,
            ];
            let mut hot_idx = 0usize;
            let mut cold_idx = 0usize;
            for (expert, &is_hot) in selected.iter().enumerate() {
                let (start, address) = if is_hot {
                    let offset = hot_idx * EXPERT_BYTES;
                    hot_idx += 1;
                    (offset, hot.ptr + (proj * staging.len() + offset) as u64)
                } else {
                    let offset = (proj * cold_count + cold_idx) * EXPERT_BYTES;
                    cold_idx += 1;
                    (offset, cold.dev_ptr + offset as u64)
                };
                pointers.extend_from_slice(&address.to_ne_bytes());
                let mut offset = start;
                for (plane, size) in planes.iter().zip(sizes) {
                    let src = &plane[expert * size..(expert + 1) * size];
                    if is_hot {
                        staging[offset..offset + size].copy_from_slice(src);
                    } else {
                        for (dst_b, &src_b) in host[offset..offset + size].iter_mut().zip(src) {
                            dst_b.write(src_b);
                        }
                    }
                    offset += size;
                }
            }
            if !staging.is_empty() {
                hot.copy_from_host_at(proj * staging.len(), &staging)?;
            }
        }
        let mut cold_host_ptrs = Box::new([(0u64, 0u64, 0u64); Q38_EXP]);
        {
            let mut cold_idx = 0usize;
            for (expert, &is_hot) in selected.iter().enumerate() {
                if !is_hot {
                    let hbase = cold.host_ptr as u64;
                    let g_off = cold_idx * EXPERT_BYTES;
                    let u_off = (cold_count + cold_idx) * EXPERT_BYTES;
                    let d_off = (2 * cold_count + cold_idx) * EXPERT_BYTES;
                    cold_host_ptrs[expert] = (
                        hbase + g_off as u64,
                        hbase + u_off as u64,
                        hbase + d_off as u64,
                    );
                    cold_idx += 1;
                }
            }
        }
        Ok(Self {
            hot: HotExpertSlab::Vram(hot),
            _cold: cold,
            pointers: DeviceBuf::from_host_bytes(ctx, &pointers)?,
            bases: Z24LayerBases {
                up_packed_m1: bases[0] | (bases[1] << 16),
                down_packed_m1: bases[2],
            },
            cold_host_ptrs,
        })
    }
}

impl SwitchMlpTier {
    pub(crate) fn z24_parts(&self) -> Option<([u64; 9], Z24LayerBases)> {
        let (ptr, bases) = match self {
            Self::Mixed(m) => {
                let base = m.pointers.ptr;
                return Some((
                    [
                        base,
                        0,
                        0,
                        base + TABLE_BYTES as u64,
                        0,
                        0,
                        base + 2 * TABLE_BYTES as u64,
                        0,
                        0,
                    ],
                    m.bases,
                ));
            }
            Self::Vram { buf, z24: Some(b) } => (buf.ptr, *b),
            Self::HostPinned { buf, z24: Some(b) } => (buf.dev_ptr, *b),
            _ => return None,
        };
        Some((
            [
                ZOFF_GATE_W,
                ZOFF_GATE_LO,
                ZOFF_GATE_HI,
                ZOFF_UP_W,
                ZOFF_UP_LO,
                ZOFF_UP_HI,
                ZOFF_DOWN_W,
                ZOFF_DOWN_LO,
                ZOFF_DOWN_HI,
            ]
            .map(|offset| ptr + offset as u64),
            bases,
        ))
    }

    pub(crate) fn spilled_host_ptrs(&self) -> Option<&[(u64, u64, u64); Q38_EXP]> {
        match self {
            Self::Mixed(m) => Some(m.cold_host_ptrs()),
            _ => None,
        }
    }
}
