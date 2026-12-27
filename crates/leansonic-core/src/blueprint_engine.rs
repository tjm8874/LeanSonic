//! Issue `#1529` Milestone B: Generic Composable `BlueprintEngine`.
//!
//! Instantiates and validates any declarative `ModelBlueprint` using zero-cost static-dispatch
//! block enums (`MixerBlock`, `FfnBlock`, `ResidualBlock`, `MemoryBlock`, `HeadBlock`, `SpecBlock`),
//! `#1527`'s `GraphCachePool<K>`, and Lean 4 `ModelBlueprint.lean` `LowRustIR` guards
//! (`blueprint_cliff_admit_1529_ir`, `blueprint_vram_admit_1529_ir`, `blueprint_layer_dim_ok_1529_ir`).
//!
//! Zero `dyn Trait` on hot paths, `+0 ns` dispatch overhead, `+0 B` extra VRAM.

use std::hash::Hash;
use std::sync::Arc;

use crate::blocks::ffn::{DenseFfnBlock, DenseFfnSpec, FfnBlock, RoutedMoeBlock, RoutedMoeSpec};
use crate::blocks::head::{
    CertifiedHeadBlock, CertifiedHeadSpec, HeadBlock, SparseMaskedHeadBlock, SparseMaskedHeadSpec,
};
use crate::blocks::memory::{MemoryBlock, PleEngramBlock, PleEngramSpec};
use crate::blocks::mixer::{
    DsaBlock, DsaBlockSpec, GdnBlock, GdnBlockSpec, GdpBlock, GdpBlockSpec, GqaFullBlock,
    GqaFullBlockSpec, MixerBlock, QsaBlock, QsaBlockSpec, QsaKvQuantMode, SwaBlock, SwaBlockSpec,
};
use crate::blocks::residual::{
    HcResidualBlock, HcResidualSpec, RecurrentLoopBlock, RecurrentLoopSpec, ResidualBlock,
};
use crate::blocks::spec::{DFlash2Block, DFlash2BlockSpec, MtpBlock, MtpBlockSpec, SpecBlock};
use crate::blocks::{BlockStateLayout, BlockStateOps};
use crate::cuda_ffi::{CUstream, CudaContextHandle};
use crate::cuda_graph_pool::{GraphCachePool, GraphExecOutcome};
use crate::generated_low_ir::{
    blueprint_cliff_admit_1529_ir, blueprint_layer_dim_ok_1529_ir, blueprint_vram_admit_1529_ir,
};
use crate::generated_spec::{
    BLUEPRINT_DORY2_HIDDEN_DIM_1529_SSOT, BLUEPRINT_DORY2_PHYS_LAYERS_1529_SSOT,
    BLUEPRINT_DORY2_VOCAB_1529_SSOT, BLUEPRINT_INK2_GLOBAL_LAYERS_1555_SSOT,
    BLUEPRINT_INK2_HIDDEN_DIM_1555_SSOT, BLUEPRINT_INK2_LAYERS_1555_SSOT,
    BLUEPRINT_INK2_SWA_LAYERS_1555_SSOT, BLUEPRINT_INK2_VOCAB_1555_SSOT,
    BLUEPRINT_MG_GLOBAL_LAYERS_1529_SSOT, BLUEPRINT_MG_HIDDEN_DIM_1529_SSOT,
    BLUEPRINT_MG_LAYERS_1529_SSOT, BLUEPRINT_MG_SWA_LAYERS_1529_SSOT, BLUEPRINT_MG_VOCAB_1529_SSOT,
    BLUEPRINT_NC_DSA_LAYERS_1555_SSOT, BLUEPRINT_NC_GDP_LAYERS_1555_SSOT,
    BLUEPRINT_NC_HIDDEN_DIM_1555_SSOT, BLUEPRINT_NC_LAYERS_1555_SSOT, BLUEPRINT_NC_VOCAB_1555_SSOT,
    BLUEPRINT_Q38_GDN_LAYERS_1555_SSOT, BLUEPRINT_Q38_HIDDEN_DIM_1555_SSOT,
    BLUEPRINT_Q38_LAYERS_1555_SSOT, BLUEPRINT_Q38_QSA_LAYERS_1555_SSOT,
    BLUEPRINT_Q38_VOCAB_1555_SSOT, BLUEPRINT_Q4_GDN_LAYERS_1555_SSOT,
    BLUEPRINT_Q4_HIDDEN_DIM_1555_SSOT, BLUEPRINT_Q4_LAYERS_1555_SSOT,
    BLUEPRINT_Q4_QSA_LAYERS_1555_SSOT, BLUEPRINT_Q4_VOCAB_1555_SSOT,
};

/// One verified transformer / hybrid layer composed purely of static-dispatch blocks.
pub struct BlueprintLayer {
    pub layer_idx: usize,
    pub hidden_dim: usize,
    pub mixer: MixerBlock,
    pub ffn: FfnBlock,
    pub memory: MemoryBlock,
}

impl BlueprintLayer {
    #[inline]
    pub fn per_slot_state_bytes(&self) -> usize {
        self.mixer
            .state_layout()
            .per_slot_bytes
            .saturating_add(self.ffn.state_layout().per_slot_bytes)
            .saturating_add(self.memory.state_layout().map_or(0, |l| l.per_slot_bytes))
    }

    #[inline]
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        self.mixer.reset_slot(slot)?;
        self.memory.reset_slot(slot)
    }

    #[inline]
    pub fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<(), String> {
        let _ = self.mixer.rollback_slot(slot, n_drop)?;
        let _ = self.memory.rollback_slot(slot, n_drop)?;
        Ok(())
    }

    #[inline]
    pub fn snapshot_bytes(&self, slot: usize) -> usize {
        self.mixer
            .snapshot_bytes(slot)
            .saturating_add(self.memory.snapshot_bytes(slot))
    }
}

/// Complete declarative blueprint descriptor validated against Lean 4 `ModelBlueprint.lean`.
pub struct BlueprintDescriptor {
    pub slug: &'static str,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub max_slots: usize,
    pub total_weight_bytes: usize,
    pub residual: ResidualBlock,
    pub layers: Vec<BlueprintLayer>,
    pub head: HeadBlock,
    pub drafter: Option<SpecBlock>,
}

/// Generic verified model engine managing multi-layer block state lifecycle, VRAM admission,
/// rollback, snapshot sizing, and CUDA Graph capture (`GraphCachePool<K>`).
pub struct BlueprintEngine<K: Eq + Hash + Clone = (usize, usize)> {
    pub slug: &'static str,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub max_slots: usize,
    pub total_weight_bytes: usize,
    pub residual: ResidualBlock,
    pub layers: Vec<BlueprintLayer>,
    pub head: HeadBlock,
    pub drafter: Option<SpecBlock>,
    pub graph_pool: GraphCachePool<K>,
}

impl<K: Eq + Hash + Clone> BlueprintEngine<K> {
    /// Validates every layer, head, and drafter against Lean 4 `ModelBlueprint.lean` IR contracts
    /// (dimensions, Blackwell SMEM/grid cliffs, rollback reversibility, and VRAM admission).
    pub fn new(
        desc: BlueprintDescriptor,
        usable_vram_bytes: usize,
        max_cached_graphs: usize,
    ) -> Result<Self, String> {
        if desc.layers.is_empty() || desc.max_slots == 0 {
            return Err("BlueprintEngine::new: layers and max_slots must be non-empty".to_string());
        }
        if !blueprint_layer_dim_ok_1529_ir(
            desc.head.hidden_dim() as u64,
            desc.head.hidden_dim() as u64,
            desc.hidden_dim as u64,
        ) || desc.head.vocab_size() != desc.vocab_size
        {
            return Err(format!(
                "BlueprintEngine::new({}): head dim/vocab mismatch",
                desc.slug
            ));
        }
        let head_layout = desc.head.state_layout();
        if !blueprint_cliff_admit_1529_ir(
            head_layout.smem_bytes as u64,
            head_layout.max_grid_y as u64,
        ) {
            return Err(format!(
                "BlueprintEngine::new({}): head violates Blackwell SMEM/grid cliff",
                desc.slug
            ));
        }

        let mut per_slot_state = head_layout.per_slot_bytes;
        for layer in &desc.layers {
            // Issue `#1570`: enforce Lean 4 `layerWellTyped` against BOTH layer-declared dims AND
            // actual mixer / FFN / optional PLE block hidden dimensions.
            if !blueprint_layer_dim_ok_1529_ir(
                layer.hidden_dim as u64,
                layer.ffn.hidden_dim() as u64,
                desc.hidden_dim as u64,
            ) || !blueprint_layer_dim_ok_1529_ir(
                layer.mixer.hidden_dim() as u64,
                layer.mixer.hidden_dim() as u64,
                desc.hidden_dim as u64,
            ) {
                return Err(format!(
                    "BlueprintEngine::new({}): layer {} hidden_dim mismatch (declared={}, mixer={}, ffn={}, model={})",
                    desc.slug,
                    layer.layer_idx,
                    layer.hidden_dim,
                    layer.mixer.hidden_dim(),
                    layer.ffn.hidden_dim(),
                    desc.hidden_dim
                ));
            }
            if let Some(mem_dim) = layer.memory.hidden_dim() {
                if !blueprint_layer_dim_ok_1529_ir(
                    mem_dim as u64,
                    mem_dim as u64,
                    desc.hidden_dim as u64,
                ) {
                    return Err(format!(
                        "BlueprintEngine::new({}): layer {} memory hidden_dim mismatch (memory={}, model={})",
                        desc.slug, layer.layer_idx, mem_dim, desc.hidden_dim
                    ));
                }
            }
            let ml = layer.mixer.state_layout();
            let fl = layer.ffn.state_layout();
            if !blueprint_cliff_admit_1529_ir(ml.smem_bytes as u64, ml.max_grid_y as u64)
                || !blueprint_cliff_admit_1529_ir(fl.smem_bytes as u64, fl.max_grid_y as u64)
            {
                return Err(format!(
                    "BlueprintEngine::new({}): layer {} violates Blackwell SMEM/grid cliff",
                    desc.slug, layer.layer_idx
                ));
            }
            if !ml.rollback_reversible || !fl.rollback_reversible {
                return Err(format!(
                    "BlueprintEngine::new({}): layer {} is not 0-ULP rollback reversible",
                    desc.slug, layer.layer_idx
                ));
            }
            if let Some(mem_l) = layer.memory.state_layout() {
                if !blueprint_cliff_admit_1529_ir(mem_l.smem_bytes as u64, mem_l.max_grid_y as u64)
                {
                    return Err(format!(
                        "BlueprintEngine::new({}): layer {} memory violates cliff",
                        desc.slug, layer.layer_idx
                    ));
                }
            }
            per_slot_state = per_slot_state.saturating_add(layer.per_slot_state_bytes());
        }

        if let Some(ref d) = desc.drafter {
            if !blueprint_layer_dim_ok_1529_ir(
                d.hidden_dim() as u64,
                d.hidden_dim() as u64,
                desc.hidden_dim as u64,
            ) {
                return Err(format!(
                    "BlueprintEngine::new({}): drafter hidden_dim mismatch (drafter={}, model={})",
                    desc.slug,
                    d.hidden_dim(),
                    desc.hidden_dim
                ));
            }
            let dl = d.state_layout();
            if !blueprint_cliff_admit_1529_ir(dl.smem_bytes as u64, dl.max_grid_y as u64)
                || !dl.rollback_reversible
            {
                return Err(format!(
                    "BlueprintEngine::new({}): drafter violates cliff/rollback contract",
                    desc.slug
                ));
            }
            per_slot_state = per_slot_state.saturating_add(dl.per_slot_bytes);
        }

        if !blueprint_vram_admit_1529_ir(
            desc.total_weight_bytes as u64,
            per_slot_state as u64,
            desc.max_slots as u64,
            usable_vram_bytes as u64,
        ) {
            return Err(format!(
                "BlueprintEngine::new({}): VRAM admission rejected (weights={} + {} * {} > usable={})",
                desc.slug, desc.total_weight_bytes, desc.max_slots, per_slot_state, usable_vram_bytes
            ));
        }

        Ok(Self {
            slug: desc.slug,
            hidden_dim: desc.hidden_dim,
            vocab_size: desc.vocab_size,
            max_slots: desc.max_slots,
            total_weight_bytes: desc.total_weight_bytes,
            residual: desc.residual,
            layers: desc.layers,
            head: desc.head,
            drafter: desc.drafter,
            graph_pool: GraphCachePool::new(max_cached_graphs),
        })
    }

    /// Total per-slot persistent state bytes across all layers, head, and optional drafter.
    pub fn per_slot_state_bytes(&self) -> usize {
        let layer_sum: usize = self
            .layers
            .iter()
            .map(BlueprintLayer::per_slot_state_bytes)
            .sum();
        let draft_sum = self
            .drafter
            .as_ref()
            .map_or(0, |d| d.state_layout().per_slot_bytes);
        layer_sum
            .saturating_add(self.head.state_layout().per_slot_bytes)
            .saturating_add(draft_sum)
    }

    /// Live snapshot byte footprint for `slot` (wired into `#1527` `UnifiedPrefixParkPool`).
    pub fn snapshot_bytes(&self, slot: usize) -> usize {
        let layer_sum: usize = self.layers.iter().map(|l| l.snapshot_bytes(slot)).sum();
        let draft_sum = self.drafter.as_ref().map_or(0, |d| d.snapshot_bytes(slot));
        layer_sum.saturating_add(draft_sum)
    }

    /// Resets every stateful block in `slot` atomically (`#1521`).
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        for layer in &mut self.layers {
            layer.reset_slot(slot)?;
        }
        if let Some(ref mut d) = self.drafter {
            d.reset_slot(slot)?;
        }
        Ok(())
    }

    /// Rolls back every stateful block in `slot` by `n_drop` tokens (`0-ULP` reversible).
    pub fn rollback_slot(&mut self, slot: usize, n_drop: usize) -> Result<(), String> {
        for layer in &mut self.layers {
            layer.rollback_slot(slot, n_drop)?;
        }
        if let Some(ref mut d) = self.drafter {
            let _ = d.rollback_slot(slot, n_drop)?;
        }
        Ok(())
    }

    /// Executes a blueprint forward/verify step through `GraphCachePool<K>` (zero `dyn Trait`).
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
        self.graph_pool
            .run_or_capture(ctx, key, allow_capture, record_fn)
    }

    /// Returns static physical layout summary for layer `idx`.
    #[inline]
    pub fn layer_mixer_layout(&self, idx: usize) -> Option<BlockStateLayout> {
        self.layers.get(idx).map(|l| l.mixer.state_layout())
    }
}

/// Canonical `Muse-Glimmer-1.5-30B-NVFP4` blueprint (`39` SWA + `13` Global NoPE + `DFlash2`).
pub fn muse_glimmer_blueprint_descriptor(
    max_slots: usize,
    max_ctx: usize,
    with_dflash2: bool,
) -> Result<BlueprintDescriptor, String> {
    let mut layers = Vec::with_capacity(BLUEPRINT_MG_LAYERS_1529_SSOT);
    for l in 0..BLUEPRINT_MG_LAYERS_1529_SSOT {
        // Every 4th layer (3, 7, 11, ..., 51) is Global NoPE GQA (13 total); others are SWA (39 total).
        let is_global = (l + 1) % 4 == 0;
        let mixer = if is_global {
            MixerBlock::GqaFull(GqaFullBlock::new(
                GqaFullBlockSpec::muse_glimmer(max_ctx),
                max_slots,
            )?)
        } else {
            MixerBlock::Swa(SwaBlock::new(SwaBlockSpec::muse_glimmer(), max_slots)?)
        };
        layers.push(BlueprintLayer {
            layer_idx: l,
            hidden_dim: BLUEPRINT_MG_HIDDEN_DIM_1529_SSOT,
            mixer,
            ffn: FfnBlock::Dense(DenseFfnBlock {
                spec: DenseFfnSpec::muse_glimmer(),
            }),
            memory: MemoryBlock::None,
        });
    }
    debug_assert_eq!(
        layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerBlock::Swa(_)))
            .count(),
        BLUEPRINT_MG_SWA_LAYERS_1529_SSOT
    );
    debug_assert_eq!(
        layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerBlock::GqaFull(_)))
            .count(),
        BLUEPRINT_MG_GLOBAL_LAYERS_1529_SSOT
    );
    let drafter = if with_dflash2 {
        Some(SpecBlock::DFlash2(DFlash2Block::new(
            DFlash2BlockSpec::muse_glimmer(),
            max_slots,
        )?))
    } else {
        None
    };
    Ok(BlueprintDescriptor {
        slug: "muse-glimmer",
        hidden_dim: BLUEPRINT_MG_HIDDEN_DIM_1529_SSOT,
        vocab_size: BLUEPRINT_MG_VOCAB_1529_SSOT,
        max_slots,
        total_weight_bytes: 17_287_243_366,
        residual: ResidualBlock::Standard,
        layers,
        head: HeadBlock::CertifiedHead(CertifiedHeadBlock {
            spec: CertifiedHeadSpec::muse_glimmer(),
        }),
        drafter,
    })
}

/// Canonical `Dory2.0-4B` blueprint (`52` physical layers: `14` Prologue + `24` Loop x `K=4` + `14` Epilogue).
pub fn dory2_blueprint_descriptor(
    max_slots: usize,
    max_ctx: usize,
) -> Result<BlueprintDescriptor, String> {
    let mut layers = Vec::with_capacity(BLUEPRINT_DORY2_PHYS_LAYERS_1529_SSOT);
    for l in 0..BLUEPRINT_DORY2_PHYS_LAYERS_1529_SSOT {
        let is_gqa = matches!(l, 5 | 11 | 17 | 23 | 29 | 35 | 39 | 43 | 47 | 50);
        let mixer = if is_gqa {
            MixerBlock::GqaFull(GqaFullBlock::new(
                GqaFullBlockSpec::dory2(max_ctx),
                max_slots,
            )?)
        } else {
            MixerBlock::Gdp(GdpBlock::new(GdpBlockSpec::dory2(), max_slots)?)
        };
        layers.push(BlueprintLayer {
            layer_idx: l,
            hidden_dim: BLUEPRINT_DORY2_HIDDEN_DIM_1529_SSOT,
            mixer,
            ffn: FfnBlock::Dense(DenseFfnBlock {
                spec: DenseFfnSpec::dory2(),
            }),
            memory: MemoryBlock::None,
        });
    }
    Ok(BlueprintDescriptor {
        slug: "dory2",
        hidden_dim: BLUEPRINT_DORY2_HIDDEN_DIM_1529_SSOT,
        vocab_size: BLUEPRINT_DORY2_VOCAB_1529_SSOT,
        max_slots,
        total_weight_bytes: 4_617_089_843,
        residual: ResidualBlock::RecurrentLoop(RecurrentLoopBlock {
            spec: RecurrentLoopSpec::dory2(),
        }),
        layers,
        head: HeadBlock::SparseMasked(SparseMaskedHeadBlock {
            spec: SparseMaskedHeadSpec::dory2(),
        }),
        drafter: Some(SpecBlock::Mtp(MtpBlock::new(
            MtpBlockSpec::dory2_loop_draft(),
            max_slots,
        )?)),
    })
}

/// Canonical `Qwen4-35B-A3B` blueprint (`30` GDN + `10` QSA, HC-4, PLE, 256E Top-8, `#1555`).
pub fn qwen4_blueprint_descriptor(
    max_slots: usize,
    max_ctx: usize,
    with_dflash2: bool,
) -> Result<BlueprintDescriptor, String> {
    let mut layers = Vec::with_capacity(BLUEPRINT_Q4_LAYERS_1555_SSOT);
    for l in 0..BLUEPRINT_Q4_LAYERS_1555_SSOT {
        let is_qsa = (l + 1) % 4 == 0;
        let mixer = if is_qsa {
            MixerBlock::Qsa(QsaBlock::new(
                QsaBlockSpec::qwen4(max_ctx, QsaKvQuantMode::Int8Group32),
                max_slots,
            )?)
        } else {
            MixerBlock::Gdn(GdnBlock::new(GdnBlockSpec::qwen4(), max_slots)?)
        };
        layers.push(BlueprintLayer {
            layer_idx: l,
            hidden_dim: BLUEPRINT_Q4_HIDDEN_DIM_1555_SSOT,
            mixer,
            ffn: FfnBlock::RoutedMoe(RoutedMoeBlock {
                spec: RoutedMoeSpec::qwen4(),
            }),
            memory: MemoryBlock::PleEngram(PleEngramBlock::new(PleEngramSpec::qwen4(), max_slots)?),
        });
    }
    debug_assert_eq!(
        layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerBlock::Gdn(_)))
            .count(),
        BLUEPRINT_Q4_GDN_LAYERS_1555_SSOT
    );
    debug_assert_eq!(
        layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerBlock::Qsa(_)))
            .count(),
        BLUEPRINT_Q4_QSA_LAYERS_1555_SSOT
    );
    let drafter = if with_dflash2 {
        Some(SpecBlock::DFlash2(DFlash2Block::new(
            DFlash2BlockSpec::qwen4(2112),
            max_slots,
        )?))
    } else {
        None
    };
    Ok(BlueprintDescriptor {
        slug: "qwen4",
        hidden_dim: BLUEPRINT_Q4_HIDDEN_DIM_1555_SSOT,
        vocab_size: BLUEPRINT_Q4_VOCAB_1555_SSOT,
        max_slots,
        total_weight_bytes: 21_582_210_662,
        residual: ResidualBlock::HyperConnection(HcResidualBlock {
            spec: HcResidualSpec::qwen4(),
        }),
        layers,
        head: HeadBlock::CertifiedHead(CertifiedHeadBlock {
            spec: CertifiedHeadSpec::qwen4(),
        }),
        drafter,
    })
}

/// Canonical `Qwen3.8-Flash-Next` blueprint (`36` GDN + `12` QSA, HC-4, PLE, 512E Top-10, `#1555`).
pub fn qwen38_blueprint_descriptor(
    max_slots: usize,
    max_ctx: usize,
) -> Result<BlueprintDescriptor, String> {
    let mut layers = Vec::with_capacity(BLUEPRINT_Q38_LAYERS_1555_SSOT);
    for l in 0..BLUEPRINT_Q38_LAYERS_1555_SSOT {
        let is_qsa = (l + 1) % 4 == 0;
        let mixer = if is_qsa {
            MixerBlock::Qsa(QsaBlock::new(
                QsaBlockSpec::qwen38(max_ctx, QsaKvQuantMode::Int8Group32),
                max_slots,
            )?)
        } else {
            MixerBlock::Gdn(GdnBlock::new(GdnBlockSpec::qwen38(), max_slots)?)
        };
        layers.push(BlueprintLayer {
            layer_idx: l,
            hidden_dim: BLUEPRINT_Q38_HIDDEN_DIM_1555_SSOT,
            mixer,
            ffn: FfnBlock::RoutedMoe(RoutedMoeBlock {
                spec: RoutedMoeSpec::qwen38(),
            }),
            memory: MemoryBlock::PleEngram(PleEngramBlock::new(
                PleEngramSpec::qwen38(),
                max_slots,
            )?),
        });
    }
    debug_assert_eq!(
        layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerBlock::Gdn(_)))
            .count(),
        BLUEPRINT_Q38_GDN_LAYERS_1555_SSOT
    );
    debug_assert_eq!(
        layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerBlock::Qsa(_)))
            .count(),
        BLUEPRINT_Q38_QSA_LAYERS_1555_SSOT
    );
    Ok(BlueprintDescriptor {
        slug: "qwen38",
        hidden_dim: BLUEPRINT_Q38_HIDDEN_DIM_1555_SSOT,
        vocab_size: BLUEPRINT_Q38_VOCAB_1555_SSOT,
        max_slots,
        total_weight_bytes: 42_949_672_960,
        residual: ResidualBlock::HyperConnection(HcResidualBlock {
            spec: HcResidualSpec::qwen38(),
        }),
        layers,
        head: HeadBlock::CertifiedHead(CertifiedHeadBlock {
            spec: CertifiedHeadSpec::qwen38(),
        }),
        drafter: Some(SpecBlock::Mtp(MtpBlock::new(
            MtpBlockSpec::qwen38_mtp(),
            max_slots,
        )?)),
    })
}

/// Canonical `Inkling-2-Mini` blueprint (`16` SWA + `8` Global GQA, 128E Top-8, `#1555`).
pub fn inkling2_blueprint_descriptor(
    max_slots: usize,
    max_ctx: usize,
    with_dflash2: bool,
) -> Result<BlueprintDescriptor, String> {
    let mut layers = Vec::with_capacity(BLUEPRINT_INK2_LAYERS_1555_SSOT);
    for l in 0..BLUEPRINT_INK2_LAYERS_1555_SSOT {
        let is_global = (l + 1) % 3 == 0;
        let mixer = if is_global {
            MixerBlock::GqaFull(GqaFullBlock::new(
                GqaFullBlockSpec::inkling2(max_ctx),
                max_slots,
            )?)
        } else {
            MixerBlock::Swa(SwaBlock::new(SwaBlockSpec::inkling2(1024), max_slots)?)
        };
        layers.push(BlueprintLayer {
            layer_idx: l,
            hidden_dim: BLUEPRINT_INK2_HIDDEN_DIM_1555_SSOT,
            mixer,
            ffn: FfnBlock::RoutedMoe(RoutedMoeBlock {
                spec: RoutedMoeSpec::inkling2(),
            }),
            memory: MemoryBlock::None,
        });
    }
    debug_assert_eq!(
        layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerBlock::Swa(_)))
            .count(),
        BLUEPRINT_INK2_SWA_LAYERS_1555_SSOT
    );
    debug_assert_eq!(
        layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerBlock::GqaFull(_)))
            .count(),
        BLUEPRINT_INK2_GLOBAL_LAYERS_1555_SSOT
    );
    let drafter = if with_dflash2 {
        Some(SpecBlock::DFlash2(DFlash2Block::new(
            DFlash2BlockSpec::inkling2(2048),
            max_slots,
        )?))
    } else {
        None
    };
    Ok(BlueprintDescriptor {
        slug: "inkling2",
        hidden_dim: BLUEPRINT_INK2_HIDDEN_DIM_1555_SSOT,
        vocab_size: BLUEPRINT_INK2_VOCAB_1555_SSOT,
        max_slots,
        total_weight_bytes: 19_756_849_561,
        residual: ResidualBlock::Standard,
        layers,
        head: HeadBlock::CertifiedHead(CertifiedHeadBlock {
            spec: CertifiedHeadSpec::inkling2(),
        }),
        drafter,
    })
}

/// Canonical `Mistral-5-Nano (NemoChonk-95B-A7B)` blueprint (`32` GDP + `8` DSA, 512E Top-8, `#1555`).
pub fn nemochonk_blueprint_descriptor(
    max_slots: usize,
    max_ctx: usize,
) -> Result<BlueprintDescriptor, String> {
    let mut layers = Vec::with_capacity(BLUEPRINT_NC_LAYERS_1555_SSOT);
    for l in 0..BLUEPRINT_NC_LAYERS_1555_SSOT {
        let is_dsa = (l + 1) % 5 == 0;
        let mixer = if is_dsa {
            MixerBlock::Dsa(DsaBlock::new(DsaBlockSpec::nemochonk(max_ctx), max_slots)?)
        } else {
            MixerBlock::Gdp(GdpBlock::new(GdpBlockSpec::nemochonk(), max_slots)?)
        };
        layers.push(BlueprintLayer {
            layer_idx: l,
            hidden_dim: BLUEPRINT_NC_HIDDEN_DIM_1555_SSOT,
            mixer,
            ffn: FfnBlock::RoutedMoe(RoutedMoeBlock {
                spec: RoutedMoeSpec::nemochonk(),
            }),
            memory: MemoryBlock::None,
        });
    }
    debug_assert_eq!(
        layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerBlock::Gdp(_)))
            .count(),
        BLUEPRINT_NC_GDP_LAYERS_1555_SSOT
    );
    debug_assert_eq!(
        layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerBlock::Dsa(_)))
            .count(),
        BLUEPRINT_NC_DSA_LAYERS_1555_SSOT
    );
    Ok(BlueprintDescriptor {
        slug: "mistral-5-nano",
        hidden_dim: BLUEPRINT_NC_HIDDEN_DIM_1555_SSOT,
        vocab_size: BLUEPRINT_NC_VOCAB_1555_SSOT,
        max_slots,
        total_weight_bytes: 52_076_478_464,
        residual: ResidualBlock::Standard,
        layers,
        head: HeadBlock::CertifiedHead(CertifiedHeadBlock {
            spec: CertifiedHeadSpec::nemochonk(),
        }),
        drafter: Some(SpecBlock::Mtp(MtpBlock::new(
            MtpBlockSpec::nemochonk_mtp(),
            max_slots,
        )?)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated_spec::{
        BLUEPRINT_DORY2_PER_SLOT_STATE_BYTES_4096_1571_SSOT,
        BLUEPRINT_INK2_PER_SLOT_STATE_BYTES_4096_1571_SSOT,
        BLUEPRINT_MG_PER_SLOT_STATE_BYTES_4096_1571_SSOT,
        BLUEPRINT_NC_PER_SLOT_STATE_BYTES_4096_1571_SSOT,
        BLUEPRINT_Q38_PER_SLOT_STATE_BYTES_4096_1571_SSOT,
        BLUEPRINT_Q4_PER_SLOT_STATE_BYTES_4096_1571_SSOT,
    };

    #[test]
    fn blueprint_engine_validates_all_six_canonical_models_and_rejects_bad_configs() {
        let mg_desc = muse_glimmer_blueprint_descriptor(1, 4096, true).unwrap();
        let mut mg: BlueprintEngine<(usize, usize)> =
            BlueprintEngine::new(mg_desc, 32 * 1024 * 1024 * 1024, 16).unwrap();
        assert_eq!(mg.layers.len(), 52);
        assert!(mg.per_slot_state_bytes() > 0);
        mg.reset_slot(0).unwrap();

        let dory_desc = dory2_blueprint_descriptor(4, 4096).unwrap();
        let mut dory: BlueprintEngine<(usize, usize)> =
            BlueprintEngine::new(dory_desc, 16 * 1024 * 1024 * 1024, 16).unwrap();
        assert_eq!(dory.layers.len(), 52);
        dory.reset_slot(0).unwrap();

        let q4_desc = qwen4_blueprint_descriptor(1, 4096, true).unwrap();
        let mut q4: BlueprintEngine<(usize, usize)> =
            BlueprintEngine::new(q4_desc, 32 * 1024 * 1024 * 1024, 16).unwrap();
        assert_eq!(q4.layers.len(), 40);
        q4.reset_slot(0).unwrap();

        let q38_desc = qwen38_blueprint_descriptor(1, 4096).unwrap();
        let mut q38: BlueprintEngine<(usize, usize)> =
            BlueprintEngine::new(q38_desc, 72 * 1024 * 1024 * 1024, 16).unwrap();
        assert_eq!(q38.layers.len(), 48);
        q38.reset_slot(0).unwrap();

        let ink2_desc = inkling2_blueprint_descriptor(2, 4096, true).unwrap();
        let mut ink2: BlueprintEngine<(usize, usize)> =
            BlueprintEngine::new(ink2_desc, 32 * 1024 * 1024 * 1024, 16).unwrap();
        assert_eq!(ink2.layers.len(), 24);
        ink2.reset_slot(0).unwrap();

        let nc_desc = nemochonk_blueprint_descriptor(1, 4096).unwrap();
        let mut nc: BlueprintEngine<(usize, usize)> =
            BlueprintEngine::new(nc_desc, 72 * 1024 * 1024 * 1024, 16).unwrap();
        assert_eq!(nc.layers.len(), 40);
        nc.reset_slot(0).unwrap();

        // Negative control 1: VRAM overbudget rejected by Lean IR
        let mg_over = muse_glimmer_blueprint_descriptor(1, 4096, true).unwrap();
        assert!(BlueprintEngine::<usize>::new(mg_over, 1024, 4).is_err());

        // Negative control 2: Layer declared dimension mismatch rejected by Lean IR
        let mut bad_dim = dory2_blueprint_descriptor(1, 1024).unwrap();
        bad_dim.layers[0].hidden_dim = 1024;
        assert!(BlueprintEngine::<usize>::new(bad_dim, 16 * 1024 * 1024 * 1024, 4).is_err());

        // Issue `#1570` Drift-Audit negative control: layer declares 2048, but GDN mixer has 2560
        let mut bad_mixer = qwen4_blueprint_descriptor(1, 4096, true).unwrap();
        bad_mixer.layers[0].mixer =
            MixerBlock::Gdn(GdnBlock::new(GdnBlockSpec::qwen38(), 1).unwrap());
        assert!(
            BlueprintEngine::<usize>::new(bad_mixer, 32 << 30, 16).is_err(),
            "#1570: BlueprintEngine must reject a 2560-dim GDN mixer inside a 2048-dim Qwen4 layer"
        );

        // Issue `#1570` control: layer hidden_dim mutated to 2560 while model is 2048
        let mut bad_layer_decl = qwen4_blueprint_descriptor(1, 4096, true).unwrap();
        bad_layer_decl.layers[0].hidden_dim = 2560;
        assert!(BlueprintEngine::<usize>::new(bad_layer_decl, 32 << 30, 16).is_err());

        // Issue `#1570` control: PLE memory block dim mismatch rejected
        let mut bad_ple = qwen4_blueprint_descriptor(1, 4096, true).unwrap();
        bad_ple.layers[0].memory =
            MemoryBlock::PleEngram(PleEngramBlock::new(PleEngramSpec::qwen38(), 1).unwrap());
        assert!(BlueprintEngine::<usize>::new(bad_ple, 32 << 30, 16).is_err());

        // Issue `#1570` control: drafter dim mismatch rejected
        let mut bad_draft = qwen4_blueprint_descriptor(1, 4096, true).unwrap();
        bad_draft.drafter = Some(SpecBlock::Mtp(
            MtpBlock::new(MtpBlockSpec::qwen38_mtp(), 1).unwrap(),
        ));
        assert!(BlueprintEngine::<usize>::new(bad_draft, 32 << 30, 16).is_err());
    }

    /// Issue `#1571` Drift-Audit: exact 0-byte Lean == Rust `per_slot_state_bytes` parity
    /// across ALL 6 canonical blueprints at `(max_slots=1, max_ctx=4096)`, plus exact-budget
    /// admission and 1-byte-under-budget rejection.
    #[test]
    fn red_green_1571_all_six_blueprints_match_lean_state_bytes_and_exact_budget_boundary() {
        let cases: [(&str, BlueprintDescriptor, usize); 6] = [
            (
                "muse-glimmer",
                muse_glimmer_blueprint_descriptor(1, 4096, true).unwrap(),
                BLUEPRINT_MG_PER_SLOT_STATE_BYTES_4096_1571_SSOT,
            ),
            (
                "dory2",
                dory2_blueprint_descriptor(1, 4096).unwrap(),
                BLUEPRINT_DORY2_PER_SLOT_STATE_BYTES_4096_1571_SSOT,
            ),
            (
                "qwen4",
                qwen4_blueprint_descriptor(1, 4096, true).unwrap(),
                BLUEPRINT_Q4_PER_SLOT_STATE_BYTES_4096_1571_SSOT,
            ),
            (
                "qwen38",
                qwen38_blueprint_descriptor(1, 4096).unwrap(),
                BLUEPRINT_Q38_PER_SLOT_STATE_BYTES_4096_1571_SSOT,
            ),
            (
                "inkling2",
                inkling2_blueprint_descriptor(1, 4096, true).unwrap(),
                BLUEPRINT_INK2_PER_SLOT_STATE_BYTES_4096_1571_SSOT,
            ),
            (
                "mistral-5-nano",
                nemochonk_blueprint_descriptor(1, 4096).unwrap(),
                BLUEPRINT_NC_PER_SLOT_STATE_BYTES_4096_1571_SSOT,
            ),
        ];

        // Explicit `#1571` Qwen3.8 witness: 207,224,832 B per slot at max_ctx=4096.
        assert_eq!(
            BLUEPRINT_Q38_PER_SLOT_STATE_BYTES_4096_1571_SSOT,
            207_224_832
        );

        for (name, desc, expected_per_slot) in cases {
            let exact_budget = desc.total_weight_bytes + expected_per_slot;
            let eng = BlueprintEngine::<usize>::new(desc, exact_budget, 16)
                .unwrap_or_else(|e| panic!("{name}: exact budget {exact_budget} should pass: {e}"));
            assert_eq!(
                eng.per_slot_state_bytes(),
                expected_per_slot,
                "{name}: Rust per_slot_state_bytes drifted from Lean SSOT"
            );

            // Re-build descriptor to verify 1-byte-short budget fails closed.
            let desc_short = match name {
                "muse-glimmer" => muse_glimmer_blueprint_descriptor(1, 4096, true).unwrap(),
                "dory2" => dory2_blueprint_descriptor(1, 4096).unwrap(),
                "qwen4" => qwen4_blueprint_descriptor(1, 4096, true).unwrap(),
                "qwen38" => qwen38_blueprint_descriptor(1, 4096).unwrap(),
                "inkling2" => inkling2_blueprint_descriptor(1, 4096, true).unwrap(),
                "mistral-5-nano" => nemochonk_blueprint_descriptor(1, 4096).unwrap(),
                _ => unreachable!(),
            };
            assert!(
                BlueprintEngine::<usize>::new(desc_short, exact_budget - 1, 16).is_err(),
                "{name}: budget - 1 byte ({}) must fail closed",
                exact_budget - 1
            );
        }
    }
}
