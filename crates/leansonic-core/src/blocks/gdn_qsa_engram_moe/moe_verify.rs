//! Qwen3.8 GPU kernel launch helpers, MoE verification, and MTP view.

use super::*;

impl Qwen38GpuEngine {
    pub(crate) fn launch_kern_3d(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32, u32),
        block_x: u32,
        params: &mut [*mut c_void],
        label: &str,
    ) -> Result<(), String> {
        self.launch_kern_3d_smem(stream, func, grid, block_x, 0, params, label)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_kern_3d_smem(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32, u32),
        block_x: u32,
        smem_bytes: u32,
        params: &mut [*mut c_void],
        label: &str,
    ) -> Result<(), String> {
        debug_assert!(
            crate::generated_low_ir::q38_grid_yz_checked_ir(grid.1 as u64)
                && crate::generated_low_ir::q38_grid_yz_checked_ir(grid.2 as u64),
            "grid.y/grid.z out of Blackwell [1..=65535] envelope: {:?}",
            grid
        );
        if self.pdl {
            if let Some(launch_ex) = self.ctx.api.cuLaunchKernelEx {
                let mut attr = CUlaunchAttribute::programmatic_stream_serialization();
                let cfg = CUlaunchConfig {
                    gridDimX: grid.0,
                    gridDimY: grid.1,
                    gridDimZ: grid.2,
                    blockDimX: block_x,
                    blockDimY: 1,
                    blockDimZ: 1,
                    sharedMemBytes: smem_bytes,
                    _pad0: 0,
                    hStream: stream,
                    attrs: &mut attr,
                    numAttrs: 1,
                    _pad1: 0,
                };
                return unsafe {
                    check_cu(
                        launch_ex(&cfg, func, params.as_mut_ptr(), core::ptr::null_mut()),
                        label,
                    )
                };
            }
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block_x,
                    1,
                    1,
                    smem_bytes,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                label,
            )
        }
    }

    pub(crate) fn ensure_flist_scratch_ptrs(&self, b_count: usize) -> Result<[u64; 10], String> {
        let mut cell = self.flist_scratch.borrow_mut();
        if cell.is_none() {
            *cell = Some(FlistQ38Scratch::alloc(&self.ctx, b_count)?);
        } else if let Some(sc) = cell.as_mut() {
            sc.ensure_wide(b_count)?;
        }
        let sc = cell.as_ref().unwrap();
        if b_count <= Q38_MAX_VERIFY_BATCH {
            Ok([
                sc.d_x_q.ptr,
                sc.d_x_sc.ptr,
                sc.d_gu_out.ptr,
                sc.d_act_q.ptr,
                sc.d_act_sc.ptr,
                sc.d_down_out.ptr,
                sc.d_sh_gu_b1.ptr,
                sc.d_sh_act_b1.ptr,
                0,
                0,
            ])
        } else {
            let w = sc.wide.as_ref().expect("wide FLIST scratch allocated");
            Ok([
                w.d_x_q.ptr,
                w.d_x_sc.ptr,
                w.d_gu_out.ptr,
                w.d_act_q.ptr,
                w.d_act_sc.ptr,
                w.d_down_out.ptr,
                sc.d_sh_gu_b1.ptr,
                sc.d_sh_act_b1.ptr,
                w.d_w_i8.as_ref().map_or(0, |b| b.ptr),
                w.d_sh_i32.as_ref().map_or(0, |b| b.ptr),
            ])
        }
    }

    pub(crate) fn flist_aux_handles(&self) -> (CUstream, CUevent, CUevent) {
        let cell = self.flist_scratch.borrow();
        let sc = cell.as_ref().expect("flist_scratch initialized");
        (sc.aux_stream, sc.ev_fork, sc.ev_join)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_flist_moe_b1(
        &self,
        stream: CUstream,
        layer: &Qwen38LayerGpu,
        w13: &FlistExpertMatrixGpu,
        w2: &FlistExpertMatrixGpu,
        mut mx: CUdeviceptr,
        mut sids: CUdeviceptr,
        mut swts: CUdeviceptr,
        mut mout: CUdeviceptr,
        active_lora: Option<&crate::loop_adapter::q38::LoopLayerLorasGpu>,
    ) -> Result<(), String> {
        let f = self
            .flist_fns
            .ok_or("FLIST kernels not loaded for Qwen3.8")?;
        let mut lut_p = self.d_flist_lut.as_ref().ok_or("FLIST LUT not loaded")?.ptr;
        let [mut x_q, mut x_sc, mut gu_out, mut act_q, mut act_sc, mut down_out, mut sh_gu, mut sh_act, _, _] =
            self.ensure_flist_scratch_ptrs(1)?;
        let (aux_stream, ev_fork, ev_join) = self.flist_aux_handles();

        // 1. Fork Shared Expert (`sh_gu_gate` -> `sh_swiglu` -> `sh_down`) onto `aux_stream`
        //    in parallel with Routed FLIST MoE (`fwht` -> `w13` -> `swiglu_fwht` -> `w2`).
        //    100% 0-ULP bit-exact and CUDA Graph capturable (parallel DAG branch).
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(ev_fork, stream),
                "cuEventRecord(flist_fork)",
            )?;
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(aux_stream, ev_fork, 0),
                "cuStreamWaitEvent(flist_fork)",
            )?;
        }
        self.launch_dense_projection(aux_stream, &layer.sh_gu_gate, mx, sh_gu, 1)?;
        if let Some(loras) = active_lora {
            self.launch_loop_lora_add(
                aux_stream,
                &loras.sh_gate,
                mx,
                Q38_D as i32,
                sh_gu,
                1281,
                0,
                1,
                0,
                0,
                0,
            )?;
            self.launch_loop_lora_add(
                aux_stream,
                &loras.sh_up,
                mx,
                Q38_D as i32,
                sh_gu,
                1281,
                640,
                1,
                0,
                0,
                0,
            )?;
        }
        let mut p_sh = kargs![sh_gu, sh_act, swts];
        self.launch_kern(
            aux_stream,
            f.q38_sh_swiglu_f32,
            (3, 1),
            256,
            &mut p_sh,
            "flist_q38_sh_swiglu_f32",
        )?;
        self.launch_dense_projection(aux_stream, &layer.sh_down, sh_act, mout, 1)?;
        if let Some(loras) = active_lora {
            self.launch_loop_lora_add(
                aux_stream,
                &loras.sh_down,
                sh_act,
                Q38_MOE_FF as i32,
                mout,
                Q38_D as i32,
                0,
                1,
                0,
                0,
                0,
            )?;
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(ev_join, aux_stream),
                "cuEventRecord(flist_join)",
            )?;
        }

        // 2. FWHT-128 + INT8 quant on `mx [1, 2560]` (`n_groups = 20`)
        let mut ng20: i32 = 20;
        let mut p_fw = kargs![mx, ng20, x_q, x_sc];
        self.launch_kern(
            stream,
            f.fwht128_quant_i8,
            (20, 1),
            32,
            &mut p_fw,
            "flist_fwht128_quant_i8",
        )?;

        // 3. Routed w13 (`[512, 1280, 2560]`, `16` rows/CTA, `320` threads)
        let (mut w13_c, mut w13_o, mut w13_h, mut w13_sh, mut w13_sc) = (
            w13.codes.ptr,
            w13.offsets.ptr,
            w13.half_bpw.ptr,
            w13.shifts.ptr,
            w13.scales.ptr,
        );
        let (mut r1280, mut tk10, mut zero_i, mut one_i) = (1280i32, 10i32, 0i32, 1i32);
        let mut ng20_w13: i32 = if w13.u8_group_scales { -20 } else { 20 };
        let mut p_w13 = kargs![
            w13_c, w13_o, w13_h, w13_sh, w13_sc, lut_p, sids, x_q, x_sc, r1280, ng20_w13, tk10,
            zero_i, gu_out
        ];
        self.launch_kern_3d(
            stream,
            f.q38_moe_gemv_i8_dp4a,
            (80, 10, 1),
            320,
            &mut p_w13,
            "flist_q38_moe_gemv_w13",
        )?;

        // 4. Fused split-half SiLU(gate)*up + FWHT-128 + INT8 quant (`n_groups = 5`)
        let mut ng5: i32 = 5;
        let mut p_act = kargs![gu_out, ng5, tk10, act_q, act_sc];
        self.launch_kern_3d(
            stream,
            f.q38_swiglu_fwht128_quant_i8,
            (5, 10, 1),
            32,
            &mut p_act,
            "flist_q38_swiglu_fwht128_quant_i8",
        )?;

        // 5. Routed w2 (`[512, 2560, 640]`, `64` rows/CTA, `320` threads)
        let (mut w2_c, mut w2_o, mut w2_h, mut w2_sh, mut w2_sc) = (
            w2.codes.ptr,
            w2.offsets.ptr,
            w2.half_bpw.ptr,
            w2.shifts.ptr,
            w2.scales.ptr,
        );
        let mut r2560: i32 = 2560;
        let mut ng5_w2: i32 = if w2.u8_group_scales { -5 } else { 5 };
        let mut p_w2 = kargs![
            w2_c, w2_o, w2_h, w2_sh, w2_sc, lut_p, sids, act_q, act_sc, r2560, ng5_w2, tk10, one_i,
            down_out
        ];
        self.launch_kern_3d(
            stream,
            f.q38_moe_gemv_i8_dp4a,
            (40, 10, 1),
            320,
            &mut p_w2,
            "flist_q38_moe_gemv_w2",
        )?;

        // 6. Join Shared Expert branch, then weighted combine:
        //    `mout = mout * swts[10] + sum_{k=0..9} swts[k] * down_out[k]`
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(stream, ev_join, 0),
                "cuStreamWaitEvent(flist_join)",
            )?;
        }
        let mut p_cmb = kargs![down_out, swts, r2560, mout];
        self.launch_kern(
            stream,
            f.q38_moe_weighted_add,
            (3, 1),
            256,
            &mut p_cmb,
            "flist_q38_moe_weighted_add",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_flist_moe_batch_mode(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        layer: &Qwen38LayerGpu,
        w13: &FlistExpertMatrixGpu,
        w2: &FlistExpertMatrixGpu,
        mut mx: CUdeviceptr,
        mut sids: CUdeviceptr,
        mut swts: CUdeviceptr,
        mut mout: CUdeviceptr,
        b_count: usize,
        active_lora: Option<&crate::loop_adapter::q38::LoopLayerLorasGpu>,
        exact_0ulp: bool,
    ) -> Result<(), String> {
        let f = self
            .flist_fns
            .ok_or("FLIST kernels not loaded for Qwen3.8")?;
        let mut lut_p = self.d_flist_lut.as_ref().ok_or("FLIST LUT not loaded")?.ptr;
        let [mut x_q, mut x_sc, mut gu_out, mut act_q, mut act_sc, mut down_out, mut sh_gu_b1, mut sh_act_b1, mut w_i8, mut sh_i32] =
            self.ensure_flist_scratch_ptrs(b_count)?;
        let b_u32 = b_count as u32;
        let mut bc = b_count as i32;

        // 1. Shared expert -> unweighted `mout [B, 2560]` + `swts[b, 10]`.
        // For `!bb.alias_wide` (`B <= Q38_MAX_BATCH = 64`) or `B <= Q38_MAX_VERIFY_BATCH`,
        // fork onto `sh_stream` using `d_sh_gu_b1`/`d_sh_act_b1` (`[64, ...]`) so non-wide
        // `33..=64`-row chunks never touch wide-only `bb.packed_mixed_ptr` (`0-ULP`).
        let use_unaliased_sh = !bb.alias_wide || b_count <= Q38_MAX_VERIFY_BATCH;
        let sh_fork_handles = if use_unaliased_sh {
            self.flist_scratch
                .borrow()
                .as_ref()
                .map(|sc| (sc.aux_stream, sc.ev_fork, sc.ev_join))
        } else {
            None
        };
        if use_unaliased_sh {
            let sh_stream = if let Some((sh_s, fork_ev, _)) = sh_fork_handles {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(fork_ev, stream),
                        "cuEventRecord(flist_sh_batch_fork)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(sh_s, fork_ev, 0),
                        "cuStreamWaitEvent(flist_sh_batch_fork)",
                    )?;
                }
                sh_s
            } else {
                stream
            };
            if exact_0ulp {
                self.launch_dense_projection_0ulp_1713(
                    sh_stream,
                    &layer.sh_gu_gate,
                    mx,
                    sh_gu_b1,
                    b_count,
                )?;
            } else {
                self.launch_dense_projection(sh_stream, &layer.sh_gu_gate, mx, sh_gu_b1, b_count)?;
            }
            if let Some(loras) = active_lora {
                self.launch_loop_lora_add(
                    sh_stream,
                    &loras.sh_gate,
                    mx,
                    Q38_D as i32,
                    sh_gu_b1,
                    1281,
                    0,
                    b_count,
                    0,
                    0,
                    0,
                )?;
                self.launch_loop_lora_add(
                    sh_stream,
                    &loras.sh_up,
                    mx,
                    Q38_D as i32,
                    sh_gu_b1,
                    1281,
                    640,
                    b_count,
                    0,
                    0,
                    0,
                )?;
            }
            let mut p_sh = kargs![sh_gu_b1, sh_act_b1, swts];
            self.launch_kern(
                sh_stream,
                f.q38_sh_swiglu_f32,
                (3, b_u32),
                256,
                &mut p_sh,
                "flist_q38_sh_swiglu_f32",
            )?;
            if exact_0ulp {
                self.launch_dense_projection_0ulp_1713(
                    sh_stream,
                    &layer.sh_down,
                    sh_act_b1,
                    mout,
                    b_count,
                )?;
            } else {
                self.launch_dense_projection(sh_stream, &layer.sh_down, sh_act_b1, mout, b_count)?;
            }
            if let Some(loras) = active_lora {
                self.launch_loop_lora_add(
                    sh_stream,
                    &loras.sh_down,
                    sh_act_b1,
                    Q38_MOE_FF as i32,
                    mout,
                    Q38_D as i32,
                    0,
                    b_count,
                    0,
                    0,
                    0,
                )?;
            }
            if let Some((sh_s, _, join_ev)) = sh_fork_handles {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(join_ev, sh_s),
                        "cuEventRecord(flist_sh_batch_join)",
                    )?;
                }
            }
        } else {
            let (sh_gu_w, sh_gu_sc, sh_gu_bi) = layer.sh_gu_gate.planes();
            let (sh_dw, sh_dsc, sh_dbi) = layer.sh_down.planes();
            let gk = self
                .fns
                .gdn_wy
                .as_ref()
                .ok_or("FLIST prefill requires GDN/WY module for shared expert")?;
            let xp_mixed = if b_count >= prefill::WEIGHT_TILE_MIN_ROWS && bb.has_packed_mixed() {
                bb.packed_mixed_ptr(b_count)
            } else {
                self.pack_prefill_input_to(
                    stream,
                    mx,
                    bb.packed_mixed_ptr(b_count),
                    b_count * Q38_D,
                    0,
                    0,
                )?
            };
            let mut sh_gu_out = bb.sh_gu_out_ptr(b_count);
            if b_count >= prefill::I8_TILE_MIN_ROWS {
                let x_sh_q = self.quant_prefill_i8_to(
                    stream,
                    0,
                    xp_mixed,
                    b_count,
                    Q38_D,
                    (b_count + 3) & !3,
                    bb.sh_act_fp16_ptr(),
                )?;
                self.project_packed_i8(
                    stream,
                    bb,
                    (sh_gu_w, sh_gu_sc, sh_gu_bi),
                    x_sh_q,
                    sh_gu_out,
                    (2 * Q38_MOE_FF + 1, Q38_D, b_count),
                )?;
            } else {
                self.project_packed(
                    stream,
                    bb,
                    (sh_gu_w, sh_gu_sc, sh_gu_bi),
                    xp_mixed,
                    sh_gu_out,
                    (2 * Q38_MOE_FF + 1, Q38_D, b_count),
                    false,
                )?;
            }
            if let Some(loras) = active_lora {
                self.launch_loop_lora_add(
                    stream,
                    &loras.sh_gate,
                    mx,
                    Q38_D as i32,
                    sh_gu_out,
                    1281,
                    0,
                    b_count,
                    0,
                    0,
                    0,
                )?;
                self.launch_loop_lora_add(
                    stream,
                    &loras.sh_up,
                    mx,
                    Q38_D as i32,
                    sh_gu_out,
                    1281,
                    640,
                    b_count,
                    0,
                    0,
                    0,
                )?;
            }
            let mut sh_act_fp16 = bb.sh_act_fp16_ptr();
            let mut p_sh_sw = kargs![sh_gu_out, bc, sh_act_fp16, swts];
            self.launch_kern(
                stream,
                gk.moe_sh_swiglu_pack,
                ((b_u32 * 320).div_ceil(256), 1),
                256,
                &mut p_sh_sw,
                "q38_moe_sh_swiglu_pack",
            )?;
            let sh_act_wide_f32 = if active_lora.is_some() {
                let mut dst = self.loop_adapter.as_ref().unwrap().d_sh_gu_z24.ptr;
                let mut p_sh_f32 = kargs![sh_gu_out, dst, swts];
                self.launch_kern(
                    stream,
                    f.q38_sh_swiglu_f32,
                    (3, b_u32),
                    256,
                    &mut p_sh_f32,
                    "flist_q38_sh_swiglu_f32_wide",
                )?;
                dst
            } else {
                0
            };
            if b_count >= prefill::I8_TILE_MIN_ROWS {
                let sh_i8_pair = self.quant_prefill_i8_to(
                    stream,
                    0,
                    sh_act_fp16,
                    b_count,
                    Q38_MOE_FF,
                    (b_count + 3) & !3,
                    bb.work_base_ptr(),
                )?;
                self.project_packed_i8(
                    stream,
                    bb,
                    (sh_dw, sh_dsc, sh_dbi),
                    sh_i8_pair,
                    mout,
                    (Q38_D, Q38_MOE_FF, b_count),
                )?;
            } else {
                self.project_packed(
                    stream,
                    bb,
                    (sh_dw, sh_dsc, sh_dbi),
                    sh_act_fp16,
                    mout,
                    (Q38_D, Q38_MOE_FF, b_count),
                    false,
                )?;
            }
            if let Some(loras) = active_lora {
                self.launch_loop_lora_add(
                    stream,
                    &loras.sh_down,
                    sh_act_wide_f32,
                    Q38_MOE_FF as i32,
                    mout,
                    Q38_D as i32,
                    0,
                    b_count,
                    0,
                    0,
                    0,
                )?;
            }
        }

        // 2. FWHT-128 + INT8 quant on `mx [B, 2560]` (`n_groups = 20`)
        let mut ng20: i32 = 20;
        let mut p_fw = kargs![mx, ng20, x_q, x_sc];
        self.launch_kern(
            stream,
            f.fwht128_quant_i8,
            (20, b_u32),
            32,
            &mut p_fw,
            "flist_fwht128_quant_i8",
        )?;

        // 3. Routed experts via Blackwell `INT8` Tensor Cores:
        //    - `B <= Q38_MAX_VERIFY_BATCH` (`Spec = 8`, `B <= 9`): `M16 × N128 × K128` Verify TC
        //    - `B >  Q38_MAX_VERIFY_BATCH` (`16K` Prefill):        `M64 × N128 × K128` Grouped TC
        let (mut w13_c, mut w13_o, mut w13_h, mut w13_sh, mut w13_sc) = (
            w13.codes.ptr,
            w13.offsets.ptr,
            w13.half_bpw.ptr,
            w13.shifts.ptr,
            w13.scales.ptr,
        );
        let (mut w2_c, mut w2_o, mut w2_h, mut w2_sh, mut w2_sc) = (
            w2.codes.ptr,
            w2.offsets.ptr,
            w2.half_bpw.ptr,
            w2.shifts.ptr,
            w2.scales.ptr,
        );
        let (mut r1280, mut r2560, mut ng5, mut tk10, mut zero_i, mut one_i) =
            (1280i32, 2560i32, 5i32, 10i32, 0i32, 1i32);
        let mut ng20_w13: i32 = if w13.u8_group_scales { -20 } else { 20 };
        let mut ng5_w2: i32 = if w2.u8_group_scales { -5 } else { 5 };
        let (mut eoff, mut epairs) = (bb.d_b_exp_offsets.ptr, bb.d_b_exp_pairs.ptr);

        let gemv_max_b: usize = self.hot_env.flist_gemv_max_b;
        if b_count <= gemv_max_b {
            let mut p_w13 = kargs![
                w13_c, w13_o, w13_h, w13_sh, w13_sc, lut_p, sids, x_q, x_sc, r1280, ng20_w13, tk10,
                zero_i, gu_out
            ];
            self.launch_kern_3d(
                stream,
                f.q38_moe_gemv_i8_dp4a,
                (80, 10, b_u32),
                320,
                &mut p_w13,
                "flist_q38_moe_gemv_w13",
            )?;

            let mut p_act = kargs![gu_out, ng5, tk10, act_q, act_sc];
            self.launch_kern_3d(
                stream,
                f.q38_swiglu_fwht128_quant_i8,
                (5, 10, b_u32),
                32,
                &mut p_act,
                "flist_q38_swiglu_fwht128_quant_i8",
            )?;

            let mut p_w2 = kargs![
                w2_c, w2_o, w2_h, w2_sh, w2_sc, lut_p, sids, act_q, act_sc, r2560, ng5_w2, tk10,
                one_i, down_out
            ];
            self.launch_kern_3d(
                stream,
                f.q38_moe_gemv_i8_dp4a,
                (40, 10, b_u32),
                320,
                &mut p_w2,
                "flist_q38_moe_gemv_w2",
            )?;
        } else if b_count <= Q38_MAX_VERIFY_BATCH {
            let gk = self
                .fns
                .gdn_wy
                .as_ref()
                .ok_or("FLIST verify requires GDN/WY module for active expert plan")?;
            let mut eact = bb.active_experts_ptr();
            let mut p_plan = kargs![sids, bc, eoff, epairs, eact];
            self.launch_kern(
                stream,
                gk.moe_build_active_b8,
                (1, 1),
                512,
                &mut p_plan,
                "q38_moe_build_active_b8",
            )?;
            let grid_act_y = 10 * b_u32 + 1;
            let mut p_w13 = kargs![
                w13_c, w13_o, w13_h, w13_sh, w13_sc, lut_p, x_q, x_sc, eoff, epairs, eact, zero_i,
                r1280, ng20_w13, gu_out
            ];
            self.launch_kern(
                stream,
                f.q38_moe_verify_dp4a_csr,
                (80, grid_act_y),
                320,
                &mut p_w13,
                "flist_q38_moe_verify_dp4a_csr_w13",
            )?;

            let mut p_act = kargs![gu_out, ng5, tk10, act_q, act_sc];
            self.launch_kern_3d(
                stream,
                f.q38_swiglu_fwht128_quant_i8,
                (5, 10, b_u32),
                32,
                &mut p_act,
                "flist_q38_swiglu_fwht128_quant_i8",
            )?;

            let mut p_w2 = kargs![
                w2_c, w2_o, w2_h, w2_sh, w2_sc, lut_p, act_q, act_sc, eoff, epairs, eact, one_i,
                r2560, ng5_w2, down_out
            ];
            self.launch_kern(
                stream,
                f.q38_moe_verify_dp4a_csr,
                (40, grid_act_y),
                320,
                &mut p_w2,
                "flist_q38_moe_verify_dp4a_csr_w2",
            )?;
        } else {
            let mut p_plan = kargs![sids, bc, eoff, epairs];
            self.launch_kern(
                stream,
                if bb.alias_wide || b_count > Q38_MAX_BATCH {
                    self.fns.wide_plan.unwrap()
                } else {
                    self.fns.moe_build_plan_b64
                },
                (1, 1),
                512,
                &mut p_plan,
                "q38_moe_build_plan",
            )?;
            // Below 768 tokens (~15 routed tokens/expert < 1 M-tile), on-the-fly
            // `flist_q38_moe_grouped_tc_i8` avoids unpacking all 512 experts to DRAM (#462).
            const FLIST_PREDECODE_MIN_B: usize =
                crate::generated_spec::Q38_FLIST_PREDECODE_MIN_B_SSOT;
            let flist_mode = crate::generated_low_ir::q38_flist_moe_dispatch_mode_ir(
                b_count as u64,
                FLIST_PREDECODE_MIN_B as u64,
                false,
            );
            if w_i8 != 0 && sh_i32 != 0 && flist_mode == 1 {
                let m_splits = self.hot_env.flist_msplits;
                let n_pairs = b_count * Q38_TOP_K;
                let mut np_i32 = n_pairs as i32;

                // Alias `sorted_x_q` (`[n_pairs, 2560]` B) + `sorted_x_sc` (`[n_pairs, 20]` f32)
                // inside dead `d_down_out` (`[n_pairs, 10240]` B, `0 B` extra VRAM)!
                let mut sx13_q = down_out;
                let mut sx13_sc = down_out + (((n_pairs * Q38_D) + 127) & !127) as u64;
                let mut p_g13 =
                    kargs![x_q, x_sc, epairs, np_i32, zero_i, ng20_w13, sx13_q, sx13_sc];
                self.launch_kern_3d(
                    stream,
                    f.q38_gather_sorted_x_i8,
                    (n_pairs.div_ceil(4) as u32, 1, 1),
                    128,
                    &mut p_g13,
                    "flist_q38_gather_sorted_x_w13",
                )?;
                let mut p_u13 =
                    kargs![w13_c, w13_o, w13_h, w13_sh, lut_p, eoff, r1280, ng20_w13, w_i8, sh_i32];
                self.launch_kern_3d(
                    stream,
                    f.q38_unpack_active_i8,
                    (200, 512, 1),
                    128,
                    &mut p_u13,
                    "flist_q38_unpack_active_w13",
                )?;
                let mut p_tc13 = kargs![
                    w_i8, sh_i32, w13_sc, sx13_q, sx13_sc, eoff, epairs, r1280, ng20_w13, gu_out
                ];
                self.launch_kern_3d_smem(
                    stream,
                    f.q38_predecoded_grouped_tc_i8,
                    (10 * m_splits, 512, 1),
                    512,
                    76_288,
                    &mut p_tc13,
                    "flist_q38_predecoded_grouped_tc_w13",
                )?;

                let mut p_act = kargs![gu_out, ng5, tk10, act_q, act_sc];
                self.launch_kern_3d(
                    stream,
                    f.q38_swiglu_fwht128_quant_i8,
                    (5, 10, b_u32),
                    32,
                    &mut p_act,
                    "flist_q38_swiglu_fwht128_quant_i8",
                )?;

                // Alias `sorted_act_q` (`[n_pairs, 640]` B) + `sorted_act_sc` (`[n_pairs, 5]` f32)
                // inside dead `d_gu_out` (`[n_pairs, 5120]` B, `0 B` extra VRAM)!
                let mut sx2_q = gu_out;
                let mut sx2_sc = gu_out + (((n_pairs * Q38_MOE_FF) + 127) & !127) as u64;
                let mut p_g2 = kargs![act_q, act_sc, epairs, np_i32, one_i, ng5_w2, sx2_q, sx2_sc];
                self.launch_kern_3d(
                    stream,
                    f.q38_gather_sorted_x_i8,
                    (n_pairs.div_ceil(4) as u32, 1, 1),
                    128,
                    &mut p_g2,
                    "flist_q38_gather_sorted_x_w2",
                )?;
                let mut p_u2 =
                    kargs![w2_c, w2_o, w2_h, w2_sh, lut_p, eoff, r2560, ng5_w2, w_i8, sh_i32];
                self.launch_kern_3d(
                    stream,
                    f.q38_unpack_active_i8,
                    (100, 512, 1),
                    128,
                    &mut p_u2,
                    "flist_q38_unpack_active_w2",
                )?;
                let mut p_tc2 = kargs![
                    w_i8, sh_i32, w2_sc, sx2_q, sx2_sc, eoff, epairs, r2560, ng5_w2, down_out
                ];
                self.launch_kern_3d_smem(
                    stream,
                    f.q38_predecoded_grouped_tc_i8,
                    (20 * m_splits, 512, 1),
                    512,
                    76_288,
                    &mut p_tc2,
                    "flist_q38_predecoded_grouped_tc_w2",
                )?;
            } else {
                let m_splits = b_u32.div_ceil(1024).clamp(1, 8);
                let mut p_w13 = kargs![
                    w13_c, w13_o, w13_h, w13_sh, w13_sc, lut_p, x_q, x_sc, eoff, epairs, zero_i,
                    r1280, ng20_w13, gu_out
                ];
                self.launch_kern_3d(
                    stream,
                    f.q38_moe_grouped_tc_i8,
                    (20, 512, m_splits),
                    256,
                    &mut p_w13,
                    "flist_q38_moe_grouped_tc_w13",
                )?;

                let mut p_act = kargs![gu_out, ng5, tk10, act_q, act_sc];
                self.launch_kern_3d(
                    stream,
                    f.q38_swiglu_fwht128_quant_i8,
                    (5, 10, b_u32),
                    32,
                    &mut p_act,
                    "flist_q38_swiglu_fwht128_quant_i8",
                )?;

                let mut p_w2 = kargs![
                    w2_c, w2_o, w2_h, w2_sh, w2_sc, lut_p, act_q, act_sc, eoff, epairs, one_i,
                    r2560, ng5_w2, down_out
                ];
                self.launch_kern_3d(
                    stream,
                    f.q38_moe_grouped_tc_i8,
                    (40, 512, m_splits),
                    256,
                    &mut p_w2,
                    "flist_q38_moe_grouped_tc_w2",
                )?;
            }
        }

        // Join parallel Shared Expert stream before `flist_q38_moe_weighted_add` reads `mout` & `swts[b, 10]`.
        if let Some((_, _, join_ev)) = sh_fork_handles {
            unsafe {
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(stream, join_ev, 0),
                    "cuStreamWaitEvent(flist_sh_batch_join)",
                )?;
            }
        }

        // 4. Weighted combine: `mout = mout * swts[b, 10] + sum_{k=0..9} swts[b, k] * down_out[b, k]`
        let mut p_cmb = kargs![down_out, swts, r2560, mout];
        self.launch_kern(
            stream,
            f.q38_moe_weighted_add,
            (3, b_u32),
            256,
            &mut p_cmb,
            "flist_q38_moe_weighted_add",
        )
    }

    pub(crate) fn forward_batch_chunk(
        &mut self,
        tokens: &[u32],
        mode: BatchLogitMode,
    ) -> Result<Vec<u32>, String> {
        let b_count = tokens.len();
        let wide = mode != BatchLogitMode::AllVerifyLogits && self.uses_wide_workspace(b_count);
        if b_count > Q38_MAX_BATCH && (!wide || mode == BatchLogitMode::AllVerifyLogits) {
            return Err("invalid wide prompt extent".into());
        }
        assert!(b_count > 0);
        let pos0 = self.host_pos;
        let stream = self.ctx.compute_stream;
        let mut tails = [(Q38_PLE_EOS_ID, Q38_PLE_EOS_ID); Q38_MAX_VERIFY_BATCH];

        if self.engram_gpu.is_some() {
            let seq = self.engram_gpu.as_ref().unwrap().batch_seq;
            if seq > 0 && seq.is_multiple_of(PLE_BATCH_RING_SLOTS) {
                self.ctx.sync_compute()?;
            }
            let slot = seq % PLE_BATCH_RING_SLOTS;
            let tri_host_base = unsafe {
                self.engram_gpu
                    .as_ref()
                    .unwrap()
                    .batch_trigram_ring
                    .host_ptr
                    .add(slot * prefill::MAX_PROMPT_ROWS * 16)
            };
            let tok_host_base = unsafe {
                self.engram_gpu
                    .as_ref()
                    .unwrap()
                    .batch_tok_ring
                    .host_ptr
                    .add(slot * prefill::MAX_PROMPT_ROWS * 4)
            };
            for (idx, &tok) in tokens.iter().enumerate() {
                let (s0, s1, s2) = self.advance_ple_trigram(tok);
                if idx < Q38_MAX_VERIFY_BATCH {
                    tails[idx] = (self.ple_prev2, self.ple_prev1);
                }
                let tri_i32 = [tok as i32, s0 as i32, s1 as i32, s2 as i32];
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        tri_i32.as_ptr().cast::<u8>(),
                        tri_host_base.add(idx * 16),
                        16,
                    );
                    core::ptr::copy_nonoverlapping(
                        (tok as i32).to_le_bytes().as_ptr(),
                        tok_host_base.add(idx * 4),
                        4,
                    );
                }
            }
            let d_b_tri_ptr = self.engram_gpu.as_ref().unwrap().d_b_trigrams.ptr;
            self.engram_gpu.as_mut().unwrap().batch_seq = seq + 1;
            self.ensure_loop_scratch(b_count)?;
            let bb = self.prefill_batch_buffers(wide);
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_b_tri_ptr,
                        tri_host_base.cast(),
                        b_count * 16,
                        stream,
                    ),
                    "HtoD(d_b_trigrams)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        bb.d_b_tokens.ptr,
                        tok_host_base.cast(),
                        b_count * 4,
                        stream,
                    ),
                    "HtoD(d_b_tokens)",
                )?;
            }
        } else {
            // Mapped/resident fallback stages decoded rows in pinned host memory.
            self.ctx.sync_compute()?;
            let (embedding_host, token_host, token_stride) = if wide {
                let (emb, tok) = self
                    .wide_prefill
                    .as_ref()
                    .unwrap()
                    .host_staging
                    .as_ref()
                    .expect("host Engram staging");
                (emb.host_ptr, tok.host_ptr, 4)
            } else {
                (
                    self.ple_stage_ring.host_ptr,
                    self.tok_stage_ring.host_ptr,
                    16,
                )
            };
            for (idx, &tok) in tokens.iter().enumerate() {
                let _ = self.decode_ple_at(tok, unsafe { embedding_host.add(idx * Q38_D * 4) })?;
                if idx < Q38_MAX_VERIFY_BATCH {
                    tails[idx] = (self.ple_prev2, self.ple_prev1);
                }
                let tok_ptr = unsafe { token_host.add(idx * token_stride) };
                unsafe {
                    core::ptr::copy_nonoverlapping((tok as i32).to_le_bytes().as_ptr(), tok_ptr, 4);
                }
            }
            self.ensure_loop_scratch(b_count)?;
            let bb = self.prefill_batch_buffers(wide);
            unsafe {
                if bb.d_b_ple_emb.byte_len > 0 {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            bb.d_b_ple_emb.ptr,
                            embedding_host.cast(),
                            b_count * Q38_D * 4,
                            stream,
                        ),
                        "HtoD(d_b_ple_emb)",
                    )?;
                }
                if wide {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            bb.d_b_tokens.ptr,
                            token_host.cast(),
                            b_count * 4,
                            stream,
                        ),
                        "HtoD(wide tokens)",
                    )?;
                } else {
                    for idx in 0..b_count {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                bb.d_b_tokens.ptr + (idx * 4) as u64,
                                token_host.add(idx * token_stride).cast(),
                                4,
                                stream,
                            ),
                            "HtoD(d_b_tokens fallback)",
                        )?;
                    }
                }
            }
        }

        if mode == BatchLogitMode::AllVerifyLogits {
            if let Some(ckpt) = self.verify_ckpt.as_mut() {
                ckpt.last_pos0 = pos0;
                ckpt.last_b_count = b_count;
                ckpt.ple_tails_after_row = tails;
            }
            if b_count <= Q38_MAX_VERIFY_BATCH {
                let vg = if self.ssm_parity == 0 {
                    self.verify_graphs[b_count].as_ref()
                } else {
                    self.verify_graphs_p1[b_count].as_ref()
                };
                if let Some(g) = vg {
                    g.replay()?;
                    self.ctx.sync_compute()?;
                    let bb = self.batch_bufs.as_ref().unwrap();
                    let mut raw_ids = vec![0i32; b_count];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoH_v2)(
                                raw_ids.as_mut_ptr().cast(),
                                bb.d_b_token_out.ptr,
                                b_count * 4,
                            ),
                            "DtoH(d_b_token_out)",
                        )?;
                    }
                    self.host_pos += b_count;
                    if let Some(ref bkv) = self.basin_kv {
                        bkv.borrow_mut().global_eff_pos += b_count;
                    }
                    return Ok(raw_ids.into_iter().map(|v| v as u32).collect());
                }
            }
        }

        self.ensure_loop_scratch(b_count)?;
        let bb = self.prefill_batch_buffers(wide);

        let ckpt_ref = if mode == BatchLogitMode::AllVerifyLogits {
            self.verify_ckpt.as_ref()
        } else {
            None
        };
        let early_stop_final_mlp = mode == BatchLogitMode::NoLogitsEarlyStop;
        self.enqueue_batch_48_layers(stream, bb, ckpt_ref, b_count, early_stop_final_mlp)?;

        let mut out_ids = Vec::new();
        match mode {
            BatchLogitMode::NoLogits | BatchLogitMode::NoLogitsEarlyStop => {
                let (mut pos_p, mut delta) = (self.d_pos.ptr, b_count as i32);
                let mut p_add = kargs![pos_p, delta];
                self.launch_kern(
                    stream,
                    self.fns.add_pos,
                    (1, 1),
                    1,
                    &mut p_add,
                    "q38_add_pos",
                )?;
            }
            BatchLogitMode::LastLogitOnly => {
                let last_hc_src = bb.d_b_hc.ptr + (((b_count - 1) * Q38_HC_D * 4) as u64);
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.d_hc.ptr,
                            last_hc_src,
                            Q38_HC_D * 4,
                            stream,
                        ),
                        "DtoD(last prefill d_hc)",
                    )?;
                }
                if b_count > 1 {
                    let (mut pos_p, mut delta) = (self.d_pos.ptr, (b_count - 1) as i32);
                    let mut p_add = kargs![pos_p, delta];
                    self.launch_kern(
                        stream,
                        self.fns.add_pos,
                        (1, 1),
                        1,
                        &mut p_add,
                        "q38_add_pos(last-1)",
                    )?;
                }
                self.launch_hc_pre(stream, &self.final_hc, false)?;
                if let Some(ch) = self.cert_head.as_ref().filter(|ch| ch.should_dispatch(1)) {
                    let (w_p, sc_p, bi_p) = self.lm_head.planes();
                    ch.enqueue_greedy(
                        &self.ctx,
                        stream,
                        self.pdl,
                        w_p,
                        sc_p,
                        bi_p,
                        self.d_mixed.ptr,
                        0,
                        1,
                        self.d_token_out.ptr,
                        self.d_pos.ptr,
                        1,
                    )?;
                    self.logits_dirty.set(true);
                } else {
                    self.launch_dense_projection(
                        stream,
                        &self.lm_head,
                        self.d_mixed.ptr,
                        self.d_logits.ptr,
                        1,
                    )?;
                    self.logits_dirty.set(false);
                    let (mut log_p, mut out_p, mut pos_p) =
                        (self.d_logits.ptr, self.d_token_out.ptr, self.d_pos.ptr);
                    let mut p_arg = kargs![log_p, out_p, pos_p];
                    self.launch_kern(
                        stream,
                        self.fns.argmax_fast,
                        (1, 1),
                        1024,
                        &mut p_arg,
                        "q38_argmax_fast",
                    )?;
                }
                self.ctx.sync_compute()?;
                let mut out_i32 = 0i32;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            (&mut out_i32 as *mut i32).cast(),
                            self.d_token_out.ptr,
                            4,
                        ),
                        "DtoH(token_out)",
                    )?;
                }
                out_ids.push(out_i32 as u32);
            }
            BatchLogitMode::AllVerifyLogits => {
                self.enqueue_verify_logits_tail(stream, bb, b_count)?;
                self.ctx.sync_compute()?;
                let mut raw_ids = vec![0i32; b_count];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            raw_ids.as_mut_ptr().cast(),
                            bb.d_b_token_out.ptr,
                            b_count * 4,
                        ),
                        "DtoH(d_b_token_out)",
                    )?;
                }
                out_ids = raw_ids.into_iter().map(|v| v as u32).collect();
            }
        }

        self.host_pos += b_count;
        if mode == BatchLogitMode::AllVerifyLogits {
            if let Some(ref bkv) = self.basin_kv {
                bkv.borrow_mut().global_eff_pos += b_count;
            }
        }
        Ok(out_ids)
    }

    pub(crate) fn enqueue_verify_logits_tail(
        &self,
        stream: CUstream,
        bb: &Qwen38BatchBuffers,
        b_count: usize,
    ) -> Result<(), String> {
        self.launch_hc_pre_batch(
            stream,
            &self.final_hc,
            bb,
            b_count,
            true,
            false,
            true,
            false,
        )?;
        if let Some(ch) = self
            .cert_head
            .as_ref()
            .filter(|ch| ch.should_dispatch_chunked_1709(b_count))
        {
            let (w_p, sc_p, bi_p) = self.lm_head.planes();
            let mut row0 = 0usize;
            while row0 < b_count {
                let chunk = crate::generated_low_ir::ink2_cert_head_chunk_rows_1709_ir(
                    b_count as u64,
                    row0 as u64,
                    ch.max_m() as u64,
                ) as usize;
                let pos_delta = if row0 + chunk == b_count {
                    b_count as i32
                } else {
                    0
                };
                ch.enqueue_greedy(
                    &self.ctx,
                    stream,
                    self.pdl,
                    w_p,
                    sc_p,
                    bi_p,
                    bb.mixed_ptr(b_count) + (row0 * Q38_D * 4) as u64,
                    0,
                    chunk,
                    bb.d_b_token_out.ptr + (row0 * 4) as u64,
                    self.d_pos.ptr,
                    pos_delta,
                )?;
                row0 += chunk;
            }
        } else {
            self.launch_dense_projection(
                stream,
                &self.lm_head,
                bb.mixed_ptr(b_count),
                bb.d_b_logits.ptr,
                b_count,
            )?;
            let (mut log_p, mut out_p, mut pos_p, mut bc) = (
                bb.d_b_logits.ptr,
                bb.d_b_token_out.ptr,
                self.d_pos.ptr,
                b_count as i32,
            );
            let mut p_arg = kargs![log_p, out_p, pos_p, bc];
            self.launch_kern(
                stream,
                self.fns.argmax_fast_batch,
                (b_count as u32, 1),
                1024,
                &mut p_arg,
                "q38_argmax_fast_batch",
            )?;
        }
        if self.basin_kv.is_some() {
            let (mut gpos_p, mut delta) = (self.d_global_pos.ptr, b_count as i32);
            let mut p_gadd = kargs![gpos_p, delta];
            self.launch_kern(
                stream,
                self.fns.add_pos,
                (1, 1),
                1,
                &mut p_gadd,
                "q38_add_pos",
            )?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn qsa_pos_ptr(&self) -> CUdeviceptr {
        if self.basin_kv.is_some() {
            self.d_global_pos.ptr
        } else {
            self.d_pos.ptr
        }
    }

    /// After `q38_qsa_prep_batch` during prefill:
    /// 1) Appends `[eff_pos .. eff_pos + s_len)` from GPU FP16 KV cache to Host RAM (`INT8`/`WHT-INT4`,
    ///    `rope_dim = 64`, `alpha = 0.25` Partial-RoPE `SphereIndex`).
    /// 2) Captures trailing `min(s_len, 32)` queries from `q_rot` (`[s_len, 24, 256]`).
    /// 3) Once `cur_pos_orig > W`, selects `Top-K` sparse blocks + `b + 1` 1-Hop and materializes
    ///    `[0 .. W)` (`Sinks + Sparse + Local`) into `k_cache` / `v_cache`, right before the
    ///    newly-written current chunk at `[W .. W + s_len)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn basin_kv_q38_after_prep(
        &self,
        stream: CUstream,
        layer_idx: usize,
        k_cache: &DeviceBuf,
        v_cache: &DeviceBuf,
        q_rot_ptr: CUdeviceptr,
        s_len: usize,
        cur_pos_orig: usize,
        eff_pos: usize,
    ) -> Result<(), String> {
        let Some(ref bkv) = self.basin_kv else {
            return Ok(());
        };
        let mut b = bkv.borrow_mut();
        let Some(qsa_idx) = b.qsa_slot_of_layer[layer_idx] else {
            return Ok(());
        };
        self.ctx.sync_compute()?;
        let row_elems = Q38_QSA_N_KV * Q38_QSA_HD;
        let row_bytes = row_elems * size_of::<u16>();
        let off_bytes = (eff_pos * row_bytes) as u64;
        let copy_bytes = s_len * row_bytes;
        let n_elems = s_len * row_elems;
        let b_ref = &mut *b;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    b_ref.stage_k.as_mut_ptr().cast(),
                    k_cache.ptr + off_bytes,
                    copy_bytes,
                ),
                "DtoH(q38_basin_kv_append_k)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    b_ref.stage_v.as_mut_ptr().cast(),
                    v_cache.ptr + off_bytes,
                    copy_bytes,
                ),
                "DtoH(q38_basin_kv_append_v)",
            )?;
        }
        let hist_before = b_ref.stores[qsa_idx].total_tokens;
        b_ref.stores[qsa_idx].append_f16_rows(
            &b_ref.stage_k[..n_elems],
            &b_ref.stage_v[..n_elems],
            s_len,
        )?;

        // Capture trailing `min(s_len, 32)` queries from `q_rot` (`[s_len, 24, 256]`)
        let q_rows = s_len.min(32);
        let q_start_row = s_len - q_rows;
        let gqa = Q38_QSA_N_Q_HEAD / Q38_QSA_N_KV; // 12 Q heads per KV head
        let inv_norm = 1.0f32 / ((q_rows * gqa) as f32);
        for q_head in b_ref.last_q_per_kv_head[qsa_idx]
            .iter_mut()
            .take(Q38_QSA_N_KV)
        {
            q_head.fill(0.0);
        }
        let q_row_bytes = Q38_QSA_N_Q_HEAD * Q38_QSA_HD * size_of::<f32>();
        for r in 0..q_rows {
            let q_dev = q_rot_ptr + ((q_start_row + r) * q_row_bytes) as u64;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        b_ref.q_stage.as_mut_ptr().cast(),
                        q_dev,
                        q_row_bytes,
                    ),
                    "DtoH(q38_basin_kv_q)",
                )?;
            }
            for h in 0..Q38_QSA_N_KV {
                for g in 0..gqa {
                    let src =
                        &b_ref.q_stage[(h * gqa + g) * Q38_QSA_HD..(h * gqa + g + 1) * Q38_QSA_HD];
                    for (dst, &v) in b_ref.last_q_per_kv_head[qsa_idx][h]
                        .iter_mut()
                        .zip(src.iter())
                    {
                        *dst += v * inv_norm;
                    }
                }
            }
        }

        if cur_pos_orig <= b_ref.cfg.working_set {
            return Ok(());
        }
        // Materialize `[0 .. W)` from history `[0 .. hist_before)` right before `[W .. W + s_len)`.
        b_ref.stores[qsa_idx].select_top_k_blocks(
            &b_ref.last_q_per_kv_head[qsa_idx],
            hist_before,
            &mut b_ref.sel_blocks,
        );
        // `#1628`: Opt-in NVMe Cold Tier L-layer-ahead prefetch overlap across QSA layers.
        let prefetched = if let Some(ref pf) = b_ref.prefetcher {
            if let Some(target_qsa) = pf.prefetch_target_layer(qsa_idx, b_ref.stores.len()) {
                if let Some(target_cold) = b_ref.stores[target_qsa].cold_backing() {
                    let target_hist = b_ref.stores[target_qsa].total_tokens;
                    if target_hist > b_ref.cfg.working_set {
                        b_ref.stores[target_qsa].select_top_k_blocks(
                            &b_ref.last_q_per_kv_head[target_qsa],
                            target_hist,
                            &mut b_ref.prefetch_sel_blocks,
                        );
                        pf.enqueue_layer_prefetch(
                            target_qsa,
                            target_cold,
                            &b_ref.prefetch_sel_blocks,
                        );
                    }
                }
            }
            let (map, wait_ns) = pf.take_layer_prefetch(qsa_idx, true);
            if let Some(cold) = b_ref.stores[qsa_idx].cold_backing() {
                cold.record_prefetch_wait_ns(wait_ns);
            }
            Some(map)
        } else {
            None
        };
        let eff_len = b_ref.stores[qsa_idx].materialize_working_set_f16_with_prefetch(
            &b_ref.sel_blocks,
            hist_before,
            prefetched.as_ref(),
            &mut b_ref.stage_k,
            &mut b_ref.stage_v,
        );
        let mat_bytes = eff_len * row_bytes;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    k_cache.ptr,
                    b_ref.stage_k.as_ptr().cast(),
                    mat_bytes,
                    stream,
                ),
                "HtoD(q38_basin_kv_k)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    v_cache.ptr,
                    b_ref.stage_v.as_ptr().cast(),
                    mat_bytes,
                    stream,
                ),
                "HtoD(q38_basin_kv_v)",
            )?;
        }
        Ok(())
    }

    /// After prefill completes, compacts all 12 QSA layers into `[0 .. min(host_pos, W))`
    /// (`W = 1,536`, leaving `512` exact dense decode slots before `n_blocks = 512`) and
    /// synchronizes `d_global_pos` for full-speed CUDA Graph decode & MTP verify.
    pub fn basin_kv_q38_compact_for_decode(&self) -> Result<(), String> {
        let Some(ref bkv) = self.basin_kv else {
            return Ok(());
        };
        let mut b = bkv.borrow_mut();
        let w = b.cfg.working_set;
        if self.host_pos <= w {
            b.global_eff_pos = self.host_pos;
            let gp = self.host_pos as i32;
            drop(b);
            self.ctx.sync_compute()?;
            return self
                .d_global_pos
                .copy_from_host_bytes_fenced(&gp.to_le_bytes());
        }
        let row_bytes = Q38_QSA_N_KV * Q38_QSA_HD * size_of::<u16>();
        let b_ref = &mut *b;
        let mut final_eff = w;
        // `#1628`: Prime initial `L` QSA layers into the NVMe Cold Tier prefetch staging ring.
        if let Some(ref pf) = b_ref.prefetcher {
            let prime_end = pf.lookahead().min(b_ref.stores.len());
            for init_qsa in 0..prime_end {
                let total_toks = b_ref.stores[init_qsa].total_tokens;
                if total_toks > w {
                    b_ref.stores[init_qsa].select_top_k_blocks(
                        &b_ref.last_q_per_kv_head[init_qsa],
                        total_toks,
                        &mut b_ref.prefetch_sel_blocks,
                    );
                    if let Some(cold) = b_ref.stores[init_qsa].cold_backing() {
                        pf.enqueue_layer_prefetch(init_qsa, cold, &b_ref.prefetch_sel_blocks);
                    }
                }
            }
        }
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let Some(qsa_idx) = b_ref.qsa_slot_of_layer[l_idx] else {
                continue;
            };
            let AttentionBranchGpu::Qsa {
                k_cache_fp16,
                v_cache_fp16,
                ..
            } = &layer.attn
            else {
                continue;
            };
            let total_toks = b_ref.stores[qsa_idx].total_tokens;
            b_ref.stores[qsa_idx].select_top_k_blocks(
                &b_ref.last_q_per_kv_head[qsa_idx],
                total_toks,
                &mut b_ref.sel_blocks,
            );
            let prefetched = if let Some(ref pf) = b_ref.prefetcher {
                if let Some(target_qsa) = pf.prefetch_target_layer(qsa_idx, b_ref.stores.len()) {
                    let target_toks = b_ref.stores[target_qsa].total_tokens;
                    if target_toks > w {
                        b_ref.stores[target_qsa].select_top_k_blocks(
                            &b_ref.last_q_per_kv_head[target_qsa],
                            target_toks,
                            &mut b_ref.prefetch_sel_blocks,
                        );
                        if let Some(cold) = b_ref.stores[target_qsa].cold_backing() {
                            pf.enqueue_layer_prefetch(target_qsa, cold, &b_ref.prefetch_sel_blocks);
                        }
                    }
                }
                let (map, wait_ns) = pf.take_layer_prefetch(qsa_idx, true);
                if let Some(cold) = b_ref.stores[qsa_idx].cold_backing() {
                    cold.record_prefetch_wait_ns(wait_ns);
                }
                Some(map)
            } else {
                None
            };
            let eff_len = b_ref.stores[qsa_idx].materialize_working_set_f16_with_prefetch(
                &b_ref.sel_blocks,
                total_toks,
                prefetched.as_ref(),
                &mut b_ref.stage_k,
                &mut b_ref.stage_v,
            );
            final_eff = eff_len;
            let bytes = eff_len * row_bytes;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        k_cache_fp16.ptr,
                        b_ref.stage_k.as_ptr().cast(),
                        bytes,
                        self.ctx.compute_stream,
                    ),
                    "HtoD(q38_basin_kv_compact_k)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        v_cache_fp16.ptr,
                        b_ref.stage_v.as_ptr().cast(),
                        bytes,
                        self.ctx.compute_stream,
                    ),
                    "HtoD(q38_basin_kv_compact_v)",
                )?;
            }
        }
        if self.loop_active() {
            if let Some(ref adapter) = self.loop_adapter {
                for (core_i, opt_q) in adapter.pass1_qsa.iter().enumerate() {
                    let Some(p1q) = opt_q else { continue };
                    let Some(qsa_idx) = b_ref.qsa_slot_of_layer[Q38_LAYERS + core_i] else {
                        continue;
                    };
                    let total_toks = b_ref.stores[qsa_idx].total_tokens;
                    if total_toks == 0 {
                        continue;
                    }
                    b_ref.stores[qsa_idx].select_top_k_blocks(
                        &b_ref.last_q_per_kv_head[qsa_idx],
                        total_toks,
                        &mut b_ref.sel_blocks,
                    );
                    let eff_len = b_ref.stores[qsa_idx].materialize_working_set_f16(
                        &b_ref.sel_blocks,
                        total_toks,
                        &mut b_ref.stage_k,
                        &mut b_ref.stage_v,
                    );
                    final_eff = eff_len;
                    let bytes = eff_len * row_bytes;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                p1q.k_cache_fp16.ptr,
                                b_ref.stage_k.as_ptr().cast(),
                                bytes,
                                self.ctx.compute_stream,
                            ),
                            "HtoD(q38_basin_kv_compact_pass1_k)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                p1q.v_cache_fp16.ptr,
                                b_ref.stage_v.as_ptr().cast(),
                                bytes,
                                self.ctx.compute_stream,
                            ),
                            "HtoD(q38_basin_kv_compact_pass1_v)",
                        )?;
                    }
                }
            }
        }
        b_ref.global_eff_pos = final_eff;
        drop(b);
        self.ctx.sync_compute()?;
        let gp = final_eff as i32;
        self.d_global_pos
            .copy_from_host_bytes_fenced(&gp.to_le_bytes())
    }

    pub(crate) fn forward_token_internal(
        &mut self,
        tok: u32,
        compute_logits: bool,
    ) -> Result<u32, String> {
        let ring_slot = self.host_pos % PLE_RING_SLOTS;
        let tok_slot_ptr = unsafe { self.tok_stage_ring.host_ptr.add(ring_slot * 16) };
        let stream = self.ctx.compute_stream;
        let can_use_graph = self.enable_cuda_graph
            && self.compact_expert_layers == 0
            && (self.fns.qsa_fast.is_some() || (self.host_pos + 1) <= 2051)
            && self.ssm_parity == 0
            && self.decode_graph.is_some();

        let all_vram_engram = self
            .engram_gpu
            .as_ref()
            .is_some_and(|eg| eg.all_shards_in_vram());

        if all_vram_engram {
            let (s0, s1, s2) = self.advance_ple_trigram(tok);
            let tri_i32 = [tok as i32, s0 as i32, s1 as i32, s2 as i32];
            unsafe {
                core::ptr::copy_nonoverlapping(tri_i32.as_ptr().cast::<u8>(), tok_slot_ptr, 16);
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        self.d_token_in.ptr,
                        tok_slot_ptr.cast(),
                        16,
                        stream,
                    ),
                    "HtoD(token_and_trigram_in)",
                )?;
            }
            if can_use_graph {
                if compute_logits {
                    self.decode_graph.as_ref().unwrap().replay()?;
                    self.logits_dirty.set(
                        self.cert_head
                            .as_ref()
                            .is_some_and(|ch| ch.should_dispatch(1)),
                    );
                } else {
                    self.prefill_graph.as_ref().unwrap().replay()?;
                }
            } else {
                self.enqueue_all_48_layers(stream, compute_logits, false)?;
            }
        } else if self.engram_gpu.is_some() {
            // Host Pinned / Hybrid (`B = 1`): stage `1.75 KiB` (`5.71x` < `10.24 KiB`) raw Q4+BF16
            // rows on CPU (0 FP32 ops, 0 `27.6 GiB` GPU IOMMU walks!) and unpack in VRAM on `ple_stream`.
            let compact_src = self.stage_compact16_ple_into_ring_slot(tok, ring_slot)?;
            let eg = self.engram_gpu.as_ref().unwrap();
            let d_compact_ptr = eg.d_single_compact16.ptr;
            let ple_stream = eg.ple_stream;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (tok as i32).to_le_bytes().as_ptr(),
                    tok_slot_ptr,
                    4,
                );
            }
            if can_use_graph {
                if compute_logits {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                d_compact_ptr,
                                compact_src.cast(),
                                COMPACT16_PLE_BYTES,
                                ple_stream,
                            ),
                            "HtoD(compact16 ple_stream)",
                        )?;
                    }
                    eg.launch_unpack_compact16(
                        ple_stream,
                        self.pdl,
                        d_compact_ptr,
                        self.d_ple_emb.ptr,
                    )?;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuEventRecord)(self.ple_ready_event, ple_stream),
                            "cuEventRecord(ple_ready compact16)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuStreamWaitEvent)(stream, self.ple_ready_event, 0),
                            "cuStreamWaitEvent(ple_ready compact16)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_token_in.ptr,
                                tok_slot_ptr.cast(),
                                4,
                                stream,
                            ),
                            "HtoD(token_in)",
                        )?;
                    }
                    self.decode_graph.as_ref().unwrap().replay()?;
                    self.logits_dirty.set(
                        self.cert_head
                            .as_ref()
                            .is_some_and(|ch| ch.should_dispatch(1)),
                    );
                } else {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                d_compact_ptr,
                                compact_src.cast(),
                                COMPACT16_PLE_BYTES,
                                stream,
                            ),
                            "HtoD(compact16 prefill)",
                        )?;
                    }
                    eg.launch_unpack_compact16(
                        stream,
                        self.pdl,
                        d_compact_ptr,
                        self.d_ple_emb.ptr,
                    )?;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_token_in.ptr,
                                tok_slot_ptr.cast(),
                                4,
                                stream,
                            ),
                            "HtoD(token_in)",
                        )?;
                    }
                    self.prefill_graph.as_ref().unwrap().replay()?;
                }
            } else if compute_logits {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            d_compact_ptr,
                            compact_src.cast(),
                            COMPACT16_PLE_BYTES,
                            ple_stream,
                        ),
                        "HtoD(compact16 non-graph)",
                    )?;
                }
                eg.launch_unpack_compact16(
                    ple_stream,
                    self.pdl,
                    d_compact_ptr,
                    self.d_ple_emb.ptr,
                )?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(self.ple_ready_event, ple_stream),
                        "cuEventRecord(ple_ready non-graph)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_token_in.ptr,
                            tok_slot_ptr.cast(),
                            4,
                            stream,
                        ),
                        "HtoD(token_in)",
                    )?;
                }
                self.enqueue_all_48_layers(stream, true, true)?;
            } else {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            d_compact_ptr,
                            compact_src.cast(),
                            COMPACT16_PLE_BYTES,
                            stream,
                        ),
                        "HtoD(compact16 fifo)",
                    )?;
                }
                eg.launch_unpack_compact16(stream, self.pdl, d_compact_ptr, self.d_ple_emb.ptr)?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_token_in.ptr,
                            tok_slot_ptr.cast(),
                            4,
                            stream,
                        ),
                        "HtoD(token_in)",
                    )?;
                }
                self.enqueue_all_48_layers(stream, false, false)?;
            }
        } else {
            let ple_src = self.decode_ple_into_ring_slot(tok, ring_slot)?;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (tok as i32).to_le_bytes().as_ptr(),
                    tok_slot_ptr,
                    4,
                );
            }
            if can_use_graph {
                if compute_logits {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_ple_emb.ptr,
                                ple_src.cast(),
                                Q38_D * 4,
                                self.ctx.h2d_stream,
                            ),
                            "HtoD(ple_emb h2d)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuEventRecord)(self.ple_ready_event, self.ctx.h2d_stream),
                            "cuEventRecord(ple_ready)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuStreamWaitEvent)(stream, self.ple_ready_event, 0),
                            "cuStreamWaitEvent(ple_ready)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_token_in.ptr,
                                tok_slot_ptr.cast(),
                                4,
                                stream,
                            ),
                            "HtoD(token_in)",
                        )?;
                    }
                    self.decode_graph.as_ref().unwrap().replay()?;
                } else {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_ple_emb.ptr,
                                ple_src.cast(),
                                Q38_D * 4,
                                stream,
                            ),
                            "HtoD(ple_emb prefill)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_token_in.ptr,
                                tok_slot_ptr.cast(),
                                4,
                                stream,
                            ),
                            "HtoD(token_in)",
                        )?;
                    }
                    self.prefill_graph.as_ref().unwrap().replay()?;
                }
            } else if compute_logits {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_ple_emb.ptr,
                            ple_src.cast(),
                            Q38_D * 4,
                            self.ctx.h2d_stream,
                        ),
                        "HtoD(ple_emb)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuEventRecord)(self.ple_ready_event, self.ctx.h2d_stream),
                        "cuEventRecord(ple_ready)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_token_in.ptr,
                            tok_slot_ptr.cast(),
                            4,
                            stream,
                        ),
                        "HtoD(token_in)",
                    )?;
                }
                self.enqueue_all_48_layers(stream, true, true)?;
            } else {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_ple_emb.ptr,
                            ple_src.cast(),
                            Q38_D * 4,
                            stream,
                        ),
                        "HtoD(ple_emb fifo)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_token_in.ptr,
                            tok_slot_ptr.cast(),
                            4,
                            stream,
                        ),
                        "HtoD(token_in)",
                    )?;
                }
                self.enqueue_all_48_layers(stream, false, false)?;
            }
        }

        let mut next_tok = 0u32;
        if compute_logits {
            self.ctx.sync_compute()?;
            let mut out_i32 = 0i32;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        (&mut out_i32 as *mut i32).cast(),
                        self.d_token_out.ptr,
                        4,
                    ),
                    "DtoH(token_out)",
                )?;
            }
            next_tok = out_i32 as u32;
        }

        self.host_pos += 1;
        if let Some(ref bkv) = self.basin_kv {
            bkv.borrow_mut().global_eff_pos += 1;
        }
        Ok(next_tok)
    }
}

impl Qwen38GpuEngine {
    /// Handles the MTP drafter (`qwen38_mtp`) borrows: the CUDA context, the `[4, 2560]` HC state
    /// after the last layer (`d_hc`, valid after each forward), the embedding table (host-mapped),
    /// the LM head and the mapped shards.
    pub fn mtp_view(
        &self,
    ) -> (
        Arc<CudaContextHandle>,
        CUdeviceptr,
        super::mtp_drafter::Q4Ref,
        super::mtp_drafter::Q4Ref,
        &ShardedSafeTensors,
    ) {
        let (embed, lm_head) = super::mtp_drafter::Qwen38MtpDrafter::target_q4_refs(self);
        (
            Arc::clone(&self.ctx),
            self.d_hc.ptr,
            embed,
            lm_head,
            &self.sharded_mmap,
        )
    }
}
