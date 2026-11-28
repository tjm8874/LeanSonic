"""Add a diagnostic read of expert row counts to a scratch aa4d429 source tree."""
from pathlib import Path

path = Path("crates/leansonic-core/src/inkling2_gpu.rs")
source = path.read_text()
needle = "        let mut moe_wrote_f16 = false;"
assert source.count(needle) == 1
capture = """        if b_len == 1024 && matches!(&l.expert_scales, ExpertScales::Nvfp4 { .. }) {
            let mut counts = [0i32; N_EXP];
            unsafe {
                check_cu((self.ctx.api.cuStreamSynchronize)(stream), "capture groups")?;
                check_cu((self.ctx.api.cuMemcpyDtoH_v2)(
                    counts.as_mut_ptr().cast(), self.d_b_exp_counts.ptr, N_EXP * 4
                ), "read expert counts")?;
            }
            if counts.iter().any(|&n| n < 0 || n as usize > b_len)
                || counts.iter().sum::<i32>() != b_i32 * 8 {
                return Err("invalid captured expert counts".into());
            }
            eprintln!("EXPERT_COUNTS {il} {counts:?}");
        }
"""
path.write_text(source.replace(needle, capture + needle))
