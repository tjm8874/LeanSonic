//! Wide prompt processing inspired by Basalt (jesdga95/basalt, MIT),
//! Strata (Niko1221/Strata, MIT), and TensorFold (ashhart/TensorFold, MIT — PR #5602 by @shantanugoel),
//! using LeanSonic's device buffers and routing ABI.
#[cfg(test)]
use super::*;

pub(crate) fn inline_cuda(source: &str) -> String {
    let hdr = include_str!("../../../kernels/include/leansonic_verified.cuh")
        .replace("#pragma once", "")
        .replace("#include <stdint.h>", "");
    let extra = format!(
        "{}\n{}\n{}\n{}",
        include_str!("../../../kernels/qwen38_prefill_sm120.cu"),
        include_str!("../../../kernels/qwen38_qsa_sm120.cu"),
        include_str!("../../../kernels/qwen38_gdn_wy_sm120.cu"),
        include_str!("../../../kernels/qwen38_loop_sm120.cu"),
    );
    let with_hdr = if source.contains("namespace leansonic::verified")
        || source.contains("#include \"include/leansonic_verified.cuh\"")
    {
        source.to_string()
    } else {
        source.replace(
            "namespace leansonic::qwen38 {",
            &format!("{hdr}\nnamespace leansonic::qwen38 {{"),
        )
    };
    let combined = with_hdr.replace(
        "#ifndef __CUDACC_RTC__\n#include \"qwen38_prefill_sm120.cu\"\n#include \"qwen38_qsa_sm120.cu\"\n#include \"qwen38_gdn_wy_sm120.cu\"\n#include \"qwen38_loop_sm120.cu\"\n#endif",
        &extra,
    );
    crate::common_cuda::inline_common_cuda(&combined)
}

pub use crate::blocks::gdn_qsa_engram_moe::prefill::*;

/// Validates token-aligned `sc_stride` before `quant_prefill_i8_to` (`#498`).
#[inline]
pub fn validate_prefill_i8_sc_stride(sc_stride: usize, tokens: usize) -> Result<(), String> {
    if sc_stride < tokens {
        return Err(format!(
            "quant_prefill_i8_to: sc_stride ({sc_stride}) < tokens ({tokens})"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA device and LEANSONIC_Q38_MODEL"]
    fn serial_and_wide_prompt_logits() -> Result<(), String> {
        let dir = std::env::var("LEANSONIC_Q38_MODEL").map_err(|e| e.to_string())?;
        let mut engine = Qwen38GpuEngine::load_from_dir_for_spec(dir, 8192, true, false)?;
        let tokens: Vec<_> = (0..512).map(|i| (i * 7 + 100) % 50000).collect();
        engine.reset()?;
        for token in &tokens[..tokens.len() - 1] {
            engine.forward_token_internal(*token, false)?;
            engine.ctx.sync_compute()?;
        }
        let expected = engine.forward_greedy_token(*tokens.last().unwrap())?;
        let reference = engine.read_last_logits()?;
        engine.reset()?;
        let (actual, _) = engine.prefill_tokens(&tokens)?;
        assert!(
            engine.wide_prefill.is_some(),
            "wide prefill was not exercised"
        );
        let logits = engine.read_last_logits()?;
        assert_eq!(reference.len(), logits.len());
        assert!(logits.iter().chain(&reference).all(|v| v.is_finite()));
        let logsum = |row: &[f32]| {
            let max = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            max + row
                .iter()
                .map(|&v| (f64::from(v) - max).exp())
                .sum::<f64>()
                .ln()
        };
        let (zref, zwide) = (logsum(&reference), logsum(&logits));
        let kl: f64 = reference
            .iter()
            .zip(&logits)
            .map(|(&a, &b)| {
                let logp = f64::from(a) - zref;
                logp.exp() * (logp - (f64::from(b) - zwide))
            })
            .sum();
        let max_abs = reference
            .iter()
            .zip(&logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        eprintln!("serial_id={expected} wide_id={actual} max_abs={max_abs} kl_serial_wide={kl:.8}");
        assert!(kl < 0.06, "serial vs wide KL too large: {kl}");
        assert!(
            (reference[expected as usize] - reference[actual as usize]).abs() < 0.6,
            "wide top-1 logit far from serial top-1: {} vs {}",
            reference[actual as usize],
            reference[expected as usize]
        );
        let position = engine.current_pos();
        engine.ensure_kv_capacity(8192)?;
        assert!(engine.wide_prefill.is_none());
        assert_eq!(engine.current_pos(), position);
        assert_eq!(engine.read_last_logits()?, logits);
        Ok(())
    }
}
