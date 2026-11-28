//! Compare the 128/160-token, grouped, verify, and multi-sequence model routes across cubins.
use leansonic_core::inkling2_gpu::Inkling2GpuEngine;
use std::{
    env,
    error::Error,
    fs,
    io::{BufWriter, Write},
};

fn record(out: &mut impl Write, ids: &[u32], logits: &[f32]) -> Result<(), Box<dyn Error>> {
    let mut buf = Vec::with_capacity((ids.len() + logits.len()) * 4);
    for id in ids {
        buf.extend(id.to_le_bytes());
    }
    for &value in logits {
        if !value.is_finite() {
            return Err("nonfinite logit".into());
        }
        buf.extend(value.to_le_bytes());
    }
    out.write_all(&buf)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [model, input, route, output] = args.as_slice() else {
        return Err("expected MODEL INPUT ROUTE OUTPUT".into());
    };
    let tokens: Vec<u32> = fs::read_to_string(input)?
        .trim()
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let mut engine = Inkling2GpuEngine::load_from_dir_with_spec(
        model,
        2048,
        true,
        if route == "spec" { 2 } else { 0 },
    )?;
    let mut out = BufWriter::new(fs::File::create_new(output)?);
    if route == "multi" {
        for seq in 0..2 {
            engine.select_seq(seq)?;
            let (id, _) = engine.prefill_tokens(&tokens[seq..seq + 96])?;
            record(&mut out, &[id], &engine.read_last_logits()?)?;
        }
        for i in 0..3 {
            let ids = engine.decode_round(&[0, 1], &tokens[110 + i..112 + i])?;
            record(&mut out, &ids, &[])?;
        }
        let preds = engine.verify_round(&[(0, &tokens[130..133]), (1, &tokens[140..142])])?;
        engine.commit_verify_round(&[2, 1])?;
        for (seq, ids) in preds.iter().enumerate() {
            engine.select_seq(seq)?;
            let next = engine.forward_greedy_token(ids[0])?;
            record(&mut out, &[next], &engine.read_last_logits()?)?;
            record(&mut out, ids, &[])?;
        }
    } else if route == "spec" {
        let (first, _) = engine.prefill_tokens(&tokens[..131])?;
        let (mut ids, next) =
            engine.generate_greedy_tokens(first, 24, None, &tokens[..131], |_| {})?;
        ids.push(next);
        record(&mut out, &ids, &engine.read_last_logits()?)?;
    } else {
        for width in [2, 8, 9, 31, 32, 63, 64, 65, 128, 160, 257, 1024] {
            engine.reset()?;
            let (id, _) = engine.prefill_tokens(&tokens[..width])?;
            record(&mut out, &[id], &engine.read_last_logits()?)?;
            let ids = engine.forward_verify_batch_tokens(&tokens[10..18])?;
            let next = engine.forward_greedy_token(ids[7])?;
            record(&mut out, &ids, &[])?;
            record(&mut out, &[next], &engine.read_last_logits()?)?;
        }
    }
    out.flush()?;
    Ok(())
}
