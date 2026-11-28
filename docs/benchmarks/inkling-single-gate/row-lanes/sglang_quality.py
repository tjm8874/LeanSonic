"""Score SGLang prompt logits with LeanSonic's eval-kld replay scorer."""
import argparse
import json
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import sglang
from sglang.srt.models.inkling2 import Inkling2LogitsProcessor

# The same main module is imported by the scheduler's spawn worker. Only copy
# the model-specific result after Inkling has masked its padded vocabulary.
# Return the original tensor unmodified.
_get_logits = Inkling2LogitsProcessor._get_logits


def capture(self, hidden_states, lm_head, logits_metadata, *args, **kwargs):
    logits = _get_logits(self, hidden_states, lm_head, logits_metadata, *args, **kwargs)
    if logits_metadata.extend_return_logprob and 'SGLANG_QUALITY_ROWS' in os.environ:
        with open(os.environ['SGLANG_QUALITY_ROWS'], 'ab') as out:
            logits.detach().float().cpu().contiguous().numpy().tofile(out)
    return logits


Inkling2LogitsProcessor._get_logits = capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ['model', 'oracle', 'cli', 'config', 'output']:
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--chunks', type=int, nargs='+', required=True)
    args = parser.parse_args()
    with args.oracle.open('rb') as oracle:
        magic, ctx, vocab, count = struct.unpack('<8sIII', oracle.read(20))
        if magic != b'_logits_' or ctx != 512 or vocab != 200058:
            raise ValueError('unexpected oracle header')
        tokens = np.fromfile(oracle, dtype='<u4', count=count * ctx).reshape(count, ctx)
    model_config = json.loads((args.model / 'config.json').read_text())['text_config']
    width = model_config['vocab_size']
    if model_config['unpadded_vocab_size'] != vocab or width < vocab:
        raise ValueError('model and oracle vocabulary mismatch')
    config = json.loads(args.config.read_text())
    args.output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.getenv('QUALITY_SCRATCH_DIR')) as tmp:
        raw = Path(tmp) / 'prompt.f32'
        selected = Path(tmp) / 'scored.f32'
        os.environ['SGLANG_QUALITY_ROWS'] = str(raw)
        engine = sglang.Engine(model_path=str(args.model), **config)
        try:
            for chunk in args.chunks:
                if not 0 <= chunk < count:
                    raise ValueError('chunk outside oracle')
                ids = tokens[chunk].tolist()
                raw.write_bytes(b'')
                answer = engine.generate(input_ids=ids[:-1], return_logprob=True, logprob_start_len=0, top_logprobs_num=1,
                    sampling_params={'temperature': 0, 'max_new_tokens': 1, 'ignore_eos': True})
                info = answer['meta_info']
                if info['prompt_tokens'] != ctx - 1 or info.get('cached_tokens', 0) != 0:
                    raise ValueError('prompt size or cache reuse mismatch')
                values = np.memmap(raw, dtype='<f4', mode='r')
                if values.size != (ctx - 1) * width:
                    raise ValueError(f'unexpected captured shape, floats={values.size}')
                values = values.reshape(ctx - 1, width)
                input_lp = info['input_token_logprobs']
                if len(input_lp) != ctx - 1 or len(answer['output_ids']) != 1:
                    raise ValueError('unexpected number of token logprobs')
                max_error = 0.0
                for pos in [0, 1, 255, 256, 333, 509, 510]:
                    if pos == 510:
                        lp, token, *_ = info['output_token_logprobs'][0]
                        if token != answer['output_ids'][0] or token != values[pos, :vocab].argmax():
                            raise ValueError('sampled token does not match final row')
                    else:
                        lp, token, *_ = input_lp[pos+1]
                        if token != ids[pos+1]:
                            raise ValueError('prompt token alignment mismatch')
                    row = values[pos, :vocab] if pos == ctx-2 else values[pos]
                    m = float(row.max())
                    expected = float(row[token]) - m - math.log(np.exp(row-m).sum(dtype=np.float64))
                    max_error = max(max_error, abs(expected-lp))
                if max_error > 0.01:
                    raise ValueError(f'public logprob alignment check failed: {max_error}')
                scored = values[ctx//2:]
                # The oracle and native engine span 200,058 IDs. Validate public
                # logprobs above over the full 201,024 rows, then measure any
                # probability assigned to the 966 extra output IDs separately.
                masses = []
                full_target_nll = []
                top_id_agreement = 0
                top_logprob_error = 0.0
                public_target_error = 0.0
                examples = []
                for offset in range(0, len(scored), 16):
                    block = scored[offset:offset+16]
                    probs = np.exp(block - block.max(axis=1, keepdims=True))
                    log_z = np.log(probs.sum(axis=1, dtype=np.float64))
                    mass = probs[:, vocab:].sum(axis=1, dtype=np.float64) / probs.sum(axis=1, dtype=np.float64)
                    masses.extend(mass.tolist())
                    for j, logits in enumerate(block):
                        pos = ctx//2 + offset + j
                        token = ids[pos+1]
                        nll = float(logits.max()) - float(logits[token]) + float(log_z[j])
                        full_target_nll.append(nll)
                        if pos == ctx - 2:
                            continue  # Final prediction is sampled after vocabulary masking.
                        reported_lp, reported_id, *_ = info['input_top_logprobs'][pos+1][0]
                        target_lp, target_id, *_ = input_lp[pos+1]
                        if target_id != token:
                            raise ValueError('public target alignment mismatch')
                        top_id = int(logits.argmax())
                        # Ties can be resolved in a different order by public topk.
                        if logits[reported_id] != logits[top_id]:
                            raise ValueError('public top-1 score differs from output-head maximum')
                        top_id_agreement += int(top_id == reported_id)
                        top_logprob_error = max(top_logprob_error, abs(float(reported_lp) + float(log_z[j])))
                        public_target_error = max(public_target_error, abs(float(target_lp) + nll))
                        if reported_id >= vocab:
                            examples.append(dict(position=pos, public_top_id=reported_id,
                                valid_vocab=vocab, padded_mass=float(mass[j]), target=token,
                                public_target_logprob=float(target_lp)))
                pad_top = int(np.count_nonzero(scored.argmax(axis=1) >= vocab))
                if max(top_logprob_error, public_target_error) > 0.01:
                    raise ValueError('returned public logprobs do not use the captured normalization')
                np.ascontiguousarray(scored[:, :vocab]).tofile(selected)
                del scored
                del values
                result = subprocess.run([str(args.cli), 'eval-kld', '--logits-f32', str(selected),
                    '--ref', str(args.oracle), '--start-chunk', str(chunk), '--chunks', '1'],
                    check=True, text=True, capture_output=True)
                scores = json.loads(result.stdout)
                if scores['rows'] != 255 or scores['start_chunk'] != chunk:
                    raise ValueError('wrong scored positions')
                (args.output / f'{chunk}.json').write_text(json.dumps({
                    'score': scores, 'max_public_logprob_error_on_seven_positions': max_error,
                    'final_greedy_id': answer['output_ids'][0],
                    'padded_top1_rows': pad_top, 'mean_padded_mass': float(np.mean(masses)),
                    'max_padded_mass': max(masses),
                    'sum_full_vocab_target_nll': sum(full_target_nll),
                    'public_top_id_argmax_agreement': top_id_agreement,
                    'public_input_rows_checked': len(full_target_nll) - 1,
                    'public_top_logprob_max_error': top_logprob_error,
                    'public_target_logprob_max_error': public_target_error,
                    'public_padded_top_ids': examples,
                }, indent=2) + '\n')
        finally:
            engine.shutdown()


if __name__ == '__main__':
    main()
