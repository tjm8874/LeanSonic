"""Replay the native oracle history through the public SGLang decode path."""
import argparse
import json
import os
import struct
import sys
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import sglang
# Reuse the existing pre-sampling capture from the public-engine benchmarks.
# Its module must also be importable by SGLang's spawned scheduler.
trace_dir = Path(__file__).resolve().parents[2] / 'inkling-sglang' / 'quality'
sys.path.insert(0, str(trace_dir))
from trace_processor import CaptureAndForce


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['model', 'oracle', 'cli', 'config', 'output']:
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--chunks', type=int, nargs='+', required=True)
    args = parser.parse_args()
    with args.oracle.open('rb') as f:
        magic, ctx, vocab, count = struct.unpack('<8sIII', f.read(20))
        if (magic, ctx, vocab) != (b'_logits_', 512, 200058):
            raise ValueError('unexpected oracle')
        ids = np.fromfile(f, dtype='<u4', count=ctx*count).reshape(count, ctx)
    mc = json.loads((args.model / 'config.json').read_text())['text_config']
    if mc['unpadded_vocab_size'] != vocab:
        raise ValueError('oracle vocabulary differs from target')
    width = mc['vocab_size']
    config = json.loads(args.config.read_text())
    sampling = dict(temperature=0, max_new_tokens=1, ignore_eos=True)
    args.output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.getenv('QUALITY_SCRATCH_DIR')) as tmp:
        os.environ['INKLING_CAPTURE'] = tmp
        raw = Path(tmp) / 'corpus.f32'
        selected = Path(tmp) / 'common-vocabulary.f32'
        engine = sglang.Engine(model_path=str(args.model), enable_custom_logit_processor=True, **config)
        try:
            for chunk in args.chunks:
                if not 0 <= chunk < count:
                    raise ValueError('chunk outside oracle')
                tokens = ids[chunk].tolist()
                prefix, targets = tokens[:ctx//2+1], tokens[ctx//2+1:]
                direct = engine.generate(input_ids=prefix, sampling_params=sampling, return_logprob=True)
                raw.write_bytes(b'')
                answer = engine.generate(input_ids=prefix, custom_logit_processor=CaptureAndForce.to_str(),
                    sampling_params={**sampling, 'max_new_tokens': len(targets), 'custom_params': {
                        'target_ids': targets, 'fixture_case': 'corpus'}})
                if answer['output_ids'] != targets or answer['meta_info']['prompt_tokens'] != len(prefix):
                    raise ValueError('public engine returned a different teacher history')
                if answer['meta_info'].get('cached_tokens', 0) != 0:
                    raise ValueError('unexpected cached prefix')
                rows = np.memmap(raw, dtype='<f4', mode='r')
                if rows.size != len(targets) * width:
                    raise ValueError(f'incomplete public logits: {rows.size}')
                rows = rows.reshape(len(targets), width)
                first = rows[0].astype(np.float64)
                token = int(first.argmax())
                expected_lp = first[token] - first.max() - np.log(np.exp(first-first.max()).sum())
                public_lp, public_id, *_ = direct['meta_info']['output_token_logprobs'][0]
                error = abs(float(expected_lp)-public_lp)
                if direct['output_ids'] != [token] or token != public_id or error > 0.01:
                    raise ValueError('first row differs from independent public generation')
                masses = []
                for off in range(0,len(rows),16):
                    block = rows[off:off+16]
                    exps = np.exp(block - block.max(axis=1, keepdims=True))
                    masses.extend((exps[:,vocab:].sum(axis=1,dtype=np.float64) /
                                   exps.sum(axis=1,dtype=np.float64)).tolist())
                np.ascontiguousarray(rows[:,:vocab]).tofile(selected)
                padded_tops = int(np.count_nonzero(rows.argmax(axis=1) >= vocab))
                del rows
                result = subprocess.run([str(args.cli),'eval-kld','--logits-f32',str(selected),
                    '--ref',str(args.oracle),'--start-chunk',str(chunk),'--chunks','1'],
                    check=True, capture_output=True, text=True)
                score = json.loads(result.stdout)
                if score['rows'] != len(targets) or score['start_chunk'] != chunk:
                    raise ValueError('score dimensions differ')
                (args.output / f'{chunk}.json').write_text(json.dumps({
                    'score': score, 'independent_first_row_logprob_error': error,
                    'padded_top1_rows': padded_tops, 'mean_padded_mass': float(np.mean(masses)),
                    'max_padded_mass': max(masses)}, indent=2) + '\n')
        finally:
            engine.shutdown()


if __name__ == '__main__':
    main()
