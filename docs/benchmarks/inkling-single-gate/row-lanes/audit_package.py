"""Reopen a text pack and compare every payload to its independent source."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

SHARD = 'model-00001-of-00001.safetensors'


class Shard:
    def __init__(self, directory):
        self.path = directory / SHARD
        self.file = self.path.open('rb')
        length = struct.unpack('<Q', self.file.read(8))[0]
        self.header = json.loads(self.file.read(length))
        self.header.pop('__metadata__', None)
        self.start = 8 + length

    def digest(self, tensor):
        entry = self.header[tensor]
        lo, hi = entry['data_offsets']
        self.file.seek(self.start + lo)
        digest = hashlib.sha256()
        remaining = hi - lo
        while remaining:
            block = self.file.read(min(remaining, 8 << 20))
            if not block:
                raise ValueError(f'truncated tensor {tensor}')
            digest.update(block)
            remaining -= len(block)
        return entry['dtype'], entry['shape'], hi-lo, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('official', 'canonical', 'candidate'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    official, canonical, candidate = [Shard(p) for p in (args.official,args.canonical,args.candidate)]
    frame_names = {k for k in canonical.header if '.attn.' in k and '.q8_64.' in k}
    projection_names = {k.split('.q8_64.')[0] for k in frame_names}
    if len(projection_names) != 176 or len(frame_names) != 352:
        raise ValueError('expected all 176 canonical attention code/scale pairs')
    expected_names = canonical.header.keys() - frame_names | projection_names
    if expected_names != candidate.header.keys():
        raise ValueError('unexpected output tensor set')
    digest = hashlib.sha256()
    for key in sorted(expected_names):
        reference = official if key in projection_names else canonical
        actual = candidate.digest(key)
        if actual != reference.digest(key):
            raise ValueError(f'tensor differs from selected source: {key}')
        if key in projection_names and actual[0] != 'BF16':
            raise ValueError(f'non-BF16 attention projection: {key}')
        digest.update(json.dumps([key,*actual],separators=(',',':')).encode()+b'\n')
    tok = 'tiktoken/tokenizer.model'
    if (args.official/tok).read_bytes() != (args.candidate/tok).read_bytes():
        raise ValueError('tokenizer differs')
    print(json.dumps(dict(tensors=len(expected_names),publisher_attention=len(projection_names),
        canonical_payloads=len(expected_names)-len(projection_names),manifest_sha256=digest.hexdigest(),
        shard_bytes=candidate.path.stat().st_size,tokenizer_bytes=(args.candidate/tok).stat().st_size)))
    for shard in (official,canonical,candidate):
        shard.file.close()


if __name__ == '__main__':
    main()
