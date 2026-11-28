"""Compare the new package with the prior native text package."""
import argparse
import json
from pathlib import Path


def read_header(stream):
    length = int.from_bytes(stream.read(8), "little")
    return json.loads(stream.read(length)), 8 + length


def verify(previous, candidate):
    shard = "model-00001-of-00001.safetensors"
    tok = Path("tiktoken/tokenizer.model")
    assert (previous / tok).read_bytes() == (candidate / tok).read_bytes()
    with (previous / shard).open("rb") as a, (candidate / shard).open("rb") as b:
        old, sa = read_header(a)
        new, sb = read_header(b)
        mapped = set()
        unchanged = fields = old_bytes = new_bytes = 0
        for key, tensor in old.items():
            if key == "__metadata__":
                assert new[key] == tensor
                mapped.add(key)
                continue
            alt = key.removesuffix(".bf16planes_v1") + ".bf16fields_v1"
            start, end = tensor["data_offsets"]
            if key.endswith(".bf16planes_v1") and alt in new:
                assert ".attn." in key and ".controllers." not in key
                lo, hi = new[alt]["data_offsets"]
                assert 0 < hi - lo < end - start
                mapped.add(alt)
                fields += 1
                old_bytes += end - start
                new_bytes += hi - lo
                continue
            other = new[key]
            lo, hi = other["data_offsets"]
            assert end-start == hi-lo and tensor["dtype"] == other["dtype"] and tensor["shape"] == other["shape"]
            a.seek(sa + start)
            b.seek(sb + lo)
            for offset in range(0, end-start, 1048576):
                count = min(1048576, end-start-offset)
                left, right = a.read(count), b.read(count)
                assert len(left) == count and left == right, key
            mapped.add(key)
            unchanged += 1
        assert mapped == set(new) and fields == 176 and unchanged == 647
    return dict(fields=fields, other_tensors_byte_identical=unchanged,
                old_projection_bytes=old_bytes, new_projection_bytes=new_bytes,
                old_package=sum((previous / f).stat().st_size for f in (tok, shard)),
                new_package=sum((candidate / f).stat().st_size for f in (tok, shard)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.previous, args.candidate), indent=2))
