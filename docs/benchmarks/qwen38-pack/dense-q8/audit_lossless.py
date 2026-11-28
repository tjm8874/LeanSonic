"""Read both checkpoints back and verify every logical tensor and ancillary file."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import zstandard

from pack import INDEX, read_header


def digest_span(stream, size):
    digest = hashlib.sha256()
    while size:
        block = stream.read(min(size, 4 << 20))
        if not block:
            raise EOFError("truncated tensor")
        digest.update(block)
        size -= len(block)
    return digest.digest()


def audit(base, packed):
    original = json.loads((base / INDEX).read_bytes())
    candidate = json.loads((packed / INDEX).read_bytes())
    mapping = original["weight_map"]
    if original["metadata"]["leansonic_dense_format"] != "symmetric-q8-group32-bf16" or candidate["metadata"]["leansonic_dense_format"] != "lossless-q8-zstd-v1":
        raise ValueError("unexpected format metadata")
    if candidate["weight_map"] != mapping or {p.name for p in base.iterdir()} != {p.name for p in packed.iterdir()}:
        raise ValueError("checkpoint filenames or index differ")
    decoder = zstandard.ZstdDecompressor()
    seen = set()
    counts = dict(codes=0, scales=0, unchanged=0, code_bytes=0, scale_bytes=0, unchanged_bytes=0)
    converted_bytes = source_bytes = 0
    fingerprint = hashlib.sha256()
    shards = sorted(set(mapping.values()))
    for shard in shards:
        with (base / shard).open("rb") as src, (packed / shard).open("rb") as dst:
            old, s = read_header(src)
            new, d = read_header(dst)
            if old.keys() != new.keys() or old.pop("__metadata__", None) != new.pop("__metadata__", None):
                raise ValueError(f"shard catalog differs: {shard}")
            dense = {k for k,v in old.items() if v["dtype"] == "I8"}
            scales = {k.removesuffix(".weight") + ".scales" for k in dense}
            for key in sorted(old):
                if key in seen or mapping[key] != shard:
                    raise ValueError(f"duplicate or misindexed tensor {key}")
                seen.add(key)
                a,b = old[key],new[key]
                l,h=a["data_offsets"]
                L,H=b["data_offsets"]
                src.seek(s+l)
                dst.seek(d+L)
                expected=digest_span(src, h-l)
                if key in dense or key in scales:
                    data=dst.read(H-L)
                    tag,rows,cols,length=struct.unpack_from("<8sIII",data)
                    is_scale=key in scales
                    if (tag != (b"Q8ZS0001" if is_scale else b"Q8ZC0001") or [rows,cols] != a["shape"]
                        or b["shape"] != [H-L] or b["dtype"] != "U8" or len(data) != H-L):
                        raise ValueError(f"wrong stored plane at {key}")
                    if H-L != (20+length+7)//8*8 or any(data[20+length:]):
                        raise ValueError(f"invalid frame boundary at {key}")
                    frame=memoryview(data)[20:20+length]
                    params=zstandard.get_frame_parameters(frame)
                    if not params.has_checksum or params.content_size!=h-l:
                        raise ValueError(f"invalid frame metadata at {key}")
                    decoded=decoder.decompress(frame,max_output_size=h-l,allow_extra_data=False)
                    if is_scale:
                        restored=bytearray(h-l)
                        restored[::2]=decoded[:len(decoded)//2]
                        restored[1::2]=decoded[len(decoded)//2:]
                        actual=hashlib.sha256(restored).digest()
                        counts["scales"]+=1
                        counts["scale_bytes"]+=h-l
                    else:
                        actual=hashlib.sha256(decoded).digest()
                        counts["codes"]+=1
                        counts["code_bytes"]+=h-l
                    converted_bytes+=H-L
                    source_bytes+=h-l
                else:
                    if a["dtype"]!=b["dtype"] or a["shape"]!=b["shape"] or H-L!=h-l:
                        raise ValueError(f"unexpected tensor layout change at {key}")
                    actual=digest_span(dst,H-L)
                    counts["unchanged"]+=1
                    counts["unchanged_bytes"]+=H-L
                if expected!=actual:
                    raise ValueError(f"decoded bytes differ at {key}")
                fingerprint.update(key.encode()+b"\0"+actual)
    if seen != mapping.keys() or counts["codes"]!=726 or counts["scales"]!=726:
        raise ValueError("incomplete checkpoint")
    if candidate["metadata"]["total_size"]-original["metadata"]["total_size"] != converted_bytes-source_bytes:
        raise ValueError("incorrect index payload size")
    for f in base.iterdir():
        if f.name not in shards and f.name != INDEX and f.read_bytes() != (packed/f.name).read_bytes():
            raise ValueError(f"ancillary file differs: {f.name}")
    return dict(**counts, compressed_dense_bytes=converted_bytes,
                original_distribution_bytes=sum(p.stat().st_size for p in base.iterdir()),
                distribution_bytes=sum(p.stat().st_size for p in packed.iterdir()),
                named_tensor_sha256=fingerprint.hexdigest())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("packed",type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.base,args.packed),indent=2))
