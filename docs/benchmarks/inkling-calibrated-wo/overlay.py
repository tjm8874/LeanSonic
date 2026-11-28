"""Replace native W_o codes in a compact pack and optionally update their fitted scales."""

import argparse
import json
import shutil
import struct
from pathlib import Path

from io_utils import SHARD, manifest, read_header, transfer

parser = argparse.ArgumentParser(description=__doc__)
for label in ("parent", "frames", "dest"):
    parser.add_argument(label, type=Path)
parser.add_argument("--replace-scales", action="store_true")
args = parser.parse_args()
parent, frames, dest = args.parent, args.frames, args.dest
dest.mkdir()
with (parent / SHARD).open("rb") as source:
    base, header = read_header(source)
    keys = sorted(
        (k for k in header if k != "__metadata__"),
        key=lambda k: header[k]["data_offsets"][0],
    )
    new = {"__metadata__": header["__metadata__"]} if "__metadata__" in header else {}
    position = 0
    replacements = {}
    identical_scales = 0
    for i in range(24):
        name = f"model.llm.layers.{i}.attn.wo_ud.weight.q8_64"
        a, b = header[name + ".scales.dict_v1"]["data_offsets"]
        source.seek(base + a)
        scale_file = frames / f"{i}.dict"
        if source.read(b - a) == scale_file.read_bytes():
            identical_scales += 1
        elif args.replace_scales:
            replacements[name + ".scales.dict_v1"] = scale_file
        else:
            raise ValueError(f"scale mismatch at {i}")
        replacements[name + ".codes.rans_v1"] = frames / f"{i}.rans"
    for k in keys:
        t = header[k]
        a, b = t["data_offsets"]
        size = b - a
        assert position % 8 == a % 8
        if k in replacements:
            size = replacements[k].stat().st_size
            assert size % 8 == 0 and t["dtype"] == "U8"
            t = dict(t, shape=[size])
        new[k] = dict(t, data_offsets=[position, position + size])
        position += size
    raw = json.dumps(new, separators=(",", ":"), ensure_ascii=False).encode()
    raw += b" " * (-len(raw) % 8)
    hashes = {}
    with (dest / SHARD).open("xb") as out:
        out.write(struct.pack("<Q", len(raw)))
        out.write(raw)
        for k in keys:
            if k in replacements:
                f = replacements[k]
                with f.open("rb") as src:
                    hashes[k] = transfer(src, f.stat().st_size, out)
            else:
                a, b = header[k]["data_offsets"]
                source.seek(base + a)
                hashes[k] = transfer(source, b - a, out)
with (dest / SHARD).open("rb") as src:
    offset, h = read_header(src)
    assert h == new
    for k in keys:
        a, b = h[k]["data_offsets"]
        src.seek(offset + a)
        assert transfer(src, b - a) == hashes[k]
tok = Path("tiktoken/tokenizer.model")
(dest / tok.parent).mkdir()
shutil.copyfile(parent / tok, dest / tok)
assert (parent / tok).read_bytes() == (dest / tok).read_bytes()
files = manifest(dest)
print(
    json.dumps(
        {
            "files": files,
            "size": sum(v["bytes"] for v in files.values()),
            "retained_tensors": len(keys) - len(replacements),
            "changed_codes": 24,
            "identical_scale_frames": identical_scales,
        },
        indent=2,
    )
)
