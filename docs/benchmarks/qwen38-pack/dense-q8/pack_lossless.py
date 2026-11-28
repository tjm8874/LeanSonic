"""Package a native Q8 checkpoint with checksummed Zstandard code and scale planes."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile

from pack import INDEX, projections, read_header

FRAME = struct.Struct("<8sIII")
CODES = b"Q8ZC0001"
SCALES = b"Q8ZS0001"


def encode(raw, shape, kind, encoder):
    data = raw if kind == CODES else raw[::2] + raw[1::2]
    frame = encoder.compress(data)
    head = FRAME.pack(kind, *shape, len(frame))
    return head + frame + bytes(-(len(head) + len(frame)) % 8)


def copy_span(source, target, size):
    while size:
        block = source.read(min(size, 4 << 20))
        if not block:
            raise EOFError("short safetensors payload")
        target.write(block)
        size -= len(block)


def rewrite_shard(source, dest, selected, work, encoder):
    with source.open("rb") as src:
        header, start = read_header(src)
        new_header = {}
        if "__metadata__" in header:
            new_header["__metadata__"] = header.pop("__metadata__")
        offset = 0
        scratch = {}
        for key, info in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
            lo, hi = info["data_offsets"]
            size = hi - lo
            dtype, shape = info["dtype"], info["shape"]
            if key in selected:
                kind = selected[key]
                width = 1 if kind == CODES else 2
                if dtype != ("I8" if kind == CODES else "BF16") or len(shape) != 2 or size != width * shape[0] * shape[1]:
                    raise ValueError(f"invalid input plane {key}")
                src.seek(start + lo)
                raw = src.read(size)
                if len(raw) != size:
                    raise EOFError(key)
                packed = encode(raw, shape, kind, encoder)
                del raw
                scratch[key] = work / key
                scratch[key].write_bytes(packed)
                size = len(packed)
                dtype, shape = "U8", [size]
                del packed
            new_header[key] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + size])
            offset += size
        if scratch.keys() != selected.keys():
            raise ValueError(f"index/header mismatch in {source.name}")
        with dest.open("xb") as out:
            h = json.dumps(new_header, separators=(",", ":")).encode()
            h += b" " * (-len(h) % 64)
            out.write(struct.pack("<Q", len(h)))
            out.write(h)
            for key in new_header:
                if key == "__metadata__":
                    continue
                if key in scratch:
                    with scratch[key].open("rb") as plane:
                        shutil.copyfileobj(plane, out, 4 << 20)
                    scratch[key].unlink()
                else:
                    lo, hi = header[key]["data_offsets"]
                    src.seek(start + lo)
                    copy_span(src, out, hi - lo)
        return offset - sum(hi - lo for lo, hi in (v["data_offsets"] for v in header.values()))


def pack(base, dest):
    import zstandard

    manifest = json.loads((base / INDEX).read_bytes())
    if manifest["metadata"].get("leansonic_dense_format") != "symmetric-q8-group32-bf16":
        raise ValueError("expected a native signed Q8 package")
    if dest.exists() or dest.resolve().is_relative_to(base.resolve()):
        raise ValueError("choose a new sibling destination")
    by_shard = {}
    for prefix in sorted(projections(manifest["weight_map"])):
        for suffix, kind in [(".weight", CODES), (".scales", SCALES)]:
            key = prefix + suffix
            by_shard.setdefault(manifest["weight_map"][key], {})[key] = kind
    delta = 0
    encoder = zstandard.ZstdCompressor(level=3, write_checksum=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tmp = Path(temp)
        model = tmp / "model"
        model.mkdir()
        for f in sorted(base.iterdir()):
            if f.name == INDEX:
                continue
            if f.name in by_shard:
                delta += rewrite_shard(f, model / f.name, by_shard[f.name], tmp, encoder)
            else:
                os.link(f, model / f.name)
        manifest["metadata"]["total_size"] += delta
        manifest["metadata"]["leansonic_dense_format"] = "lossless-q8-zstd-v1"
        (model / INDEX).write_text(json.dumps(manifest, indent=2) + "\n")
        model.rename(dest)
    return dict(matrices=sum(map(len, by_shard.values())) // 2,
                tensor_payload_delta=delta, distribution_bytes=sum(f.stat().st_size for f in dest.iterdir()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(json.dumps(pack(args.base, args.dest), indent=2))
