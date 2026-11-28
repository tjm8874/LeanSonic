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
BLOCKED = b"Q8BC0001"
BLOCK_BYTES = 4 << 20
LARGE_CODES = {"language_model.model.embed_tokens.weight", "language_model.lm_head.weight"}


def encode(raw, shape, kind, encoder):
    data = raw if kind == CODES else raw[::2] + raw[1::2]
    frame = encoder.compress(data)
    head = FRAME.pack(kind, *shape, len(frame))
    return head + frame + bytes(-(len(head) + len(frame)) % 8)


def block_existing_plane(stored, encoder):
    import zstandard

    tag, rows, cols, length = FRAME.unpack_from(stored)
    frame = stored[FRAME.size:FRAME.size + length]
    if (tag != CODES or len(stored) != (FRAME.size + length + 7) // 8 * 8
        or any(stored[FRAME.size + length:]) or not zstandard.get_frame_parameters(frame).has_checksum
        or zstandard.frame_content_size(frame) != rows * cols):
        raise ValueError("invalid source Q8 frame")
    data = zstandard.ZstdDecompressor().decompress(frame, allow_extra_data=False)
    blocks = [encoder.compress(memoryview(data)[i:i + BLOCK_BYTES]) for i in range(0, len(data), BLOCK_BYTES)]
    index = b"".join(struct.pack("<I", len(b)) for b in blocks)
    size = len(index) + sum(map(len, blocks))
    header = FRAME.pack(BLOCKED, rows, cols, size)
    return b"".join([header, index, *blocks, bytes(-(len(header) + size) % 8)])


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
                src.seek(start + lo)
                raw = src.read(size)
                if len(raw) != size:
                    raise EOFError(key)
                if kind == BLOCKED:
                    if dtype != "U8" or shape != [size]:
                        raise ValueError(f"expected a packed plane for {key}")
                    packed = block_existing_plane(raw, encoder)
                else:
                    width = 1 if kind == CODES else 2
                    if dtype != ("I8" if kind == CODES else "BF16") or len(shape) != 2 or size != width * shape[0] * shape[1]:
                        raise ValueError(f"invalid input plane {key}")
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


def pack(base, dest, block_large_codes=False):
    import zstandard

    manifest = json.loads((base / INDEX).read_bytes())
    source_format = "lossless-q8-zstd-v1" if block_large_codes else "symmetric-q8-group32-bf16"
    if manifest["metadata"].get("leansonic_dense_format") != source_format:
        raise ValueError(f"expected input format {source_format}")
    if dest.exists() or dest.resolve().is_relative_to(base.resolve()):
        raise ValueError("choose a new sibling destination")
    by_shard = {}
    if block_large_codes:
        for key in LARGE_CODES:
            by_shard.setdefault(manifest["weight_map"][key], {})[key] = BLOCKED
    else:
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
        manifest["metadata"]["leansonic_dense_format"] = ("lossless-q8-blocks-v1" if block_large_codes else "lossless-q8-zstd-v1")
        (model / INDEX).write_text(json.dumps(manifest, indent=2) + "\n")
        model.rename(dest)
    return dict(matrices=len(LARGE_CODES) if block_large_codes else sum(map(len, by_shard.values())) // 2,
                tensor_payload_delta=delta, distribution_bytes=sum(f.stat().st_size for f in dest.iterdir()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--block-large-codes", action="store_true", help="repack the embedding and LM head of an existing lossless Q8 directory")
    args = parser.parse_args()
    print(json.dumps(pack(args.base, args.dest, args.block_large_codes), indent=2))
