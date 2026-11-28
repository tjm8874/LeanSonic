import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from pack_inkling_text import attention_matrices, pack


class PackInklingTextTest(unittest.TestCase):
    def test_copy_retained_tensors_and_metadata(self):
        header = {"__metadata__": {"format": "pt"}}
        for name, start in (("model.llm.embed.weight", 0), ("model.visual.proj", 4),
                            ("model.llm.unembed.weight", 8)):
            header[name] = {"dtype": "BF16", "shape": [2], "data_offsets": [start, start + 4]}
        encoded = json.dumps(header).encode()
        encoded += b" " * (-len(encoded) % 8)
        original = struct.pack("<Q", len(encoded)) + encoded + b"aaaabbbbcccc"
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "source", Path(tmp) / "output"
            src.write_bytes(original)
            removed, saved = pack(src, dst)
            self.assertEqual(removed, 1)
            packed = dst.read_bytes()
            self.assertEqual(saved, len(original) - len(packed))
            offset = struct.unpack("<Q", packed[:8])[0] + 8
            self.assertEqual(offset % 8, 0)
            self.assertEqual(packed[offset:], b"aaaacccc")
            del header["model.visual.proj"]
            header["model.llm.unembed.weight"]["data_offsets"] = [4, 8]
            self.assertEqual(json.loads(packed[8:offset]), header)
            with self.assertRaises(FileExistsError):
                pack(src, dst)
            self.assertEqual(src.read_bytes(), original)
            self.assertEqual(dst.read_bytes(), packed)
            src.write_bytes(original[:-1])
            incomplete = Path(tmp) / "incomplete"
            with self.assertRaises(ValueError):
                pack(src, incomplete)
            self.assertFalse(incomplete.exists())

    @patch("pack_inkling_text.build_packer", return_value="inkling_pack_q8")
    def test_native_head_size_and_payload_order(self, _build):
        rows, padded_rows, dim = 200_058, 201_024, 2_304
        original_bytes = padded_rows * dim * 2
        code_bytes = rows * dim
        plane_bytes = code_bytes + rows * (dim // 64) * 4
        header = {
            "model.llm.embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            "model.llm.unembed.weight": {
                "dtype": "BF16", "shape": [padded_rows, dim], "data_offsets": [2, 2 + original_bytes]},
            "tail": {"dtype": "U8", "shape": [2], "data_offsets": [2 + original_bytes, 4 + original_bytes]},
        }
        encoded = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "source", Path(tmp) / "packed"
            with src.open("wb") as f:
                f.write(struct.pack("<Q", len(encoded)) + encoded + b"AAHH")
                f.seek(original_bytes - 2, 1)
                f.write(b"ZZ")

            def emit_planes(args, *, check, stdin, stdout):
                self.assertEqual(stdin.read(2), b"HH")
                stdout.write(b"C")
                stdout.seek(plane_bytes - 2, 1)
                stdout.write(b"S")

            with patch("pack_inkling_text.subprocess.run"):
                with self.assertRaisesRegex(ValueError, "payload length"):
                    pack(src, dst, prepack_head=True)
            self.assertFalse(dst.exists())
            with patch("pack_inkling_text.subprocess.run", side_effect=emit_planes):
                removed, saved = pack(src, dst, prepack_head=True)
            self.assertEqual(removed, 0)
            self.assertEqual(saved, src.stat().st_size - dst.stat().st_size)
            with dst.open("rb") as f:
                size, = struct.unpack("<Q", f.read(8))
                output = json.loads(f.read(size))
                self.assertNotIn("model.llm.unembed.weight", output)
                self.assertEqual(output["leansonic.unembed_q8_64.codes"]["data_offsets"], [2, 2 + code_bytes])
                self.assertEqual(output["leansonic.unembed_q8_64.scales"]["data_offsets"], [2 + code_bytes, 2 + plane_bytes])
                self.assertEqual(f.read(3), b"AAC")
                f.seek(-3, 2)
                self.assertEqual(f.read(), b"SZZ")

    def test_packed_and_incompressible_scales_keep_following_tensor_aligned(self):
        catalog = {"expert.a": ("U8", [256]), "expert.b": ("U8", [256])}
        records = [("model.llm.embed.weight", "BF16", [1], b"EE"),
                   ("model.llm.unembed.weight", "BF16", [1], b"HH"),
                   ("expert.a", "U8", [256], bytes([110] * 255 + [4])),
                   ("expert.b", "U8", [256], bytes(range(256))),
                   ("tail", "F32", [1], b"TAIL")]
        payload = bytearray()
        header = {}
        for name, dtype, shape, data in records:
            start = len(payload)
            payload.extend(data)
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
        encoded = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as tmp, patch("pack_inkling_text.expert_scale_tensors", return_value=catalog):
            src, dst = Path(tmp) / "source", Path(tmp) / "packed"
            src.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
            removed, saved = pack(src, dst, prepack_scales=True)
            self.assertEqual(removed, 0)
            self.assertEqual(saved, src.stat().st_size - dst.stat().st_size)
            with dst.open("rb") as f:
                h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
                data = f.read()
            self.assertNotIn("expert.a", h)
            a, b = h["expert.a.range_v1"]["data_offsets"]
            self.assertEqual((h["expert.a.range_v1"]["shape"], data[a:a+2]), ([56], bytes([1, 110])))
            self.assertEqual(data[a+16:b], bytes(31) + bytes([128, 4]) + bytes(7))
            a, b = h["expert.b"]["data_offsets"]
            self.assertEqual(data[a:b], bytes(range(256)))
            self.assertEqual(data[b:], b"TAIL")
            self.assertEqual(b % 4, 0)

    def test_prefix_embedding_conversion_and_padding(self):
        raw = bytes([42, 63]) * 256
        data = raw + b"HEAD"
        header = {"model.llm.embed.weight": {"dtype": "BF16", "shape": [8, 32], "data_offsets": [0, len(raw)]},
                  "model.llm.unembed.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [len(raw), len(data)]}}
        encoded = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as tmp, patch("pack_inkling_text.EMBED_SHAPE", [8, 32]):
            src, dst = Path(tmp) / "source", Path(tmp) / "packed"
            src.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
            removed, saved = pack(src, dst, prepack_embedding=True)
            self.assertEqual((removed, saved), (0, src.stat().st_size - dst.stat().st_size))
            with dst.open("rb") as f:
                h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
                payload = f.read()
            self.assertNotIn("model.llm.embed.weight", h)
            self.assertEqual(h["model.llm.embed.weight.prefix_v1"]["shape"], [328])
            self.assertEqual(payload, struct.pack("<I", 320) + bytes([42])*256 + bytes(68) + b"HEAD")

    def test_rare_embedding_values_keep_raw_tensor_and_conflicts_do_not_publish(self):
        raw = bytes(range(64))
        header = {"model.llm.embed.weight": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64]},
                   "model.llm.unembed.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [64, 68]}}
        with tempfile.TemporaryDirectory() as tmp, patch("pack_inkling_text.EMBED_SHAPE", [4, 8]):
            src, dst = Path(tmp) / "source", Path(tmp) / "raw"
            def write_source(extra=b""):
                encoded = json.dumps(header).encode()
                src.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw + b"HEAD" + extra)
            write_source()
            pack(src, dst, prepack_embedding=True)
            with dst.open("rb") as f:
                info = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
                self.assertEqual(info["model.llm.embed.weight"], header["model.llm.embed.weight"])
                self.assertEqual(f.read(), raw + b"HEAD")
            header["model.llm.embed.weight.prefix_v1"] = {"dtype": "U8", "shape": [8], "data_offsets": [68, 76]}
            write_source(bytes(8))
            other = Path(tmp) / "conflict"
            with self.assertRaisesRegex(ValueError, "ambiguous Inkling input embedding"):
                pack(src, other, prepack_embedding=True)
            self.assertFalse(other.exists())

    def test_entropy_scales_choose_each_plane_and_reject_collisions(self):
        scales = {"s13": ("F8_E4M3", [1024]), "s2": ("U8", [256])}
        payload = b"EEHH" + bytes([43]) * 1024 + bytes(range(256)) + b"TAIL"
        header = {
            "model.llm.embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            "model.llm.unembed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
            "s13": {"dtype": "F8_E4M3", "shape": [1024], "data_offsets": [4, 1028]},
            "s2": {"dtype": "U8", "shape": [256], "data_offsets": [1028, 1284]},
            "tail": {"dtype": "F32", "shape": [1], "data_offsets": [1284, 1288]},
        }
        with tempfile.TemporaryDirectory() as tmp, patch("pack_inkling_text.expert_scale_tensors", return_value=scales):
            src, dst = Path(tmp) / "source", Path(tmp) / "packed"
            def write_input():
                encoded = json.dumps(header).encode()
                src.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
            write_input()
            pack(src, dst, entropy_scales=True)
            with dst.open("rb") as f:
                out = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
                result = f.read()
            self.assertEqual(out["s13.rans_v1"]["shape"], [536])
            self.assertNotIn("s13", out)
            self.assertEqual(result[out["s2"]["data_offsets"][0]:], bytes(range(256)) + b"TAIL")
            for suffix in (".range_v1", ".rans_v1"):
                header["s13" + suffix] = {"dtype": "U8", "shape": [0], "data_offsets": [1288, 1288]}
                write_input()
                bad = Path(tmp) / ("bad" + suffix)
                with self.assertRaisesRegex(ValueError, "conflicting source expert scales"):
                    pack(src, bad, entropy_scales=True)
                self.assertFalse(bad.exists())
                del header["s13" + suffix]

    def test_expert_encoding_is_optional_per_matrix(self):
        weights = {"mx.a": [1024], "mx.b": [256]}
        data = b"EEHH" + bytes([63])*1024 + bytes(range(256)) + b"TAIL"
        header = {
            "model.llm.embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            "model.llm.unembed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
            "mx.a": {"dtype": "F8_E4M3", "shape": [1024], "data_offsets": [4, 1028]},
            "mx.b": {"dtype": "F8_E4M3", "shape": [256], "data_offsets": [1028, 1284]},
            "end": {"dtype": "F32", "shape": [1], "data_offsets": [1284, 1288]}}
        for option, dtype in [("prepack_mxfp8", "F8_E4M3"), ("prepack_nvfp4", "U8")]:
            header["mx.a"]["dtype"] = header["mx.b"]["dtype"] = dtype
            with tempfile.TemporaryDirectory() as tmp, patch("pack_inkling_text.expert_weight_shapes", return_value=weights):
                src, dst = Path(tmp)/"src", Path(tmp)/"dst"
                encoded = json.dumps(header).encode()
                src.write_bytes(struct.pack("<Q",len(encoded)) + encoded + data)
                pack(src, dst, **{option: True})
                with dst.open("rb") as f:
                    new = json.loads(f.read(struct.unpack("<Q",f.read(8))[0]))
                    payload = f.read()
                self.assertNotIn("mx.a", new)
                self.assertEqual(new["mx.a.rans_v1"]["shape"], [536])
                self.assertEqual(new["mx.b"]["dtype"], dtype)
                self.assertEqual(payload[540:], bytes(range(256)) + b"TAIL")

    def test_bf16_controls_preserve_raw_and_use_planes_when_smaller(self):
        shapes = {"router": [32, 128], "tiny": [1, 32]}
        raw = b"EEHH" + bytes([0x91, 0x3f]) * 4096 + bytes(range(64))
        header = {
            "model.llm.embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            "model.llm.unembed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
            "router": {"dtype": "BF16", "shape": shapes["router"], "data_offsets": [4, 8196]},
            "tiny": {"dtype": "BF16", "shape": shapes["tiny"], "data_offsets": [8196, len(raw)]}}
        with tempfile.TemporaryDirectory() as tmp, patch("pack_inkling_text.control_weight_shapes", return_value=shapes):
            src, dst = Path(tmp)/"input", Path(tmp)/"output"
            encoded = json.dumps(header).encode()
            src.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw)
            pack(src, dst, compact_controls=True)
            with dst.open("rb") as f:
                out = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
                data = f.read()
            self.assertIn("router.bf16planes_v1", out)
            lo, hi = out["tiny"]["data_offsets"]
            self.assertEqual(data[lo:hi], bytes(range(64)))

    def test_neighbor_scales_choose_by_measured_bytes(self):
        planes = [("neighbor", bytes((col % 8) * 9 for _ in range(2048) for col in range(72))),
                  ("flat", bytes(72 * 128)), ("raw", bytes(range(72)))]
        blob = bytearray(b"EEHH")
        header = {"model.llm.embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
                  "model.llm.unembed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]}}
        shapes = {}
        for name, values in planes:
            rows = len(values) // 72
            shapes[name] = ("U8", [1, rows, 72])
            header[name] = {"dtype": "U8", "shape": [1, rows, 72],
                            "data_offsets": [len(blob), len(blob) + len(values)]}
            blob.extend(values)
        with tempfile.TemporaryDirectory() as tmp, patch("pack_inkling_text.expert_scale_tensors", return_value=shapes):
            src, dst = Path(tmp)/"input", Path(tmp)/"output"
            encoded = json.dumps(header).encode()
            src.write_bytes(struct.pack("<Q", len(encoded)) + encoded + blob)
            pack(src, dst, neighbor_scales=True)
            with dst.open("rb") as f:
                out = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
                data = f.read()
            self.assertIn("neighbor.neighbor_v1", out)
            self.assertIn("flat.rans_v1", out)
            lo, hi = out["raw"]["data_offsets"]
            self.assertEqual(data[lo:hi], bytes(range(72)))

    def test_contextual_nvfp4_encodes_only_profitable_expert_planes(self):
        large = bytes([0x80]) * 65536
        small = bytes(range(256))
        raw = b"EEHH" + large + small
        header = {
            "model.llm.embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            "model.llm.unembed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
            "nv.large": {"dtype": "U8", "shape": [len(large)], "data_offsets": [4, 4+len(large)]},
            "nv.small": {"dtype": "U8", "shape": [len(small)], "data_offsets": [4+len(large), len(raw)]},
        }
        shapes = {"nv.large": [len(large)], "nv.small": [len(small)]}
        with tempfile.TemporaryDirectory() as tmp, patch("pack_inkling_text.expert_weight_shapes", return_value=shapes):
            src, dst = Path(tmp)/"input", Path(tmp)/"output"
            encoded = json.dumps(header).encode()
            src.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw)
            with self.assertRaisesRegex(ValueError, "choose one NVFP4 code format"):
                pack(src, dst, prepack_nvfp4=True, contextual_nvfp4=True)
            pack(src, dst, contextual_nvfp4=True)
            with dst.open("rb") as f:
                h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
                data = f.read()
            self.assertNotIn("nv.large", h)
            self.assertLess(h["nv.large.nvctx_v1"]["shape"][0], len(large))
            lo, hi = h["nv.small"]["data_offsets"]
            self.assertEqual(data[lo:hi], small)

    def test_canonical_nvfp4_from_raw_and_both_frame_types(self):
        import random
        rng = random.Random(42)
        weights = bytes(rng.choices([0x08, 0x80, 0x88, 0, 0x18, 0x81, 0x10, 0x01], k=1 << 20))
        header = {
            "model.llm.embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            "model.llm.unembed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
            "expert": {"dtype": "U8", "shape": [len(weights)], "data_offsets": [4, 4 + len(weights)]},
        }
        with tempfile.TemporaryDirectory() as tmp, patch(
            "pack_inkling_text.expert_weight_shapes", return_value={"expert": [len(weights)]}
        ):
            src = Path(tmp) / "input"
            encoded = json.dumps(header).encode()
            src.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"EEHH" + weights)
            direct = Path(tmp) / "canonical"
            pack(src, direct, canonical_nvfp4_zeros=True)
            for option in ("prepack_nvfp4", "contextual_nvfp4", "canonical_nvfp4_zeros"):
                old = Path(tmp) / option
                repacked = Path(tmp) / (option + "-canonical")
                pack(src, old, **{option: True})
                pack(old, repacked, canonical_nvfp4_zeros=True)
                self.assertEqual(repacked.read_bytes(), direct.read_bytes())

    def test_q8_dictionary_from_bf16_and_native_are_identical(self):
        name = "projection.weight"
        prefix = name + ".q8_64."
        # A frequent scale compresses; 36 distinct scales in one short row expand.
        for blocks, use_dict in [([0x3f80] * 36, True), (list(range(0x3f80, 0x3fa4)), False)]:
            values = b"".join(struct.pack("<H", block) * 64 for block in blocks)
            header = {
                "model.llm.embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
                "model.llm.unembed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
                name: {"dtype": "BF16", "shape": [1, 2304], "data_offsets": [4, 4 + len(values)]},
            }
            with self.subTest(use_dict=use_dict), tempfile.TemporaryDirectory() as tmp, patch(
                "pack_inkling_text.attention_matrices", return_value={name: (1, 1, 2304, prefix)}
            ):
                src, raw, direct, staged = (Path(tmp) / n for n in ("src", "raw", "direct", "staged"))
                encoded = json.dumps(header).encode()
                src.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"EEHH" + values)
                pack(src, raw, prepack_attention=True)
                pack(src, direct, prepack_attention=True, compact_q8_scales=True)
                pack(raw, staged, compact_q8_scales=True)
                self.assertEqual(direct.read_bytes(), staged.read_bytes())
                with direct.open("rb") as f:
                    tensors = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
                self.assertEqual(prefix + "scales.dict_v1" in tensors, use_dict)
                self.assertEqual(prefix + "scales" in tensors, not use_dict)

    def test_compact_attention_preserves_bf16_and_rejects_mixed_representations(self):
        name = "model.llm.layers.0.attn.wq_du.weight"
        prefix = name + ".q8_64."
        with tempfile.TemporaryDirectory() as tmp, patch("pack_inkling_text.attention_matrices",
                return_value={name: (2, 2, 2304, prefix)}):
            folder = Path(tmp)
            source, output = folder / "source", folder / "output"
            raw = b"\x80\x3f" * 4608
            header = {
                "model.llm.embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
                "model.llm.unembed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
                name: {"dtype": "BF16", "shape": [2, 2304], "data_offsets": [4, 4 + len(raw)]},
            }

            def write(payload):
                encoded = json.dumps(header).encode()
                source.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)

            write(b"EEHH" + raw)
            pack(source, output, compact_bf16_attention=True)
            with output.open("rb") as f:
                encoded = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            self.assertNotIn(name, encoded)
            self.assertIn(name + ".bf16planes_v1", encoded)
            self.assertNotIn(prefix + "codes", encoded)
            self.assertLess(output.stat().st_size, source.stat().st_size)
            repeat = folder / "repeat"
            pack(output, repeat, compact_bf16_attention=True)
            self.assertEqual(output.read_bytes(), repeat.read_bytes())
            with self.assertRaisesRegex(ValueError, "choose either"):
                pack(source, folder / "mixed", compact_bf16_attention=True, prepack_attention=True)
            header[name + ".bf16planes_v1"] = {"dtype": "U8", "shape": [8],
                                              "data_offsets": [4 + len(raw), 12 + len(raw)]}
            write(b"EEHH" + raw + bytes(8))
            with self.assertRaisesRegex(ValueError, "conflicting BF16 attention"):
                pack(source, folder / "conflict", compact_bf16_attention=True)

    def test_existing_bf16_field_frame_is_preserved_and_ambiguous_frames_are_rejected(self):
        name = "model.llm.layers.0.attn.wq_du.weight"
        with tempfile.TemporaryDirectory() as tmp, patch("pack_inkling_text.attention_matrices",
                return_value={name: (2, 2, 2304, name + ".q8_64.")}):
            root = Path(tmp)
            src = root / "src"
            out = root / "out"
            header = {
                "model.llm.embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
                "model.llm.unembed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
                name + ".bf16fields_v1": {"dtype": "U8", "shape": [8], "data_offsets": [4, 12]},
            }

            def write(data):
                encoded = json.dumps(header).encode()
                src.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)

            write(bytes(12))
            pack(src, out, compact_bf16_attention=True)
            with out.open("rb") as stream:
                packed = json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0]))
                self.assertIn(name + ".bf16fields_v1", packed)
                self.assertEqual(stream.read(), bytes(12))
            header[name + ".bf16planes_v1"] = {"dtype": "U8", "shape": [8], "data_offsets": [12, 20]}
            write(bytes(20))
            with self.assertRaisesRegex(ValueError, "conflicting BF16 attention"):
                pack(src, root / "conflict", compact_bf16_attention=True)

    def test_entropy_q8_codes_and_scale_dictionary_compose_in_either_order(self):
        name = "projection.weight"
        prefix = name + ".q8_64."
        with tempfile.TemporaryDirectory() as tmp, patch("pack_inkling_text.attention_matrices",
                return_value={name: (1, 1, 2304, prefix)}):
            folder = Path(tmp)
            source = folder / "source"
            header = {
                "model.llm.embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
                "model.llm.unembed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
                name: {"dtype": "BF16", "shape": [1, 2304], "data_offsets": [4, 4612]},
            }
            encoded = json.dumps(header).encode()
            source.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"EEHH" + bytes(4608))
            raw, direct = folder / "raw", folder / "direct"
            pack(source, raw, prepack_attention=True)
            pack(source, direct, prepack_attention=True, compact_q8_scales=True, compact_q8_codes=True)
            for first, second in (("compact_q8_codes", "compact_q8_scales"), ("compact_q8_scales", "compact_q8_codes")):
                intermediate, output = folder / first, folder / (first + "-complete")
                pack(raw, intermediate, **{first: True})
                pack(intermediate, output, **{second: True})
                self.assertEqual(direct.read_bytes(), output.read_bytes())
            with direct.open("rb") as f:
                tensors = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            self.assertIn(prefix + "codes.rans_v1", tensors)
            self.assertIn(prefix + "scales.dict_v1", tensors)
            # Duplicate raw and encoded representations must never be published.
            conflict = folder / "conflict"
            with raw.open("rb") as f:
                old = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
                data = f.read()
            noisy, fallback = folder / "noisy", folder / "fallback"
            code_start, code_end = old[prefix + "codes"]["data_offsets"]
            noisy_data = data[:code_start] + bytes(range(256)) * 9 + data[code_end:]
            encoded = json.dumps(old, separators=(",", ":")).encode()
            encoded += b" " * (-len(encoded) % 8)
            noisy.write_bytes(struct.pack("<Q", len(encoded)) + encoded + noisy_data)
            pack(noisy, fallback, compact_q8_codes=True)
            self.assertEqual(fallback.read_bytes(), noisy.read_bytes())
            old[prefix + "codes.rans_v1"] = {"dtype": "U8", "shape": [8], "data_offsets": [len(data), len(data)+8]}
            encoded = json.dumps(old).encode()
            conflict.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data + bytes(8))
            with self.assertRaisesRegex(ValueError, "conflicting native Q8"):
                pack(conflict, folder / "bad-output", compact_q8_codes=True)
            self.assertFalse((folder / "bad-output").exists())

    def test_attention_projection_catalog(self):
        matrices = attention_matrices()
        self.assertEqual(len(matrices), 176)
        self.assertEqual(matrices["model.llm.layers.0.attn.wo_ud.weight"][:3], (2304, 2304, 3072))
        for layer in range(24):
            for key in ("k_sconv", "v_sconv"):
                name = f"model.llm.layers.{layer}.attn.{key}.weight_proj"
                if layer in (5, 11, 17, 23):
                    self.assertEqual(matrices[name][:3], (32, 32, 2304))
                else:
                    self.assertNotIn(name, matrices)

    def test_missing_projection_does_not_publish_a_shard(self):
        header = {
            "model.llm.embed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            "model.llm.unembed.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
        }
        encoded = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "source", Path(tmp) / "output"
            source.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(4))
            with self.assertRaisesRegex(ValueError, "missing source projection"):
                pack(source, output, prepack_attention=True)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
