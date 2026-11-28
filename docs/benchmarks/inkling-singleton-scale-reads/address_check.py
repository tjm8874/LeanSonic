"""Count 32-byte sectors per source-level warp instruction, before cache reuse."""
import json
import struct


def count_sectors():
    result = dict(weight=0, prior_scale=0, pair_scale=0, staged_scale=0, permuted_scale=0, aligned_scale=0)
    unique = set()
    for warp in range(16):
        for step in range(5):
            weights, prior, pair = set(), [set(), set()], [set(), set()]
            permuted, aligned = [set(), set()], set()
            for lane in range(32):
                physical = (warp & 8) * 2 + lane // 2
                r = (physical & 16) + (physical & 7) * 2 + ((physical >> 3) & 1)
                u = (warp & 7) * 2 + (lane & 1) + step * 16
                if u >= 72:
                    continue
                word = (u // 2 * 256 + physical) * 2 + u % 2
                weights.add(word * 16 // 32)
                record = word // 2
                aligned.add(record * 4 // 32)
                for high in range(2):
                    permuted[high].add((record * 3 // 4 + high) // 8)
                    byte = 108 * r + 3 * (u // 2)
                    prior[high].add((byte // 4 + high) // 8)
                    pair[high].add(((108 * r * 8 + u * 12) // 32 + high) // 8)
                    unique.add((byte // 4 + high) // 8)
            result["permuted_scale"] += sum(map(len, permuted))
            result["aligned_scale"] += len(aligned)
            result["weight"] += len(weights)
            result["prior_scale"] += sum(map(len, prior))
            result["pair_scale"] += sum(map(len, pair))
    for offset, count in [(0, 512), (512, 352)]:
        for start in range(offset, offset + count, 32):
            result["staged_scale"] += len({i // 8 for i in range(start, start + 32)})
    result["prior_scale_unique_including_guard"] = len(unique)
    return result


def exact_half_scales():
    def f32(bits):
        return struct.unpack("<f", struct.pack("<I", bits))[0]
    for field in range(64):
        old = f32((64 + field) << 20) * f32(247 << 23) * 0.5
        new = f32((127 << 23) + (field << 20))
        assert struct.pack("<f", old) == struct.pack("<f", new)
    # Each uint4 consumes twelve consecutive bits. Exhaust every two-code
    # value and every attainable alignment against the original four-code field.
    for u in range(8):
        pair_bit = 12 * u
        old_bit = 24 * (u // 2)
        for codes in range(4096):
            payload = (0xB1A70DCCEF9977FFADF0675CF & ~(4095 << pair_bit)) | (codes << pair_bit)
            old = (payload >> old_bit) >> (12 * (u % 2))
            word = (payload >> (pair_bit // 32 * 32)) & ((1 << 64) - 1)
            new = word >> (pair_bit % 32)
            assert old & 4095 == new & 4095 == codes
    return dict(half_scale_codes=64, pair_value_alignment_cases=8 * 4096)


if __name__ == "__main__":
    print(json.dumps(dict(sectors=count_sectors(), exact=exact_half_scales()), indent=2))
