"""Independent replay and arithmetic checks on the Lean report."""
import copy
import csv
import json
import unittest

import export_lean
import resource_evidence as res


class Resources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = export_lean.load()

    def test_resource_snapshot(self):
        self.assertEqual(res.render(), res.DEST.read_text())
        with (res.ROOT / "docs/benchmarks/blackwell_floors_20261215.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 84)
        table = {r["timing_id"]: r for r in rows}
        for sku, source in zip(export_lean.SNAPSHOT, self.sources, strict=True):
            data = json.loads(res.filename(source).read_text())
            prior = json.loads((res.ROOT / "evidence" / ("ncu_" + source["bundleId"] + ".v1.json")).read_text())
            old_reads = {s["sourceEvidenceId"]: s["metrics"]["dram__bytes_op_read.sum"]
                         for s in prior["samples"]}
            for key, sample in data["samples"].items():
                result = table.pop(key)
                self.assertEqual(result["sku"], sku)
                self.assertEqual(result["resource_id"], "resources_" + key)
                self.assertEqual(result["kernel"], sample["kernel"])
                self.assertEqual(result["shape"], "x".join(map(str, sample["shape"])))
                self.assertEqual(result["protocol"], "after-write-128mib" if sample["pressureBytes"] else "repeated")
                counts = dict(zip(data["columns"], map(min, zip(*sample["launches"]))))
                reads = "dram__bytes_op_read.sum"
                counts[reads] = min(counts[reads], old_reads[key])
                demand = {}
                for name, peak in data["peaks"].items():
                    if name.startswith("sm__pipe_tensor_cycles_active"):
                        continue
                    dram = name.startswith("dram__")
                    metric = "dram__bytes_op_read.sum" if dram else name.removesuffix(".peak_sustained")
                    rate = peak * data["maxMemoryMHz" if dram else "maxSmMHz"]
                    demand[metric] = (counts[metric] * 1000000 + rate - 1) // rate
                self.assertEqual(max(demand.values()), int(result["binary_ps"]))
                for mode in ("algorithm", "binary"):
                    bound = int(result[mode + "_ps"])
                    median = int(result["median_ps"])
                    self.assertTrue(0 < bound <= int(result["best_ps"]) <= median)
                    self.assertEqual(int(result[mode + "_bps"]), bound * 10000 // median)
                    self.assertEqual(int(result[mode + "_gap_ps"]), median - bound)
                    self.assertEqual(result[mode + "_excludes_2x"], str(2 * bound > median).lower())
        self.assertFalse(table)

    def test_reject_incompatible_evidence(self):
        sku = next(iter(export_lean.SNAPSHOT))
        source = self.sources[0]
        original = json.loads(res.filename(source).read_text())
        for key, value in [("maxSmMHz", 1), ("gpu", "wrong"), ("maxMemoryMHz", 0),
                           ("capturedUtc", original["capturedUtc"][:1] * 3)]:
            with self.assertRaises(ValueError):
                res.project(sku, source, dict(original, **{key: value}))
        for key, value in [("invocation", 99), ("launches", []), ("shape", [42])]:
            bad = copy.deepcopy(original)
            next(iter(bad["samples"].values()))[key] = value
            with self.assertRaises(ValueError):
                res.project(sku, source, bad)
        bad = copy.deepcopy(original)
        next(iter(bad["samples"].values()))["launches"][0][bad["columns"].index("gpu__time_duration.sum")] = 1
        with self.assertRaisesRegex(ValueError, "contradicts"):
            res.project(sku, source, bad)
