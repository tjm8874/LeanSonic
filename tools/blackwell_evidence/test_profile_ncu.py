"""Offline checks for the linked CUDA event and Nsight Compute records."""
import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

import collect
import compare_ncu
import profile_ncu as ncu


class Counters(unittest.TestCase):
    def test_links_and_units(self):
        for model in ("pro_5000", "pro_4500", "5070_ti", "5060_ti"):
            folder = collect.ROOT / "evidence"
            source, = folder.glob(f"strided_blackwell_rtx_{model}_*_20261215T*.v1.json")
            ref = json.loads(source.read_text())
            data = json.loads((folder / f"ncu_{ref['bundleId']}.v1.json").read_text())
            self.assertEqual(data["sourceBundleId"], ref["bundleId"])
            for k in ("gpu", "driverVersion", "cubinSha256", "executableSha256"):
                self.assertEqual(data[k], ref["environment"][k])
            self.assertEqual(data["executableSha256"], ncu.PROBE_SHA)
            self.assertNotIn("GPU-", json.dumps(data))
            expected = {e["evidenceId"]: (i, e["values"]) for i, g in ncu.batches(ref).items() for e in g}
            self.assertEqual(len(data["samples"]), 21)
            self.assertEqual(len({r["evidenceId"] for r in data["samples"]}), 21)
            for record in data["samples"]:
                invocation, v = expected.pop(record["sourceEvidenceId"])
                self.assertEqual(record["invocation"], invocation)
                for key in ("kernel", "shape", "pressureBytes"):
                    self.assertEqual(record[key], v[key])
                self.assertEqual(set(record["metrics"]), set(ncu.METRICS))
                rejected = record["rejectedRatios"]
                self.assertEqual(set(rejected), {k for k, v in record["metrics"].items() if v is None})
                for key, value in record["metrics"].items():
                    if key.endswith(".sum"):
                        self.assertIsInstance(value, int)
                        self.assertGreaterEqual(value, 0)
                    elif value is None:
                        self.assertGreater(rejected[key], 100)
                    else:
                        self.assertTrue(0 <= value <= 100)
            self.assertFalse(expected)
            changed = copy.deepcopy(ref)
            changed["method"]["warmupLaunches"] += 1
            with self.assertRaises(ValueError):
                ncu.batches(changed)

    def test_four_way_join(self):
        folder = collect.ROOT / "evidence"
        paths = []
        for model in ("pro_5000", "pro_4500", "5070_ti", "5060_ti"):
            path, = folder.glob(f"ncu_blackwell_rtx_{model}_*_20261215T*.v1.json")
            paths.append(path)
        profiles, tables = compare_ncu.load(paths)
        report = (collect.ROOT / "docs/benchmarks/blackwell_four_gpu_ncu_20261215.md").read_text()
        self.assertIn(compare_ncu.markdown(profiles, tables), report)
        rows = list(compare_ncu.csv_rows(profiles, tables))
        self.assertEqual(len(rows), 85)
        self.assertEqual(len({r[8] for r in rows[1:]}), 84)
        self.assertTrue(all(len(r) == 30 for r in rows))
        sources = [json.loads(p.with_name(p.name.replace("ncu_", "strided_", 1)).read_text())
                   for p in paths]
        profiles[1]["samples"].reverse()
        self.assertEqual(compare_ncu.align(profiles, sources), tables)
        for field, value in (("driverVersion", "wrong"), ("ncuOptions", []), ("samples", [])):
            bad = copy.deepcopy(profiles)
            bad[1][field] = value
            with self.assertRaises(ValueError):
                compare_ncu.align(bad, sources)
        profiles[1]["samples"][0]["pressureBytes"] = 0
        with self.assertRaisesRegex(ValueError, "Wrong launch"):
            compare_ncu.align(profiles, sources)

    def test_csv_rejects_invalid_launch_and_quarantines_bad_ratios(self):
        keys = ["ID", "Kernel Name", "CC", "launch__grid_dim_x", "launch__grid_dim_y",
                "launch__grid_dim_z", "launch__block_dim_x", "launch__block_dim_y",
                "launch__block_dim_z", *ncu.METRICS]
        units = [""] * 9 + ["byte", "byte", "sector", "sector"] + ["%"] * (len(ncu.METRICS) - 4)
        row = ["0", "kernel", "12.0", "4", "1", "1", "32", "1", "1"] + ["0"] * len(ncu.METRICS)
        key = "lts__t_sector_hit_rate.pct"
        row[keys.index(key)] = "100.20"
        group = [dict(evidenceId="id", values=dict(kernel="kernel", threads=32, grid=[4, 1, 1]))]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.csv"
            with path.open("w", newline="") as f:
                csv.writer(f).writerows([["==PROF== progress"], keys, units, row])
            result = ncu.read_metrics(path, group)["id"]
            self.assertIsNone(result["metrics"][key])
            self.assertEqual(result["rejectedRatios"][key], 100.2)
            group[0]["values"]["grid"][0] += 1
            with self.assertRaisesRegex(ValueError, "Launch mismatch"):
                ncu.read_metrics(path, group)


if __name__ == "__main__":
    unittest.main()
