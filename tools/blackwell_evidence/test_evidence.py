"""Offline regression checks. Run with python3 -B -m unittest discover -s tools/blackwell_evidence."""
import copy
import json
import re
import unittest

import collect
import compare


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {}
        for model in ("pro_5000", "pro_4500", "5070_ti", "5060_ti"):
            pattern = f"blackwell_rtx_{model}_*gb_cc120_drv13020_20261215T*.v1.json"
            path, = (collect.ROOT / "evidence").glob(pattern)
            cls.data[model] = json.loads(path.read_text())

    def test_scoped_bundles(self):
        ids = set()
        for model, data in self.data.items():
            collect.validate(data)
            env = data["environment"]
            self.assertIn("RTX " + model.replace("_", " ").upper(), env["gpu"].upper())
            self.assertIsNone(data["method"]["observedDramBytes"])
            self.assertTrue(data["checks"]["memcheck"].startswith("0 errors"))
            self.assertEqual(data["checks"]["ncu"], "ERR_NVGPUCTRPERM")
            self.assertNotIn("GPU-", json.dumps(data))
            for e in data["evidence"]:
                self.assertNotIn(e["evidenceId"], ids)
                ids.add(e["evidenceId"])
                self.assertEqual(e["scope"]["skuId"], f"rtx_{model}_{round(env['memoryMiB']/1024)}gb_cc120")
                self.assertEqual(e["scope"]["driverApiVersion"], env["driverApiVersion"])
            attrs = data["evidence"][0]["values"]
            self.assertEqual(attrs["MAX_BLOCKS_PER_MULTIPROCESSOR"], 24)
            for e in data["evidence"][1:]:
                v = e["values"]
                if "kernel" not in v:
                    continue
                blocks = v["occupancyApiMaxBlocksPerSM"]
                self.assertGreater(blocks, 0)
                self.assertLessEqual(blocks, attrs["MAX_BLOCKS_PER_MULTIPROCESSOR"])
                self.assertLessEqual(blocks*v["threads"], attrs["MAX_THREADS_PER_MULTIPROCESSOR"])
                smem = v["staticSmemBytes"] + v["dynamicSmemBytes"] + attrs["RESERVED_SHARED_MEMORY_PER_BLOCK"]
                self.assertLessEqual(blocks*smem, attrs["MAX_SHARED_MEMORY_PER_MULTIPROCESSOR"])

    def test_table_matches_bundles(self):
        text = (collect.ROOT / "docs/benchmarks/blackwell_four_gpu_20261215.md").read_text()
        self.assertIn(compare.markdown(list(self.data.values())), text)

    def test_reject_mixed_builds_and_shapes(self):
        for section, key in [("environment", "cubinSha256"), ("method", "abbaRounds"),
                             ("kernel", "threads"), ("kernel", "grid"), ("kernel", "shape")]:
            a, b = copy.deepcopy(list(self.data.values())[:2])
            obj = b["evidence"][3]["values"] if section == "kernel" else b[section]
            obj[key] = [999]
            with self.assertRaises(ValueError):
                compare.match([a, b])

    def test_compare_by_case_not_position(self):
        a, b = copy.deepcopy(list(self.data.values())[:2])
        expected = compare.markdown([a, b])
        b["evidence"][1:] = reversed(b["evidence"][1:])
        self.assertEqual(compare.markdown([a, b]), expected)

    def test_lean_estimates_derived_from_copy(self):
        lean = (collect.ROOT / "spec/LeanSonic/Core/Hypotheses.lean").read_text()
        for model, data in self.data.items():
            ev, = [e for e in data["evidence"] if e["values"].get("copy") == "D2D"]
            name = model.title().replace("_", "")
            block = re.search(rf"def rtx{name}D2dEstimate20261215 : BandwidthEstimate :=[^}}]+}}", lean)[0]
            self.assertIn(f'evidenceId := "{ev["evidenceId"]}"', block)
            self.assertIn(f'skuId := "{ev["scope"]["skuId"]}"', block)
            v = ev["values"]
            self.assertEqual(v["bytes"], 256 << 20)
            self.assertIn(f'medianMBps := {round(2*v["bytes"]/v["medianUs"])}', block)

    def test_refuse_incomplete_or_corrupt_results(self):
        for field, value in [("samplesUs", [1]), ("medianUs", 1),
                             ("kernel", "wrong"), ("shape", [1, 1, 1])]:
            data = copy.deepcopy(self.data["5070_ti"])
            data["evidence"][1]["values"][field] = value
            with self.assertRaises(ValueError):
                collect.validate(data)


if __name__ == "__main__":
    unittest.main()
