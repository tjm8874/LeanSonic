"""Regression tests for CUDA coverage (lean-verified-factory #55)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_lean_coverage import parse_cuda_file


class CudaCoverage(unittest.TestCase):
    def test_linkage_and_launch_bounds(self):
        for linkage in ('extern "C" ', ''):
            for bounds in ('__launch_bounds__(256, 4) ', ''):
                with self.subTest(linkage=linkage, bounds=bounds):
                    src = (f'{linkage}__global__ void {bounds}probe(int n) '
                           '{ for (int i=0;i<n;++i) { if (i) return; } }')
                    _, fs, ds = parse_cuda_file("fixture.cuh", src, False)
                    self.assertEqual([f.name for f in fs], ["probe"])
                    self.assertEqual(sorted(d.category for d in ds), ["branch", "loop"])
                    self.assertEqual({d.enclosing_fn for d in ds}, {"probe"})

    def test_masking_and_positions(self):
        src = r'''// extern "C" __global__ void fake() { if (x) {} }
/*
__device__ void other() { while (x) {} }
*/
const char *s = "extern \"C\" __global__ void phantom() { if (x) {} }";
__global__ void __launch_bounds__(64) decl();
extern "C" __global__ __launch_bounds__(threads(32), 2)
void __attribute__((used)) actual() { if (x) {} }
'''
        _, fs, ds = parse_cuda_file("fixture.cu", src, False)
        self.assertEqual([(f.name, f.start_line) for f in fs], [("actual", 8)])
        self.assertEqual([(d.category, d.line) for d in ds], [("branch", 8)])


if __name__ == "__main__":
    unittest.main()
