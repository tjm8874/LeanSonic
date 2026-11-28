"""Generate isolated locality probes from the stock packed gate/up kernel."""
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_text()
prefix, impl = source.split('__device__ __forceinline__ void grouped_nvfp4_tc_impl(', 1)
assert prefix.endswith('bool Ternary = false>\n')
prefix = prefix.removesuffix('bool Ternary = false>\n') + 'bool Ternary = false, int Layout = 0>\n'
impl, suffix = impl.split('extern "C" __global__', 1)
old = 'weight_data, grow_wr * kWRowU128 + ks64 * 2 + wq2,'
assert impl.count(old) == 1
impl = impl.replace(old, '''weight_data,
            Layout == 2 ? (size_t(local_exp * 9 + blockIdx.x) * kStages64 + ks64) * 512 + tid :
            (Layout == 1 ? size_t(map_w_row(wr_r)) : grow_wr) * kWRowU128 + ks64 * 2 + wq2,''')
source = prefix + '__device__ __forceinline__ void grouped_nvfp4_tc_impl(' + impl + 'extern "C" __global__' + suffix
name = 'ink2_moe_nvfp4_tc_up_situ_packed_scales'
start = source.rindex('extern "C"', 0, source.index('void ' + name + '('))
end = source.index('\n}', start) + 2
kernel = source[start:end]
for layout, suffix in [(1, '_alias'), (2, '_stage')]:
    source += '\n' + kernel.replace(name, name + suffix).replace('impl<true, true>', f'impl<true, true, false, {layout}>') + '\n'
Path(sys.argv[2]).write_text(source)
