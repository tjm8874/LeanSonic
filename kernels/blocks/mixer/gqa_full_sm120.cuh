#pragma once
// LeanSonic Verified Model-Block CUDA Header — Full-Context GQA (`gqa_full`, `#1529` Milestone B)
// Shared Blackwell (`sm_120a`/`sm_121a`) Split-KV partition & GQA head-mapping helpers
// reused by `Inkling-2-Mini`, `Muse-Glimmer-1.5` (NoPE), and `Dory2.0-4B`.

#include "include/leansonic_verified.cuh"
#include "include/common/warp_pdl.cuh"

namespace leansonic::blocks::gqa_full {

/// Maps query head index `q_head` to KV head index for GQA ratio `group_size = n_q / n_kv`.
__device__ __forceinline__ int gqa_kv_head(int q_head, int group_size) {
    return (group_size > 0) ? (q_head / group_size) : 0;
}

/// Computes `[t_start, t_end)` token range for Split-KV partition `split_idx` of `num_splits`.
__device__ __forceinline__ void gqa_splitkv_range(
    int total_len, int split_idx, int num_splits, int* t_start, int* t_end) {
    const int per = (total_len + num_splits - 1) / num_splits;
    const int s = split_idx * per;
    const int e = s + per;
    *t_start = s;
    *t_end = (e < total_len) ? e : total_len;
}

} // namespace leansonic::blocks::gqa_full
