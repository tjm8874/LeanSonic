#pragma once
// LeanSonic Verified Model-Block CUDA Header — Native Multi-Token Prediction (`mtp`, `#1529` Milestone B)
// Shared Blackwell (`sm_120a`/`sm_121a`) MTP speculative drafting & verification helpers.

#include "include/leansonic_verified.cuh"
#include "include/common/warp_pdl.cuh"
#include "include/common/argmax_rank_key.cuh"

namespace leansonic::blocks::mtp {

/// Deterministic greedy acceptance predicate (`draft_tok == target_tok`).
__device__ __forceinline__ bool mtp_greedy_accept(int32_t draft_tok, int32_t target_tok) {
    return draft_tok == target_tok;
}

/// Deterministic tie-broken logit key for MTP argmax (`argmax_rank_key.cuh`).
__device__ __forceinline__ uint64_t mtp_logit_key(float logit, uint32_t vocab_id) {
    return leansonic::common::pack_lex_key(logit, vocab_id);
}

} // namespace leansonic::blocks::mtp
