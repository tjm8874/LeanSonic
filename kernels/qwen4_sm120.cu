// LeanSonic — Qwen/Qwen4-35B-A3B Native Blackwell (sm_120a / sm_121a) Kernel Suite (#482, #505)
// Split into logical headers (`include/qwen4/01..05_*.cuh`) with SHA-256 byte-exact preprocessing.
#ifndef __CUDACC_RTC__
#include "include/leansonic_verified.cuh"
#endif
#include "include/qwen4/01_helpers_and_decode.cuh"
#include "include/qwen4/02_prefill_dense_gdn_qsa.cuh"
#include "include/qwen4/03_prefill_moe_and_multiseq.cuh"
#include "include/qwen4/04_mtp_nvfp4_and_qsa_index.cuh"
#include "include/qwen4/05_spec_verify_and_mask.cuh"
#include "include/qwen4/06_dense_hc_quant.cuh"
#include "include/qwen4/07_loop_adapter.cuh"
#include "include/qwen4/08_prefill_28k_w8a8_w4a4.cuh"
#include "include/qwen4/09_bounded_kv_merge.cuh"
