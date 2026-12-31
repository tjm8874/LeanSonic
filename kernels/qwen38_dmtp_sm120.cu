// LeanSonic — Qwen3.8-Flash-Next DMTP Drafter (`sm_120`, #845)
// Thin wrapper delegating to unified `kernels/include/common/dflash2_common.cuh` (`#1527`).
#ifndef __CUDACC_RTC__
#include <stdint.h>
#else
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif
#include "include/leansonic_verified.cuh"
#define LS_DF2_ENABLE_QWEN38_DMTP LS_SSOT_FEATURE_ENABLE_1717
#include "include/common/dflash2_common.cuh"
