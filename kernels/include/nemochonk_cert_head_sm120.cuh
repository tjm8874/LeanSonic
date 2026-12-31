#pragma once
// LeanSonic — NemoChonk Certified Proxy LM Head Wrapper (`#1388`, `#1501`, `#1527`)
// Delegates 100% to unified `kernels/include/common/cert_head_common.cuh`.
#if !defined(__CUDACC_RTC__)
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
#include "leansonic_verified.cuh"
#define LS_CERT_HEAD_ENABLE_NEMOCHONK LS_SSOT_FEATURE_ENABLE_1717
#include "common/cert_head_common.cuh"
