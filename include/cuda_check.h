#ifndef CUDA_IMG_PROC_CHECK_H
#define CUDA_IMG_PROC_CHECK_H

#include <cstdio>
#include <driver_types.h>

#define CUDA_CHECK(call) do {                              \
    cudaError_t e = (call);                                \
    if (e != cudaSuccess) {                                \
        std::printf("CUDA error: %s\n", cudaGetErrorString(e)); \
        exit(1);                                           \
    }                                                      \
} while (0)                                                \

#endif

