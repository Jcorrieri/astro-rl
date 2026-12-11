#ifndef CUDA_IMG_PROC_KERNELS_H
#define CUDA_IMG_PROC_KERNELS_H

#include <cuda_runtime.h>

#define CUDA_CHECK(call) do {                              \
    cudaError_t e = (call);                                \
    if (e != cudaSuccess) {                                \
        printf("CUDA error: %s\n", cudaGetErrorString(e)); \
        exit(1);                                           \
    }                                                      \
} while (0)                                                \

#ifdef __CUDACC__
  #define HW __host__ __device__ inline
#else
  #define HW inline
#endif

HW int remap_reflect(int n, int dim) {
    if (n < 0)    n = -n - 1;            // -1 -> 0, -2 -> 1, ...
    if (n >= dim) n = 2 * dim - 1 - n;   // N -> N - 1, N + 1 -> N - 2, ...
    return n;
}

#endif
