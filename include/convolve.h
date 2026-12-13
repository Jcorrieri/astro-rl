#ifndef CUDA_IMG_PROC_CONV_H
#define CUDA_IMG_PROC_CONV_H

#define MAX_PSF_ELEMS 8192
#define EPS 1e-12f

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
