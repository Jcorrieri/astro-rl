#ifndef CUDA_IMG_PROC_KERNELS_H
#define CUDA_IMG_PROC_KERNELS_H

#include <vector_types.h>

void run_baseline(
    int iters, 
    dim3 blocks, dim3 threadsPerBlock,
    int img_w, int img_h, int psf_w, int psf_h,
    const float* __restrict__ obs_d,
    const float* __restrict__ psf_d,
    float* __restrict__ est_d,
    float* __restrict__ scratch_d
);

void run_optimized(
    int iters, 
    dim3 blocks, dim3 threadsPerBlock,
    size_t sharedBytes,
    int img_w, int img_h, int psf_w, int psf_h,
    const float* __restrict__ obs_d,
    const float* __restrict__ psf_d,
    float* __restrict__ est_d,
    float* __restrict__ scratch_d
);

void init_const_mem(const float* psf_data, size_t k);

#endif
