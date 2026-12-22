#ifndef CUDA_IMG_PROC_KERNELS_H
#define CUDA_IMG_PROC_KERNELS_H

#include <vector_types.h>

struct KernelParams {
    dim3 threadsPerBlock, blocks;
    int img_w, img_h, psf_w, psf_h;
    const float* __restrict__ obs_d;
    const float* __restrict__ psf_d;
    float* __restrict__ est_d;
    float* __restrict__ scratch_d;
};

void run_baseline(KernelParams& params, int iters);
void run_optimized(KernelParams& params, std::size_t sharedBytes, int iters);
void init_const_mem(const float* psf_data, std::size_t k);

#endif
