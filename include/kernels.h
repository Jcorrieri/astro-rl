#ifndef CUDA_IMG_PROC_KERNELS_H
#define CUDA_IMG_PROC_KERNELS_H

#include <vector_types.h>

struct KernelConfig {
    dim3 threadsPerBlock, blocks;
    int img_w, img_h, psf_w, psf_h;
    const float* __restrict__ obs_d;
    const float* __restrict__ psf_d;
    float* __restrict__ est_d;
    float* __restrict__ scratch_d;
};

void run_baseline(KernelConfig& cfg, int iters);
void run_optimized(KernelConfig& cfg, std::size_t sharedBytes, int iters);
void init_const_mem(const float* psf_data, std::size_t k);

#endif
