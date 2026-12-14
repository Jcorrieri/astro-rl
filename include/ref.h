#ifndef CUDA_IMG_PROC_REF_H
#define CUDA_IMG_PROC_REF_H

void richardson_lucy_deconv_cpu(
    const double* __restrict__ image,
    const double* __restrict__ psf,
    const double* __restrict__ psf_flipped,
    double* __restrict__ out,
    int width, int height, int k_width, int k_height, int iters
);

#endif
