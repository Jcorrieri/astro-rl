#include <cstdio>
#include <stdexcept>
#include "common.h"
#include "context.h"
#include "kernels.h"

RLContext::RLContext(const Array2D& img, const Array2D& psf, size_t bw, size_t bh)
    :   n(img.pixels.size()),
        k(psf.pixels.size()),
        obs_d(n),
        est_d(n),
        scratch_d(n),
        psf_d(k),
        img_w(img.w),
        img_h(img.h),
        psf_w(psf.w),
        psf_h(psf.h),
        threads_per_block(bw, bh),
        blocks((img.w + bw - 1) / bw, (img.h + bh - 1) / bh)
{}

void RLContext::reset()
{
    CUDA_CHECK(cudaMemcpy(
        est_d.get(), obs_d.get(), n * sizeof(float), cudaMemcpyDeviceToDevice
    ));
}

void RLContext::resultToHost(float *buffer)
{
    est_d.copyToHost(buffer, n * sizeof(float));
}

BaselineRLContext::BaselineRLContext(const Array2D&img, const Array2D& psf)
    :   RLContext(img, psf, 32, 32)
{
    std::vector<float> in_data_f(n);
    std::vector<float> psf_data_f(k);

    for (size_t i = 0; i < n; ++i)
        in_data_f[i] = static_cast<float>(img.pixels[i]);
    for (size_t i = 0; i < k; ++i)
        psf_data_f[i] = static_cast<float>(psf.pixels[i]);

    const size_t img_bytes = n * sizeof(float);

    obs_d.copyToDevice(in_data_f.data(), img_bytes);
    est_d.copyToDevice(in_data_f.data(), img_bytes);
    psf_d.copyToDevice(psf_data_f.data(), k * sizeof(float));
};

void BaselineRLContext::run(int iters)
{
    run_baseline(
        iters,
        blocks,
        threads_per_block,
        img_w,
        img_h,
        psf_w,
        psf_h,
        obs_d.get(),
        psf_d.get(),
        est_d.get(),
        scratch_d.get()
    );
}

OptimizedRLContext::OptimizedRLContext(const Array2D&img, const Array2D& psf)
    :   RLContext(img, psf, 32, 8)
{
    std::vector<float> in_data_f(n);
    std::vector<float> psf_data_f(k);

    for (size_t i = 0; i < n; ++i)
        in_data_f[i] = static_cast<float>(img.pixels[i]);
    for (size_t i = 0; i < k; ++i)
        psf_data_f[i] = static_cast<float>(psf.pixels[i]);

    const size_t img_bytes = n * sizeof(float);

    obs_d.copyToDevice(in_data_f.data(), img_bytes);
    est_d.copyToDevice(in_data_f.data(), img_bytes);
    psf_d.copyToDevice(psf_data_f.data(), k * sizeof(float));

    const size_t tile_w = threads_per_block.x + psf.w - 1;
    const size_t tile_h = threads_per_block.y + psf.h - 1;
    shared_bytes = tile_w * tile_h * sizeof(float);

    int device, max_shared_bytes;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(
        &max_shared_bytes, cudaDevAttrMaxSharedMemoryPerBlock, device
    ));

    if (shared_bytes > static_cast<size_t>(max_shared_bytes))
        throw std::runtime_error("Tile size exceeds maximum shared memory limit\n");

    init_const_mem(psf_data_f.data(), k);
}

void OptimizedRLContext::run(int iters)
{
    run_optimized(
        iters,
        blocks,
        threads_per_block,
        shared_bytes,
        img_w,
        img_h,
        psf_w,
        psf_h,
        obs_d.get(),
        psf_d.get(),
        est_d.get(),
        scratch_d.get()
    );
}
