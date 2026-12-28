#include <cstdio>
#include <stdexcept>
#include <vector>
#include "context.h"
#include "kernels.h"
#include "image.h"

RLContext::RLContext(const Array2D& img, const Array2D& psf, dim3 block_dim)
    : block_dim(block_dim), n(img.w * img.h), k(psf.w * psf.h), img_w(img.w), 
      img_h(img.h), psf_w(psf.w), psf_h(psf.h), obs_d(n), est_d(n), scratch_d(n),
      psf_d(k)
{
    num_blocks = dim3{
        (img.w + block_dim.x - 1) / block_dim.x,
        (img.h + block_dim.y - 1) / block_dim.y
    };
};

KernelParams RLContext::to_params()
{
    return {
        block_dim, num_blocks, img_w, img_h, psf_w, psf_h,
        obs_d.get(), psf_d.get(), est_d.get(), scratch_d.get()
    };
}

void RLContext::reset()
{
    CUDA_CHECK(cudaMemcpy(
        est_d.get(), obs_d.get(), n * sizeof(float), 
        cudaMemcpyDeviceToDevice
    ));
}

void RLContext::result_to_host(float* buffer)
{
    est_d.copyToHost(buffer, n * sizeof(float));
}

void init_baseline(RLContext& ctx, const Array2D& img, const Array2D& psf)
{
    std::vector<float> in_data_f(ctx.n);
    std::vector<float> psf_data_f(ctx.k);

    for (std::size_t i = 0; i < ctx.n; ++i)
        in_data_f[i] = static_cast<float>(img.pixels[i]);
    for (std::size_t i = 0; i < ctx.k; ++i)
        psf_data_f[i] = static_cast<float>(psf.pixels[i]);

    const std::size_t img_bytes = ctx.n * sizeof(float);

    ctx.obs_d.copyToDevice(in_data_f.data(), img_bytes);
    ctx.est_d.copyToDevice(in_data_f.data(), img_bytes);
    ctx.psf_d.copyToDevice(psf_data_f.data(), ctx.k * sizeof(float));
}

void init_optimized(RLContext& ctx, const Array2D& img, const Array2D& psf)
{
    std::vector<float> in_data_f(ctx.n);
    std::vector<float> psf_data_f(ctx.k);

    for (std::size_t i = 0; i < ctx.n; ++i)
        in_data_f[i] = static_cast<float>(img.pixels[i]);
    for (std::size_t i = 0; i < ctx.k; ++i)
        psf_data_f[i] = static_cast<float>(psf.pixels[i]);

    const std::size_t img_bytes = ctx.n * sizeof(float);

    ctx.obs_d.copyToDevice(in_data_f.data(), img_bytes);
    ctx.est_d.copyToDevice(in_data_f.data(), img_bytes);
    ctx.psf_d.copyToDevice(psf_data_f.data(), ctx.k * sizeof(float));

    const std::size_t tile_w = ctx.block_dim.x + psf.w - 1;
    const std::size_t tile_h = ctx.block_dim.y + psf.h - 1;
    ctx.shared_bytes = tile_w * tile_h * sizeof(float);

    int device, max_shared_bytes;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(
        &max_shared_bytes, cudaDevAttrMaxSharedMemoryPerBlock, device
    ));

    if (ctx.shared_bytes > static_cast<std::size_t>(max_shared_bytes))
        throw std::runtime_error("Tile size exceeds maximum shared memory limit\n");

    init_const_mem(psf_data_f.data(), ctx.k);
}
