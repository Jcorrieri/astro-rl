#include <cstdio>
#include <stdexcept>
#include "context.h"
#include "kernels.h"
#include "array2D.h"

void reset_ctx(RLContext& ctx)
{
    CUDA_CHECK(cudaMemcpy(
        ctx.est_d.get(), ctx.obs_d.get(), ctx.n * sizeof(float), 
        cudaMemcpyDeviceToDevice
    ));
}

void result_to_host(RLContext& ctx, float* buffer)
{
    ctx.est_d.copyToHost(buffer, ctx.n * sizeof(float));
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

    const std::size_t tile_w = ctx.threadsPerBlock.x + psf.w - 1;
    const std::size_t tile_h = ctx.threadsPerBlock.y + psf.h - 1;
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
