#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include "kernels.h"
#include "convolve.h"
#include "cuda_check.h"

__constant__ float c_psf[MAX_PSF_ELEMS];
__constant__ float c_psf_flipped[MAX_PSF_ELEMS];

// ------------ Optimized ------------ //

__device__ __forceinline__ void load_tile(
    const float* __restrict__ in,
    float* __restrict__ tile,
    int width, int height, int k_width, int k_height
) {
    const int bx = blockIdx.x * blockDim.x;
    const int by = blockIdx.y * blockDim.y;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int pad_left = k_width / 2;
    const int pad_top = k_height / 2;
    const int tile_w = blockDim.x + k_width - 1;

    // Only load the valid output region and its halo in partial blocks.
    const int valid_w = min((int)blockDim.x, width - bx);
    const int valid_h = min((int)blockDim.y, height - by);
    const int load_w = valid_w + k_width - 1;
    const int load_h = valid_h + k_height - 1;

    // Each thread loads one or more elements, including halo pixels.
    for (int sy = ty; sy < load_h; sy += blockDim.y)
    {
        const int gy = remap_reflect(by + sy - pad_top, height);

        for (int sx = tx; sx < load_w; sx += blockDim.x)
        {
            const int gx = remap_reflect(bx + sx - pad_left, width);
            tile[sy * tile_w + sx] = in[gy * width + gx];
        }
    }

    __syncthreads();
}

__device__ __forceinline__ float convolve_pixel_2d_opt(
    const float* __restrict__ tile,
    const float* __restrict__ psf,
    int k_width, int k_height
) {
    const int tile_w = blockDim.x + k_width - 1;

    float sum = 0.0f;
    for (int ky = 0; ky < k_height; ++ky)
    {
        const int sy = threadIdx.y + ky;
        const int f_ky = k_height - ky - 1;

        for (int kx = 0; kx < k_width; ++kx)
        {
            const int sx = threadIdx.x + kx;
            const int f_kx = k_width - kx - 1;

            sum += tile[sy * tile_w + sx]
                * psf[f_ky * k_width + f_kx];
        }
    }

    return sum;
}

__global__ void forward_conv_divide_opt(
    const float* __restrict__ est,
    const float* __restrict__ obs,
    float* __restrict__ ratio,
    int width, int height, int k_width, int k_height
) {
    extern __shared__ float tile[];

    const int row = blockDim.y * blockIdx.y + threadIdx.y;
    const int col = blockDim.x * blockIdx.x + threadIdx.x;

    load_tile(est, tile, width, height, k_width, k_height);

    // All threads must participate in tile loading before returning.
    if (row >= height || col >= width) return;

    const float sum = convolve_pixel_2d_opt(tile, c_psf, k_width, k_height);
    const int i = row * width + col;
    ratio[i] = obs[i] / (sum + EPS);
}

__global__ void correlate_mult_opt(
    const float* __restrict__ ratio,
    float* __restrict__ est,
    int width, int height, int k_width, int k_height
) {
    extern __shared__ float tile[];

    const int row = blockDim.y * blockIdx.y + threadIdx.y;
    const int col = blockDim.x * blockIdx.x + threadIdx.x;

    load_tile(ratio, tile, width, height, k_width, k_height);

    if (row >= height || col >= width) return;

    const float sum = convolve_pixel_2d_opt(tile, c_psf_flipped, k_width, k_height);
    est[row * width + col] *= sum;
}

void init_const_mem(const float* psf_data, std::size_t k)
{
    if (k > MAX_PSF_ELEMS)
        throw std::runtime_error("[ERROR] PSF too large for constant memory!\n");

    const std::size_t bytes = k * sizeof(float);
    CUDA_CHECK(cudaMemcpyToSymbol(c_psf, psf_data, bytes));

    // 180-degree rotation of the PSF for the back-projection.
    // TODO: PROPER FLIPPIN YO
    // std::vector<float> psf_flipped_f(psf_data_f.rbegin(), psf_data_f.rend());
    CUDA_CHECK(cudaMemcpyToSymbol(c_psf_flipped, psf_data, bytes));
}

void run_optimized(KernelParams& params, std::size_t sharedBytes, int iters) 
{
    for (int i = 0; i < iters; ++i) {
        forward_conv_divide_opt<<<params.blocks, params.threadsPerBlock, sharedBytes>>>
            (params.est_d, params.obs_d, params.scratch_d, params.img_w, params.img_h, 
             params.psf_w, params.psf_h);

        CUDA_CHECK(cudaGetLastError());

        correlate_mult_opt<<<params.blocks, params.threadsPerBlock, sharedBytes>>>
            (params.scratch_d, params.est_d, params.img_w, params.img_h, 
             params.psf_w, params.psf_h);

        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

// ------------ Baseline ------------ //

__device__ float convolve_pixel_2d_base(
    const float* __restrict__ in,
    const float* __restrict__ psf,
    int x, int y, int width, int height, int k_width, int k_height
) {
    const int pad_top = k_height / 2;
    const int pad_left = k_width / 2;

    float sum = 0.0f;
    for (int ky{0}; ky < k_height; ++ky) {
        int in_y = remap_reflect(y + ky - pad_top, height);
        int f_ky = k_height - ky - 1;
        for (int kx{0}; kx < k_width; ++kx)
        {
            int in_x = remap_reflect(x + kx - pad_left, width);
            int f_kx = k_width - kx - 1;
            sum += in[in_y * width + in_x] * psf[f_ky * k_width + f_kx];
        }
    }

    return sum;
}

__global__ void forward_conv_divide_base(
    const float* __restrict__ est,
    const float* __restrict__ obs,
    const float* __restrict__ psf,
    float* __restrict__ ratio,
    int width, int height, int k_width, int k_height
) {
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= height || col >= width) return;

    float sum = convolve_pixel_2d_base(est, psf, col, row, width, height, k_width, k_height);
    int i = row * width + col;
    ratio[i] = obs[i] / (sum + EPS);
}

__global__ void correlate_mult_base(
    const float* __restrict__ ratio,
    const float* __restrict__ psf_flipped,
    float* __restrict__ est,
    int width, int height, int k_width, int k_height
) {
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= height || col >= width) return;

    float sum = convolve_pixel_2d_base(ratio, psf_flipped, col, row, width, height, k_width, k_height);
    est[row * width + col] *= sum;
}

void run_baseline(KernelParams& params, int iters)
{
    for (int i = 0; i < iters; ++i) {
        forward_conv_divide_base<<<params.blocks, params.threadsPerBlock>>>
            (params.est_d, params.obs_d, params.psf_d, params.scratch_d, 
             params.img_w, params.img_h, params.psf_w, params.psf_h);

        CUDA_CHECK(cudaGetLastError());

        correlate_mult_base<<<params.blocks, params.threadsPerBlock>>>
            (params.scratch_d, params.psf_d, params.est_d, params.img_w, 
             params.img_h, params.psf_w, params.psf_h);

        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}
