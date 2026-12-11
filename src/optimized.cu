#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <chrono>
#include "common.h"
#include "common.cuh"
#include "benchmark.cuh"

#define MAX_PSF_ELEMS 8192
__constant__ float c_psf[MAX_PSF_ELEMS];
__constant__ float c_psf_flipped[MAX_PSF_ELEMS];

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

double run_optimized(const Array2D& in, const Array2D& psf, const double* ref, int iters, bool bench_kernel)
{
    const size_t n = in.pixels.size();
    const size_t k = psf.pixels.size();

    if (in.w <= 0 || in.h <= 0 || psf.w <= 0 || psf.h <= 0)
    {
        printf("[ERROR] Image and PSF dimensions must be positive!\n");
        return -1;
    }

    if (k > MAX_PSF_ELEMS)
    {
        printf("[ERROR] PSF too large for constant memory!\n");
        return -1;
    }

    // remap_reflect() only supports a single reflection per side.
    if (psf.w / 2 > in.w || psf.h / 2 > in.h)
    {
        printf("[ERROR] PSF radius exceeds the image dimensions!\n");
        return -1;
    }

    auto start = std::chrono::steady_clock::now();

    const size_t img_size = n * sizeof(float);
    const size_t psf_size = k * sizeof(float);

    float *obs_d, *est_d, *scratch_d;

    dim3 numThreadsPerBlock(32, 8); // TODO -- allow config
    dim3 numBlocks(
        (in.w + numThreadsPerBlock.x - 1) / numThreadsPerBlock.x,
        (in.h + numThreadsPerBlock.y - 1) / numThreadsPerBlock.y
    );

    // Dynamic shared memory: output block plus the PSF halo.
    const size_t tile_w = numThreadsPerBlock.x + psf.w - 1;
    const size_t tile_h = numThreadsPerBlock.y + psf.h - 1;
    const size_t shared_bytes = tile_w * tile_h * sizeof(float);

    // Check the default per-block limit (error on exceeded shared mem limit).
    int device, max_shared_bytes;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(
        &max_shared_bytes, cudaDevAttrMaxSharedMemoryPerBlock, device
    ));
    if (shared_bytes > static_cast<size_t>(max_shared_bytes))
    {
        printf("[ERROR]: Tile needs %zu bytes of shared memory; limit is %d\n",
               shared_bytes, max_shared_bytes);
        return -1;
    }

    std::vector<float> got(n);
    std::vector<float> in_data_f(n);
    std::vector<float> psf_data_f(k);

    for (size_t i = 0; i < n; ++i)
    {
        in_data_f[i] = static_cast<float>(in.pixels[i]);
    }

    for (size_t i = 0; i < k; ++i)
    {
        psf_data_f[i] = static_cast<float>(psf.pixels[i]);
    }

    CUDA_CHECK(cudaMalloc(&obs_d, img_size));
    CUDA_CHECK(cudaMalloc(&est_d, img_size));
    CUDA_CHECK(cudaMalloc(&scratch_d, img_size));

    CUDA_CHECK(cudaMemcpy(obs_d, in_data_f.data(), img_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(est_d, in_data_f.data(), img_size, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpyToSymbol(c_psf, psf_data_f.data(), psf_size));

    // 180-degree rotation of the PSF for the back-projection.
    std::vector<float> psf_flipped_f(psf_data_f.rbegin(), psf_data_f.rend());
    CUDA_CHECK(cudaMemcpyToSymbol(c_psf_flipped, psf_flipped_f.data(), psf_size));

    auto compute = [&] {
        for (int i = 0; i < iters; ++i)
        {
            forward_conv_divide_opt<<<numBlocks, numThreadsPerBlock, shared_bytes>>>
                (est_d, obs_d, scratch_d, in.w, in.h, psf.w, psf.h);
            CUDA_CHECK(cudaGetLastError());

            correlate_mult_opt<<<numBlocks, numThreadsPerBlock, shared_bytes>>>
                (scratch_d, est_d, in.w, in.h, psf.w, psf.h);
            CUDA_CHECK(cudaGetLastError());
        }
    };

    if (bench_kernel) {
        BenchResult bench = benchmark_gpu(
            [&] {   // reset: restore the starting estimate (not timed)
                CUDA_CHECK(cudaMemcpy(est_d, obs_d, img_size, cudaMemcpyDeviceToDevice));
            },
            [&] {   // time the RL iteration loop
                compute();
            });
        print_bench_result(bench, iters);
    } else {
        compute();
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got.data(), est_d, img_size, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(obs_d));
    CUDA_CHECK(cudaFree(est_d));
    CUDA_CHECK(cudaFree(scratch_d));

    auto end = std::chrono::steady_clock::now();

    double elapsed_ms =
        std::chrono::duration<double, std::milli>(end - start).count();

    double relerr = verify_rl(got.data(), ref, n);

    const char* result = relerr < MAX_TOL ? "PASSED" : "FAILED";
    printf("[DEBUG] VERIFY OPTIMIZED %s | diff: %e, tol: %e\n", result, relerr, MAX_TOL);

    return elapsed_ms;
}
