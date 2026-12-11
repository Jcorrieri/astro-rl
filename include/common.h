#ifndef CUDA_IMG_PROC_IMAGE_H
#define CUDA_IMG_PROC_IMAGE_H

#define MAX_TOL 1e-4f
#define EPS 1e-12f
#define BENCHMARK_RUNS 10
#define WARMUP_RUNS 5

#include <string>
#include <vector>

template <typename T>
double verify_rl(const T* got, const double* ref, std::size_t size);

struct Array2D {
    int w, h;
    double maxval;
    std::vector<double> pixels;
};

struct BenchResult {
    float min_ms = 0.0f;
    float max_ms = 0.0f;
    float avg_ms = 0.0f;
    float median_ms = 0.0f;
    bool passed = false;
};

void print_verify_result(double relerr, const char* module);

double run_baseline(const Array2D& in, const Array2D& psf, const double* ref, int iters);
double run_optimized(const Array2D& in, const Array2D& psf, const double* ref, int iters);

void richardson_lucy_deconv_cpu(
    const double* __restrict__ image,
    const double* __restrict__ psf,
    const double* __restrict__ psf_flipped,
    double* __restrict__ out,
    int width, int height, int k_width, int k_height, int iters
);

Array2D load_pgm(const std::string& path);

Array2D parse_array_2D(const std::string& path);

void save_pgm(
    const std::string& path,
    int width, int height,
    const std::vector<double>& pixels,
    const double maxval
);

#endif
