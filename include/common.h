#ifndef CUDA_IMG_PROC_COMMON_H
#define CUDA_IMG_PROC_COMMON_H

#include <string>
#include <vector>

#define MAX_TOL 1e-4f

template <typename T>
double verify_rl(const T* got, const double* ref, std::size_t size);

struct Array2D {
    int w, h;
    double maxval;
    std::vector<double> pixels;
};

void print_verify_result(double relerr, const char* module);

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
