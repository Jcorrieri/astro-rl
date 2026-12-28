#include <algorithm>
#include <vector>
#include "ref.h"
#include "convolve.h"

void convolve_2d_cpu(
    const double* __restrict__ in,
    const double* __restrict__ psf,
    double* __restrict__ out,
    int width, int height, int k_width, int k_height,
    bool flip_psf = false
) {
    const int pad_top = k_height / 2;
    const int pad_left = k_width / 2;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            double sum = 0.0;
            for (int ki{0}; ki < k_height; ++ki) {
                int ky = flip_psf ? k_height - 1 - ki : ki;
                int in_y = remap_reflect(y + ki - pad_top, height);
                int f_ky = k_height - ky - 1;
                for (int kj{0}; kj < k_width; ++kj)
                {
                    int kx = flip_psf ? k_width- 1 - kj : kj;
                    int in_x = remap_reflect(x + kj - pad_left, width);
                    int f_kx = k_width - kx - 1;
                    sum += in[in_y * width + in_x] * psf[f_ky * k_width + f_kx];
                }
            }
            out[y * width + x] = sum;
        }
    }
}

// Keep CPU ref double precision
void richardson_lucy_deconv_cpu(
    const double* __restrict__ image,
    const double* __restrict__ psf,
    double* __restrict__ out,
    int width, int height, int k_width, int k_height, int iters
)
{
    const std::size_t n = static_cast<std::size_t>(width) * height;

    std::vector<double> est_in(image, image + n); 
    std::vector<double> est_out(n);
    std::vector<double> scratch_a(n); // reblurred + ratio
    std::vector<double> scratch_b(n); // ratio * psf_flipped

    double* est_curr = est_in.data();
    double* est_next = est_out.data();


    for (int iter = 0; iter < iters; ++iter) {
        // Step 1: reblurred = est_curr * psf
        convolve_2d_cpu(est_curr, psf, scratch_a.data(), width, height, 
                        k_width, k_height);

        // Step 2: ratio = observed / (reblurred + eps)  
        for (std::size_t i = 0; i < n; ++i) {
            scratch_a[i] = image[i] / (scratch_a[i] + EPS);
        }

        // Step 3: correction = ratio * psf_flipped
        convolve_2d_cpu(scratch_a.data(), psf, scratch_b.data(),
                        width, height, k_width, k_height, true);

        // Step 4: est_next = est_curr * correction
        for (std::size_t i = 0; i < n; ++i) {
            est_next[i] = est_curr[i] * scratch_b[i];
        }

        std::swap(est_curr, est_next);
    }

    std::copy_n(est_curr, n, out);
}
