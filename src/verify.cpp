#include <cmath>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include "verify.h"

template <typename T>
double verify_rl(const T* got, const double* ref, std::size_t size)
{
    double diff_sq_sum = 0.0;
    double ref_sq_sum = 0.0;

    for (std::size_t i = 0; i < size; ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];

        if (!std::isfinite(g) || !std::isfinite(r)) {
            diff_sq_sum = std::numeric_limits<double>::infinity();
            break;
        }

        const double diff = g - r;
        diff_sq_sum += diff * diff;
        ref_sq_sum += r * r;
    }

    double relerr = (ref_sq_sum > 0.0)
        ? std::sqrt(diff_sq_sum / ref_sq_sum)
        : std::sqrt(diff_sq_sum);

    return relerr;
}

void print_verify_result(double relerr, const char* module) {
    const char* result = relerr < MAX_TOL ? "PASSED" : "FAILED";
    std::printf("[DEBUG] VERIFY %s %s | diff: %e, tol: %e\n", module, result, relerr, MAX_TOL);
}

template double verify_rl<float>(const float* got, const double* ref, std::size_t size);
template double verify_rl<double>(const double* got, const double* ref, std::size_t size);
