#ifndef CUDA_IMG_PROC_VERIFY_H
#define CUDA_IMG_PROC_VERIFY_H

#include <cstddef>

#define MAX_TOL 1e-4f

template <typename T>
double verify_rl(const T* got, const double* ref, std::size_t size);

void print_verify_result(double relerr, const char* module);

#endif
