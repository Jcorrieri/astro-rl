#ifndef CUDA_IMG_PROC_ARRAY2D_H
#define CUDA_IMG_PROC_ARRAY2D_H

#include <span>
#include <vector>
#include <string>

struct Array2D {
    int w, h;
    double maxval;
    std::vector<double> pixels;
};

Array2D load_array_2d(const std::span<const std::byte> buffer);

void save_fits();
void save_pgm(
    const std::string& path,
    int width, int height,
    const std::vector<float>& pixels,
    const float maxval
);

#endif
