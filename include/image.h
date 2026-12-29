#ifndef CUDA_IMG_PROC_ARRAY2D_H
#define CUDA_IMG_PROC_ARRAY2D_H

#include <vector>
#include <string>

struct Array2D {
    int w, h;
    double maxval;
    std::vector<double> pixels;
};

Array2D load_image(const std::string& path);

void save_fits(
    const std::string& path,
    const std::vector<float>& pixels,
    long width, long height
);

void save_pgm(
    const std::string& path,
    int width, int height,
    const std::vector<float>& pixels,
    const float maxval
);

#endif
