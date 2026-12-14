#ifndef CUDA_IMG_PROC_ARRAY2D_H
#define CUDA_IMG_PROC_ARRAY2D_H

#include <vector>
#include <string>

struct Array2D {
    int w, h;
    double maxval;
    std::vector<double> pixels;
};

Array2D load_pgm(const std::string& path);

Array2D parse_array_2D(const std::string& path);

void save_pgm(
    const std::string& path,
    int width, int height,
    const std::vector<double>& pixels,
    const double maxval
);

#endif
