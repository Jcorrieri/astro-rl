#include <CCfits/CCfits.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <utility>
#include <climits>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <valarray>
#include <vector>
#include <CCfits/CCfits>
#include "image.h"

#define FITS_MAGIC_BYTES 9
#define FITS_MAGIC_STR "SIMPLE  ="
#define NPY_MAGIC_BYTES 6
#define NPY_MAGIC_STR "\x93NUMPY"
#define PGM_MAGIC_BYTES 2
#define PGM_MAGIC_STR "P5"

Array2D load_pgm(std::ifstream& stream)
{
    // Parse and validate the text header.
    std::string format(PGM_MAGIC_BYTES, '\0');
    int width = 0, height = 0;
    double maxval = 0;
    if (!(stream >> format >> width >> height >> maxval))
        throw std::runtime_error{"Failed to parse PGM metadata"};
    if (format != PGM_MAGIC_STR || maxval != 255 || width <= 0 || height <= 0) 
        throw std::runtime_error{"Invalid PGM image metadata"};

    // Consume exactly the converter's header newline.
    // All subsequent bytes are pixel values, even if they look like whitespace.
    char separator;
    if (!stream.get(separator) || separator != '\n')
        throw std::runtime_error{"Expected newline after PGM header"};

    std::array<std::uint8_t, 4096> raw;
    std::vector<double> pixels(std::size_t(width) * height);

    for (std::size_t offset{}; offset < pixels.size();) {
        std::size_t count = std::min(raw.size(), pixels.size() - offset);

        if (!stream.read(reinterpret_cast<char*>(raw.data()), count))
            throw std::runtime_error("Pixel read failed");

        std::copy_n(raw.begin(), count, pixels.begin() + offset);
        offset += count;
    }

    if (stream.fail()) 
        throw std::runtime_error{"Incomplete pixel data"};

    return Array2D{width, height, maxval, std::move(pixels)};
}

Array2D load_npy(std::ifstream& stream, float version = 1.0)
{
    std::string magic(NPY_MAGIC_BYTES, '\0');
    stream.read(magic.data(), NPY_MAGIC_BYTES);
    if (magic != NPY_MAGIC_STR) throw std::runtime_error{"Invalid magic string"};

    stream.ignore(2); // skip version data (2 bytes)
    
    int header_len{}; // numpy specifies this type
    stream.read(
        reinterpret_cast<char*>(&header_len),
        version == 1.0 ? sizeof(std::uint16_t) : sizeof(int)
    );
    if (header_len == 0)
        throw std::runtime_error{"HEADER_LEN is zero"};

    std::string header(header_len, '\0');
    stream.read(header.data(), header_len);

    std::size_t shape_key = header.find("shape");
    if (shape_key == std::string::npos)
        throw std::runtime_error{"Missing shape in header"};

    std::size_t lparen = header.find('(', shape_key);
    std::size_t comma  = header.find(',', lparen);
    std::size_t rparen = header.find(')', comma);
    if (lparen == std::string::npos || comma == std::string::npos || rparen == std::string::npos)
        throw std::runtime_error{"Malformed shape tuple"};

    // Check it is 2D (no second comma before ')')
    if (header.find(',', comma + 1) < rparen)
        throw std::runtime_error{"Expected 2D array"};

    int height = std::stoi(header.substr(lparen + 1, comma - lparen - 1));
    int width  = std::stoi(header.substr(comma + 1, rparen - comma - 1));
    if (width <= 0 || height <= 0)
        throw std::runtime_error{"Invalid width or height in file"};

    std::vector<double> data(static_cast<std::size_t>(width) * height);
    if (!stream.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(double)))
        throw std::runtime_error("Pixel read failed");

    double maxval = *std::max_element(data.begin(), data.end());

    return {width, height, maxval, std::move(data)};
}

Array2D load_fits(const std::string& path)
{
    CCfits::FITS file(path, CCfits::Read);
    auto& hdu = file.pHDU();

    if (hdu.axes() != 2)
        throw std::runtime_error{"Expected 2D image dimensions in pHDU"};

    int width = hdu.axis(0);
    int height = hdu.axis(1);

    std::valarray<double> raw;
    hdu.read(raw);

    // TODO: Single-buffer using CFITSIO
    std::vector<double> pixels(
        std::begin(raw),
        std::end(raw)
    );

    if (raw.min() < 0)
        throw std::runtime_error{"FITS image cannot have negative pixel data"};

    return {width, height, raw.max(), pixels};
}

Array2D load_image(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);

    std::string magic(FITS_MAGIC_BYTES, '\0');
    file.read(magic.data(), FITS_MAGIC_BYTES);
    if (file.fail()) throw std::runtime_error{"Buffer has invalid length."};

    file.seekg(0);

    if (magic.substr(0, PGM_MAGIC_BYTES) == PGM_MAGIC_STR) return load_pgm(file); 
    else if (magic.substr(0, NPY_MAGIC_BYTES) == NPY_MAGIC_STR) return load_npy(file);
    else if (magic == FITS_MAGIC_STR) return load_fits(path);

    throw std::runtime_error{"Buffer format is not supported."};
}

void save_fits(
    const std::string& path,
    const std::vector<float>& pixels,
    long width, long height
) {
    long axes[] = {width, height};

    CCfits::FITS file(path, FLOAT_IMG, 2, axes);

    std::valarray<float> data(pixels.data(), pixels.size());

    file.pHDU().write(1, data.size(), data);
}

void save_pgm(
    const std::string& path,
    int width, int height,
    const std::vector<float>& pixels,
    const float maxval
) {
    if (width <= 0 || height <= 0 || pixels.size() != std::size_t(width) * height) 
        throw std::runtime_error{"Invalid output dimensions or buffer"};

    std::vector<std::uint8_t> out_pixels;
    out_pixels.reserve(std::size_t(width) * height);
    int maxval_i = static_cast<int>(maxval);

    for (float pixel : pixels) {
        float clamped = std::clamp(pixel, 0.0f, maxval);
        out_pixels.push_back(static_cast<std::uint8_t>(std::lround(clamped)));
    }

    // Write the text header followed immediately by the binary pixels.
    std::ofstream file(path, std::ios::binary);

    file << "P5\n" << width << ' ' << height << '\n' << maxval_i << '\n';
    file.write(
        reinterpret_cast<const char*>(out_pixels.data()),
        static_cast<std::streamsize>(out_pixels.size())
    );

    file.close();
    if (!file) 
        throw std::runtime_error{"Cannot write image: " + path};
}

void save_fits(

) {};
