#include <algorithm>
#include <bit>
#include <cassert>
#include <cctype>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstdio>
#include <iostream>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <climits>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "image.h"

#define FITS_MAGIC_BYTES 9
#define NPY_MAGIC_BYTES 6
#define PGM_MAGIC_BYTES 2

class Reader {
public:
    explicit Reader(const std::span<const std::byte> buffer) : m_buffer(buffer) {}

    std::optional<std::span<const std::byte>> read_n(const std::size_t n) 
    {
        if (m_buffer.size() < n) return std::nullopt;    
        auto out = m_buffer.first(n);
        m_buffer = m_buffer.subspan(n);
        return out;
    }

    template <std::integral T>
    std::optional<T> read(std::endian order = std::endian::little)
    {
        auto src = read_n(sizeof(T));
        if (!src) return std::nullopt;

        using U = std::make_unsigned_t<T>; // Ensure type is unsigned -- largest range
        U out = 0;

        for (std::size_t i{0}; i < sizeof(T); ++i) {
            std::size_t shift = 8 * 
                (order == std::endian::big ? sizeof(T) - i - 1 : i);
            out |= static_cast<U>(std::to_integer<U>((*src)[i]) << shift);  // to_integer: byte enum -> number (allows shifting)
        }

        m_num_bytes_read += sizeof(out);

        return static_cast<T>(out);
    }

    std::size_t num_bytes_read() const { return m_num_bytes_read; }
    std::span<const std::byte> get_buffer() const { return m_buffer; }
private:
    std::span<const std::byte> m_buffer;
    std::size_t m_num_bytes_read{};
};

namespace {
    void in_place_subspan(std::span<const std::byte>& s, std::size_t offset)
    {
        if (offset > s.size())
            throw std::out_of_range("subspan out of range");
        s = s.subspan(offset);
    }

    std::string_view to_string_view(std::span<const std::byte> bytes) 
    {
        return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
    }

    std::optional<int> parse_int(std::span<const std::byte>& buf)
    {
        int value{};

        while (!buf.empty() && std::isspace(std::to_integer<int>(buf.front()))) // ignore leading whitespace
            buf = buf.subspan(1);

        auto first = reinterpret_cast<const char*>(buf.data());
        auto last = first + buf.size();

        auto [ptr, ec] = std::from_chars(
            first,
            last,
            value
        );
        if (ec != std::errc{}) return std::nullopt;

        buf = buf.subspan(static_cast<std::size_t>(ptr - first));
        return value;
    }

    Array2D load_pgm(std::span<const std::byte> buf)
    {
        if (to_string_view(buf.first(PGM_MAGIC_BYTES)) != "P5")
            throw std::runtime_error("Failed to parse PGM header: Unknown magic number");

        in_place_subspan(buf, PGM_MAGIC_BYTES);
        in_place_subspan(buf, buf.front() == std::byte{'\r'} ? 2 : 1);

        int width, height, maxval;
        if (auto parsed = parse_int(buf))
            width = *parsed;
        if (auto parsed = parse_int(buf))
            height = *parsed;
        if (auto parsed = parse_int(buf))
            maxval = *parsed;

        if (maxval != 255 || width <= 0 || height <= 0) 
            throw std::runtime_error("Invalid PGM image metadata.");

        // Consume exactly the converter's header newline.
        // All subsequent bytes are pixel values, even if they look like whitespace.
        if (buf.front() == std::byte{'\r'}) in_place_subspan(buf, 1);
        if (buf.front() != std::byte{'\n'})
            throw std::runtime_error("Expected newline after PGM header");

        in_place_subspan(buf, 1);

        Reader r{buf};
        std::vector<std::uint8_t> pixels_u(std::size_t(width) * height);
        for (std::size_t i{}; i < pixels_u.size(); ++i)
            if (auto p = r.read<std::uint8_t>())
                pixels_u[i] = *p;

        if (r.num_bytes_read() != pixels_u.size() * sizeof(std::uint8_t)) 
            throw std::runtime_error("Failed to parse PGM binary data");

        std::vector<double> pixels_f64;
        pixels_f64.reserve(std::size_t(width) * height);
        double maxval_f64 = static_cast<double>(maxval);

        for (std::uint8_t pixel : pixels_u) 
            pixels_f64.push_back(static_cast<double>(pixel));

        return Array2D{width, height, maxval_f64, std::move(pixels_f64)};
    }

    Array2D load_npy(std::span<const std::byte> buffer)
    {
        if (to_string_view(buffer.first(NPY_MAGIC_BYTES)) != "\x93NUMPY")
            throw std::runtime_error("Failed to parse NumPy header: Unknown magic number");

        Reader r{buffer};
        r.read_n(NPY_MAGIC_BYTES + 2); // skip magic and version data

        std::uint16_t header_len{}; // numpy specifies this type
        if (auto len = r.read<std::uint16_t>())
            header_len = *len;
        if (header_len == 0)
            throw std::runtime_error("HEADER_LEN is zero");

        std::string_view header = to_string_view(r.get_buffer().first(header_len));
        std::size_t shape = header.find("(", header.find("shape"));
        std::size_t comma = header.find(",", shape);

        int height = std::stoi(header.substr(shape + 1).data());  // shape[0] == h
        int width = std::stoi(header.substr(comma + 1).data());   // shape[1] == w
        if (width < 0 || height < 0 || width > INT_MAX || height > INT_MAX)
            throw std::runtime_error("Invalid width or height in file.");

        r.read_n(header_len); // consume header and newline

        double maxval = 0.0f;
        std::vector<double> data(static_cast<std::size_t>(width) * height);
        std::size_t non_data_bytes = r.num_bytes_read();
        for (std::size_t i{}; i < data.size(); ++i) {
            if (auto p = r.read<std::uint64_t>()) {
                data[i] = std::bit_cast<double>(*p);
                maxval = std::max(maxval, data[i]);
            } 
        }

        if (r.num_bytes_read() != data.size() * sizeof(double) + non_data_bytes)
            throw std::runtime_error("Unexpected EOF or bad double in psf");
        
        return {width, height, maxval, std::move(data)};
    }
}

Array2D load_array_2d(std::span<const std::byte> buffer)
{
    if (buffer.size() < FITS_MAGIC_BYTES) throw std::runtime_error("Buffer has invalid length.");

    auto magic = to_string_view(buffer.first(FITS_MAGIC_BYTES));

    if (magic.substr(0, PGM_MAGIC_BYTES) == "P5") return load_pgm(buffer); // Load PGM
    else if (magic.substr(0, NPY_MAGIC_BYTES) == "\x93NUMPY") return load_npy(buffer);
    else if (magic == "SIMPLE  =") return {}; // Load FITS

    throw std::runtime_error("Buffer format is not supported.");
}

void save_pgm(
    const std::string& path,
    int width, int height,
    const std::vector<float>& pixels,
    const float maxval
) {
    if (width <= 0 || height <= 0 || pixels.size() != std::size_t(width) * height) 
        throw std::runtime_error("Invalid output dimensions or buffer");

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
        throw std::runtime_error("Cannot write image: " + path);
}
