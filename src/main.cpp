#include <charconv>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include "image.h"
#include "ref.h"
#include "verify.h"
#include "benchmark.h"
#include "context.h"
#include "kernels.h"

#define BASE_BLOCK_DIM dim3{32, 32}
#define OPT_BLOCK_DIM dim3{32, 8}

struct Config {
    std::string image_path;
    std::string psf_path;
    int iters = 30;
    std::optional<std::string> unit_path;
    bool benchmark = false;
};

Config parse_arguments(const std::vector<std::string_view>& args)
{
    const auto is_path = [](std::string_view arg) {
        return !arg.empty() && arg.substr(0, 2) != "--";
    };

    if (args.size() < 2 || !is_path(args[0]) || !is_path(args[1]))
        throw std::invalid_argument("Expected input.pgm and psf.txt as the first two arguments.");

    Config config;
    config.image_path = args[0];
    config.psf_path = args[1];

    for (std::size_t index = 2; index < args.size(); ++index) {
        const auto option = args[index];

        if (option == "--benchmark") {
            config.benchmark = true;
        } else if (option == "--iters" || option == "--unit") {
            if (++index == args.size() || !is_path(args[index]))
                throw std::invalid_argument(std::string(option) + " requires a value.");

            const auto value = args[index];
            if (option == "--unit") {
                config.unit_path.emplace(value);
            } else {
                const auto end = value.data() + value.size();
                const auto start = value.data() + (value.front() == '+');
                const auto result = std::from_chars(start, end, config.iters);
                if (result.ec != std::errc{} || result.ptr != end || value.substr(0, 2) == "+-")
                    throw std::invalid_argument("--iters requires an integer.");
            }
        } else {
            throw std::invalid_argument("Unknown option: " + std::string(option));
        }
    }

    return config;
}

std::vector<std::byte> read_file_as_buf(const std::string& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error("Failed to open file");

    const auto size = file.tellg();
    if (size < 0)
        throw std::runtime_error("Failed to determine file size");

    std::vector<std::byte> buffer(static_cast<std::size_t>(size));
    file.seekg(0);

    if (!file.read(reinterpret_cast<char*>(buffer.data()), size))
        throw std::runtime_error("Failed to read file");

    return buffer;
}

bool validate_psf(const Array2D& psf, int width, int height)
{
    if (psf.w > width || psf.h > height) {
        std::printf("[ERROR] PSF must be smaller than source image.\n");
        return false;
    }

    if (psf.w <= 0 || psf.h <= 0 || psf.w % 2 == 0 || psf.h % 2 == 0) {
        std::printf("[ERROR] Invalid PSF dimensions: %d, %d\n", psf.w, psf.h);
        return false;
    }

    return true;
}

void print_help(std::FILE* stream)
{
    std::fputs(
        "usage: rl_deconv input.pgm psf.txt [options]\n"
        "\n"
        "  input.pgm        Observed image in PGM format.\n"
        "  psf.npy          FP64 .npy format file\n"
        "\n"
        "Options:\n"
        "  --iters <int>    Richardson-Lucy iteration count (default: 30).\n"
        "  --unit <path>    Compare CPU output against a text file formatted like psf.txt.\n"
        "  --benchmark      Report kernel timing statistics and optimized speedup over baseline.\n"
        "  --help           Show this help.\n",
        stream
    );
}

void print_bench_result(const BenchResult& base, const BenchResult& opt, int iters)
{
    std::printf("\n");
    std::printf("================ BENCHMARK RESULTS ================\n");
    std::printf("  RL iterations:    %d\n", iters);
    std::printf("  Warmup runs:      %d\n", WARMUP_RUNS);
    std::printf("  Benchmark runs:   %d\n", BENCHMARK_RUNS);
    std::printf("---------------------------------------------------\n");
    std::printf("  %-22s %12s %12s\n", "Metric", "Baseline", "Optimized");
    std::printf("---------------------------------------------------\n");
    std::printf("  %-22s %12.4f %12.4f\n", "Min (ms)", base.min_ms, opt.min_ms);
    std::printf("  %-22s %12.4f %12.4f\n", "Max (ms)", base.max_ms, opt.max_ms);
    std::printf("  %-22s %12.4f %12.4f\n", "Mean (ms)", base.avg_ms, opt.avg_ms);
    std::printf("  %-22s %12.4f %12.4f\n", "Median (ms)", base.median_ms, opt.median_ms);
    std::printf("  %-22s %12.4f %12.4f\n", "Median/iter (ms)",
           base.median_ms / iters, opt.median_ms / iters);
    std::printf("---------------------------------------------------\n");
    std::printf("  Speedup (median): %.2fx\n", base.median_ms / opt.median_ms);
    std::printf("===================================================\n\n");
}

bool run_unit_test(
    const std::string& unit_path, 
    const double* cpu_out,
    int width, 
    int height
) {
    Array2D unit_ref = load_array_2d(read_file_as_buf(unit_path));
    if (unit_ref.w != width && unit_ref.h != height) {
        std::printf("Supplied reference dimensions do not match source.\n");
        return false;
    }

    std::vector<float> cpu_out_f(width * height);
    for (std::size_t i{}; i < width * height; ++i)
        cpu_out_f[i] = static_cast<float>(cpu_out[i]);

    double relerr = verify_rl(cpu_out_f.data(), unit_ref.pixels.data(), width * height);
    print_verify_result(relerr, "UNIT");
    return relerr < MAX_TOL;
}

void run_benchmark(const Array2D& img, const Array2D& psf, const double* ref, int iters)
{
    const std::size_t n = img.pixels.size();
    std::vector<float> out(n);

    BenchResult baseBench;
    {
        RLContext ctx(img, psf, BASE_BLOCK_DIM);
        KernelParams params = ctx.to_params();
        init_baseline(ctx, img, psf);
        baseBench = benchmark_gpu(
            [&] { ctx.reset(); },
            [&] { run_baseline(params, iters); }
        );
        ctx.result_to_host(out.data());
    }
    print_verify_result(verify_rl(out.data(), ref, n), "BASELINE");

    BenchResult optBench;
    {
        RLContext ctx(img, psf, OPT_BLOCK_DIM);
        KernelParams params = ctx.to_params();
        init_optimized(ctx, img, psf);

        optBench = benchmark_gpu(
            [&] { ctx.reset(); },
            [&] { run_optimized(params, ctx.shared_bytes, iters); }
        );
        ctx.result_to_host(out.data());
    }
    print_verify_result(verify_rl(out.data(), ref, n), "OPTIMIZED");

    print_bench_result(baseBench, optBench, iters);
}

int main(int argc, char** argv)
{
    const std::vector<std::string_view> args(argv + 1, argv + argc);
    if (std::find(args.begin(), args.end(), "--help") != args.end()) {
        print_help(stdout);
        return 0;
    }

    Config config;
    Array2D img, psf;
    try {
        config = parse_arguments(args);
        img = load_array_2d(read_file_as_buf(config.image_path));
        psf = load_array_2d(read_file_as_buf(config.psf_path));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        print_help(stderr);
        return 1;
    }

    if (!validate_psf(psf, img.w, img.h)) return 1;

    std::printf("[INFO] Parameters:\n\tImage Size: (%d, %d), PSF size: (%d, %d), Iters: %d\n",
           img.w, img.h, psf.w, psf.h, config.iters);

    // Regular execution -- launch kernel, compute results, print output
    // --benchmark benchmark against GPU and CPU with verification
    // --unit verify the CPU implementation
    if (config.unit_path || config.benchmark) {
        std::vector<double> ref(std::size_t(img.w) * img.h);

        richardson_lucy_deconv_cpu(
            img.pixels.data(), 
            psf.pixels.data(), 
            ref.data(), 
            img.w,
            img.h,
            psf.w,
            psf.h,
            config.iters
        );

        if (config.unit_path && !run_unit_test(*config.unit_path, ref.data(), img.w, img.h))
            return 1;
        if (config.benchmark)
            run_benchmark(img, psf, ref.data(), config.iters);
    }

    std::vector<float> out(img.pixels.size());

    RLContext ctx(img, psf, OPT_BLOCK_DIM);
    KernelParams params = ctx.to_params();
    init_optimized(ctx, img, psf);
    run_optimized(params, ctx.shared_bytes, config.iters);
    ctx.result_to_host(out.data());

    std::string stem = std::filesystem::path{config.image_path}.stem().string();
    auto out_path = std::filesystem::path("data") / (stem + "_deconvolved.pgm");

    save_pgm(out_path.string(), img.w, img.h, out, img.maxval);

    std::printf("[INFO] Output saved at: %s\n", out_path.string().c_str());

    return 0;
}
