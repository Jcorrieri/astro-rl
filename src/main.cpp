#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdio.h>
#include <string>
#include <vector>
#include "common.h"
#include "benchmark.h"
#include "context.h"

void print_bench_result(const BenchResult& base, const BenchResult& opt, int iters)
{
    printf("\n");
    printf("================ BENCHMARK RESULTS ================\n");
    printf("  RL iterations:    %d\n", iters);
    printf("  Warmup runs:      %d\n", WARMUP_RUNS);
    printf("  Benchmark runs:   %d\n", BENCHMARK_RUNS);
    printf("---------------------------------------------------\n");
    printf("  %-22s %12s %12s\n", "Metric", "Baseline", "Optimized");
    printf("---------------------------------------------------\n");
    printf("  %-22s %12.4f %12.4f\n", "Min (ms)", base.min_ms, opt.min_ms);
    printf("  %-22s %12.4f %12.4f\n", "Max (ms)", base.max_ms, opt.max_ms);
    printf("  %-22s %12.4f %12.4f\n", "Mean (ms)", base.avg_ms, opt.avg_ms);
    printf("  %-22s %12.4f %12.4f\n", "Median (ms)", base.median_ms, opt.median_ms);
    printf("  %-22s %12.4f %12.4f\n", "Median/iter (ms)",
           base.median_ms / iters, opt.median_ms / iters);
    printf("  %-22s %12s %12s\n", "Verification",
           base.passed ? "PASS" : "FAIL",
           opt.passed ? "PASS" : "FAIL");
    printf("---------------------------------------------------\n");
    printf("  Speedup (median): %.2fx\n", base.median_ms / opt.median_ms);
    printf("===================================================\n\n");
}

bool validate_psf(Array2D& psf, int width, int height)
{
    if (psf.w > width || psf.h > height) {
        printf("[ERROR] PSF must be smaller than source image.\n");
        return false;
    }

    if (psf.w <= 0 || psf.h <= 0 || psf.w % 2 == 0 || psf.h % 2 == 0) {
        printf("[ERROR] Invalid PSF dimensions");
        return false;
    }

    return true;
}

bool run_unit_test(
    const std::string& unit_path, 
    const double* cpu_out,
    int width, 
    int height
) {
    Array2D unit_ref = parse_array_2D(unit_path);

    if (unit_ref.w != width && unit_ref.h != height) {
        printf("Supplied reference dimensions do not match source.\n");
        return false;
    }

    double relerr = verify_rl<double>(cpu_out, unit_ref.pixels.data(), width * height);
    print_verify_result(relerr, "UNIT");
    return relerr < MAX_TOL;
}

void print_help() {};

void run_benchmark(const Array2D& image, const Array2D& psf, const double* ref, int iters)
{
    const size_t n = image.pixels.size();
    std::vector<float> out(n);

    BenchResult baseBench;
    {
        BaselineRLContext ctx{image, psf};
        baseBench = benchmark_gpu(
            [&] { ctx.reset(); },
            [&] { ctx.run(iters); }
        );
        ctx.resultToHost(out.data());
    }
    print_verify_result(verify_rl<float>(out.data(), ref, n), "BASELINE");

    BenchResult optBench;
    {
        OptimizedRLContext ctx{image, psf}; 
        optBench = benchmark_gpu(
            [&] { ctx.reset(); },
            [&] { ctx.run(iters); }
        );
        ctx.resultToHost(out.data());
    }
    print_verify_result(verify_rl<float>(out.data(), ref, n), "OPTIMIZED");

    print_bench_result(baseBench, optBench, iters);
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr, "Usage: %s input.pgm kernel.psf --iters <iters>\n", argv[0]);
        return 1;
    }

    Array2D image = load_pgm(argv[1]);
    int width = image.w, height = image.h;
    std::string stem = std::filesystem::path{argv[1]}.stem().string();

    Array2D psf = parse_array_2D(argv[2]);
    if (!validate_psf(psf, width, height)) return 1;

    int iters = 30;
    bool unit{}, benchmark{}; 
    std::string unit_path;

    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--iters") == 0) {
            iters = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--unit") == 0) {
            unit = true;
            unit_path = argv[++i];
        } else if (strcmp(argv[i], "--benchmark") == 0) {
            benchmark = true;
        }
    }

    printf("[INFO] Parameters:\n\tImage Size: (%d, %d), PSF size: (%d, %d), Iters: %d\n", 
           width, height, psf.w, psf.h, iters);

    if (unit || benchmark) {
        std::vector<double> ref(std::size_t(image.w) * image.h);

        richardson_lucy_deconv_cpu(
            image.pixels.data(), 
            psf.pixels.data(), 
            psf.pixels.data(), // TODO: Add explicit flip fn
            ref.data(), 
            image.w,
            image.h,
            psf.w,
            psf.h,
            iters
        );

        if (unit && !run_unit_test(unit_path, ref.data(), width, height))
            return 1;
        if (benchmark)
            run_benchmark(image, psf, ref.data(), iters);
    }

    // Regular execution -- launch kernel, compute results, print output
    // --benchmark benchmark against GPU and CPU with verification
    // --unit verify the CPU implementation

    // NOTE: Still saves CPU image

    // auto out_path = std::filesystem::path("data") / (stem + "_deconvolved.pgm");
    //
    // save_pgm(out_path.string(), width, height, ref, image.maxval);
    //
    // printf("[INFO] Output saved at: %s\n", out_path.string().c_str());

    return 0;
}
