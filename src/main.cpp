#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdio.h>
#include <string>
#include <vector>
#include <chrono>
#include "common.h"

void print_bench_result(const BenchResult& res, int iters)
{
    printf("\n");
    printf("========== BENCHMARK RESULTS ==========\n");
    printf("  RL iterations:    %d\n", iters);
    printf("  Warmup runs:      %d\n", WARMUP_RUNS);
    printf("  Benchmark runs:   %d\n", BENCHMARK_RUNS);
    printf("---------------------------------------\n");
    printf("  %-10s %11s %12s\n", "Metric", "Total (ms)", "Per iter (ms)");
    printf("---------------------------------------\n");
    printf("  %-10s %11.4f %12.4f\n", "Min", res.min_ms, res.min_ms / iters);
    printf("  %-10s %11.4f %12.4f\n", "Max", res.max_ms, res.max_ms / iters);
    printf("  %-10s %11.4f %12.4f\n", "Mean", res.avg_ms, res.avg_ms / iters);
    printf("  %-10s %11.4f %12.4f\n", "Median", res.median_ms, res.median_ms / iters);
    printf("=======================================\n\n");
}

void print_end_to_end_result(double cpu_ms, double base_ms, double opt_ms) {
    printf("\n");
    printf("========== END-TO-END TIMING ==========\n");
    printf("  Includes setup and memory overhead.  \n");
    printf("---------------------------------------\n");
    printf("  %-10s %11s %12s\n", "CPU Time (ms)", "Baseline Time (ms)", "Optimized Time (ms)");
    printf("---------------------------------------\n");
    printf("  %-10f %11.4f %12.4f\n", cpu_ms, base_ms, opt_ms);
    printf("=======================================\n\n");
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
    const double* out,
    int width, 
    int height
) {
    Array2D unit_ref = parse_array_2D(unit_path);

    if (unit_ref.w != width && unit_ref.h != height) {
        printf("Supplied reference dimensions do not match source.\n");
        return false;
    }

    double relerr = verify_rl<double>(out, unit_ref.pixels.data(), width * height);

    const char* result = relerr < MAX_TOL ? "PASSED" : "FAILED";
    printf("[DEBUG] VERIFY UNIT %s | diff: %f, tol: %f\n", result, relerr, MAX_TOL);

    return relerr < MAX_TOL;
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr, "Usage: %s input.pgm kernel.psf --iters <iters> --unit <ref.pgm> --bench-e2e\n", argv[0]);
        return 1;
    }

    Array2D image = load_pgm(argv[1]);
    int width = image.w, height = image.h;
    std::string stem = std::filesystem::path{argv[1]}.stem().string();

    Array2D psf = parse_array_2D(argv[2]);
    if (!validate_psf(psf, width, height)) return 1;

    int iters = 30;
    bool unit = false, bench_e2e = false;
    std::string unit_path;

    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--iters") == 0) {
            iters = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--unit") == 0) {
            unit = true;
            unit_path = argv[++i];
        } else if (strcmp(argv[i], "--bench-e2e") == 0) {
            bench_e2e = true;
        }
    }

    std::vector<double> ref(std::size_t(width) * height);

    printf("[INFO] Parameters:\n\tImage Size: (%d, %d), PSF size: (%d, %d), Iters: %d\n", 
           width, height, psf.w, psf.h, iters);

    if (bench_e2e) // Warm up run
        richardson_lucy_deconv_cpu(
            image.pixels.data(), 
            psf.pixels.data(), 
            psf.pixels.data(), // TODO: Add explicit flip fn
            ref.data(), 
            width,
            height,
            psf.w,
            psf.h,
            iters
        );

    auto start = std::chrono::steady_clock::now();
    
    richardson_lucy_deconv_cpu(
        image.pixels.data(), 
        psf.pixels.data(), 
        psf.pixels.data(), // TODO: Add explicit flip fn
        ref.data(), 
        width,
        height,
        psf.w,
        psf.h,
        iters
    );

    auto end = std::chrono::steady_clock::now();

    double cpu_elapsed_ms =
        std::chrono::duration<double, std::milli>(end - start).count();

    if (unit)
        if (!run_unit_test(unit_path, ref.data(), width, height)) return 1;

    printf("[INFO] Baseline kernel:\n");

    double base_elapsed_ms = run_baseline(image, psf, ref.data(), iters, !bench_e2e);
    
    printf("[INFO] Optimized kernel:\n");
    double opt_elapsed_ms = run_optimized(image, psf, ref.data(), iters, !bench_e2e);

    if (bench_e2e) 
        print_end_to_end_result(cpu_elapsed_ms, base_elapsed_ms, opt_elapsed_ms);

    // NOTE: Still saves CPU image

    // auto out_path = std::filesystem::path("data") / (stem + "_deconvolved.pgm");
    //
    // save_pgm(out_path.string(), width, height, ref, image.maxval);
    //
    // printf("[INFO] Output saved at: %s\n", out_path.string().c_str());

    return 0;
}
