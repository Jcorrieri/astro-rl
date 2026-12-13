#ifndef CUDA_IMG_PROC_BENCHMARK_H
#define CUDA_IMG_PROC_BENCHMARK_H

#include <algorithm>
#include <vector>
#include "cuda_runtime_api.h"
#include "cuda_check.h"

#define BENCHMARK_RUNS 10
#define WARMUP_RUNS 5

struct BenchResult {
    float min_ms = 0.0f;
    float max_ms = 0.0f;
    float avg_ms = 0.0f;
    float median_ms = 0.0f;
    bool passed = false;
};

struct GpuTimer {
    cudaEvent_t start, end;
    GpuTimer() {CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&end));}
    ~GpuTimer() {cudaEventDestroy(start); cudaEventDestroy(end);}
    void start_timer() {CUDA_CHECK(cudaEventRecord(start));}
    float stop_timer() {
        CUDA_CHECK(cudaEventRecord(end));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
        return ms;
    }
};

template <typename ResetFn, typename RunFn>
BenchResult benchmark_gpu(ResetFn reset, RunFn run_iters)
{
    static_assert(BENCHMARK_RUNS > 0);
    static_assert(WARMUP_RUNS >= 0);

    // Untimed warmup runs.
    for (int r = 0; r < WARMUP_RUNS; ++r) {
        reset();
        run_iters();
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    BenchResult result;
    GpuTimer timer;

    std::vector<float> timings;
    timings.reserve(BENCHMARK_RUNS);

    float total = 0.0f;

    // Timed benchmark runs.
    for (int r = 0; r < BENCHMARK_RUNS; ++r) {
        reset();

        timer.start_timer();
        run_iters();
        float ms = timer.stop_timer();

        timings.push_back(ms);
        total += ms;
    }

    // Calculate statistics.
    std::sort(timings.begin(), timings.end());

    result.min_ms = timings.front();
    result.max_ms = timings.back();
    result.avg_ms = total / BENCHMARK_RUNS;

    const size_t mid = timings.size() / 2;

    if (timings.size() % 2 == 0)
        result.median_ms = (timings[mid - 1] + timings[mid]) / 2.0f;
    else
        result.median_ms = timings[mid];

    return result;
}

#endif
