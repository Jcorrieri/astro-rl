#ifndef CUDA_IMG_PROC_CONTEXT_H
#define CUDA_IMG_PROC_CONTEXT_H

#include <cuda_runtime.h>
#include "cuda_check.h"

struct Array2D; struct KernelParams;

template <typename T>
class DevicePtr {
public:
    DevicePtr(std::size_t count)
    { 
        CUDA_CHECK(cudaMalloc(&m_ptr, count * sizeof(T))); 
    }

    ~DevicePtr() { if (m_ptr) CUDA_CHECK(cudaFree(m_ptr)); }

    DevicePtr(const DevicePtr&) = delete;
    DevicePtr& operator=(const DevicePtr&) = delete;
    DevicePtr(const DevicePtr&& other) noexcept;
    DevicePtr& operator=(DevicePtr& ptr2) noexcept;

    void copyToDevice(T* data, std::size_t bytes)
    {
        CUDA_CHECK(cudaMemcpy(m_ptr, data, bytes, cudaMemcpyHostToDevice));
    };

    void copyToHost(T* buffer, std::size_t bytes)
    {
        CUDA_CHECK(cudaMemcpy(buffer, m_ptr, bytes, cudaMemcpyDeviceToHost));
    };

    constexpr T* get() const { return m_ptr; };
private:
    T* m_ptr = nullptr;
};

struct RLContext {
    dim3 block_dim, num_blocks;
    std::size_t n, k, shared_bytes;
    int img_w, img_h, psf_w, psf_h; 
    DevicePtr<float> obs_d, est_d, scratch_d, psf_d;

    RLContext(const Array2D& img, const Array2D& psf, dim3 block_dim);
    KernelParams to_params();
    void reset();
    void result_to_host(float* buffer);
};

void init_baseline(RLContext& ctx, const Array2D& img, const Array2D& psf);
void init_optimized(RLContext& ctx, const Array2D& img, const Array2D& psf);

#endif
