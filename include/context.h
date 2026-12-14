#ifndef CUDA_IMG_PROC_CONTEXT_H
#define CUDA_IMG_PROC_CONTEXT_H

#include <vector_types.h>
#include <cuda_runtime_api.h>
#include <cuda_runtime.h>
#include "cuda_check.h"
#include "common.h"

template <typename T>
class DevicePtr {
public:
    DevicePtr(size_t count)
    { 
        CUDA_CHECK(cudaMalloc(&m_ptr, count * sizeof(T))); 
    }

    ~DevicePtr() { if (m_ptr) CUDA_CHECK(cudaFree(m_ptr)); }

    DevicePtr(const DevicePtr&) = delete;
    DevicePtr& operator=(const DevicePtr&) = delete;
    DevicePtr(const DevicePtr&& other) noexcept;
    DevicePtr& operator=(DevicePtr& ptr2) noexcept;

    void copyToDevice(T* data, size_t bytes)
    {
        CUDA_CHECK(cudaMemcpy(m_ptr, data, bytes, cudaMemcpyHostToDevice));
    };

    void copyToHost(T* buffer, size_t bytes)
    {
        CUDA_CHECK(cudaMemcpy(buffer, m_ptr, bytes, cudaMemcpyDeviceToHost));
    };

    constexpr T* get() { return m_ptr; };
private:
    T* m_ptr = nullptr;
};

class RLContext
{
protected:
    size_t n, k;
    dim3 threads_per_block, blocks;
    int img_w, img_h, psf_w, psf_h;
    DevicePtr<float> obs_d, est_d, scratch_d, psf_d;

public:
    RLContext(const Array2D& image, const Array2D& psf, size_t bw, size_t bh);
    virtual ~RLContext() = default;
    virtual void run(int iters) = 0;
    void reset();
    void resultToHost(float* buffer);
};

class BaselineRLContext : public RLContext
{
public:
    BaselineRLContext(const Array2D& in, const Array2D& psf);
    void run(int iters) final override;
};

class OptimizedRLContext : public RLContext
{
private: 
    size_t shared_bytes;

public:
    OptimizedRLContext(const Array2D& in, const Array2D& psf);
    void run(int iters) final override;
};

#endif
