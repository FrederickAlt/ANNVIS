#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stdio.h>

__global__ void cuda_sum_kernel(float *a, float *b, float *c, size_t size)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }

    c[idx] = a[idx] + b[idx];
}

// can be called from ctypes
extern "C" {void cuda_sum(float *a, float *b, float *c, size_t size)
{
    cuda_sum_kernel <<< ceil(size / 256.0), 256 >>> (a, b, c, size);

    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) 
       CUDA_PRINTF("CUDA error: %s\n", cudaGetErrorString(error));
            
}
}