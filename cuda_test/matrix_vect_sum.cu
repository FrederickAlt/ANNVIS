#include <cuda_runtime.h>
#include "matrix_vect_sum.cuh"
#include <stdio.h>

__global__ void addVectorToMatrixColumnsKernel(float *matrix, const float *vector, int rows, int cols) {
    extern __shared__ float sharedVector[];

    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Load the vector into shared memory
    if (threadIdx.x < rows) {
        sharedVector[threadIdx.x] = vector[threadIdx.x];
    }
    __syncthreads();  // Ensure the vector is fully loaded

    if (col < cols) {
        for (int row = 0; row < rows; ++row) {
            int idx = col * rows + row;
            matrix[idx] += sharedVector[row];
            matrix[idx] = matrix[idx] > 0 ? matrix[idx] : 0;            
        }
    }
}

__host__ void addVectorToMatrixColumns(float *d_matrix, const float *d_vector, int rows, int cols) {

    //particularly ugly way to round up
    int rounded_Grid = (cols + 255 - 1) / 256;

    addVectorToMatrixColumnsKernel<<<rounded_Grid, 256, rows * sizeof(float)>>>(d_matrix, d_vector, rows, cols);
}

