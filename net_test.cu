/**
It would be desirable to implement the neural network completely in CUDA C++ and avoid communication with the CPU and thus python
that copies data between CPU and GPU. This is a test implementation to see how this could be done. Not used as of now.
*/


#include <iostream>
#include <cublas_v2.h>
#include <cuda_runtime.h>

// CUDA error checker 
#define CHECK_CUDA(call) do { \
    cudaError_t error = call; \
    if (error != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(error) \
                  << ", File: " << __FILE__ << ", Line: " << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
} while (0) //avoid dangling else problems if the macro is used in if else statements without brackets

// cuBLAS error checker
#define CHECK_CUBLAS(status) do { \
    cublasStatus_t error = status; \
    if (error != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "cuBLAS Error: " << error \
                  << ", File: " << __FILE__ << ", Line: " << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
} while (0) //avoid dangling else problems if the macro is used in if else statements without brackets

// Kernel to apply ReLU activation
__global__ void reluActivation(float *input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        input[idx] = max(0.0f, input[idx]);
    }
}

// Main program
int main() {
    // Example parameters for a simple neural net layer
    int batchSize = 2; // Now we are handling 2 inputs at once
    int inputSize = 4; // Input vector size remains the same
    int outputSize = 2; // Output vector size remains the same

    // Allocate and initialize host memory for batched inputs
    float h_input[batchSize * inputSize] = {1.0f, 2.0f, 3.0f, 4.0f, // First input
                                            1.5f, 2.5f, 3.5f, 4.5f}; // Second input
    float h_weights[inputSize * outputSize] = { // Weights remain the same
        0.5f, -0.5f,
        0.3f, 0.8f,
        -0.2f, 0.1f,
        0.6f, -0.1f
    };
    float h_output[batchSize * outputSize]; // Output needs to accommodate all batches

    float *d_input, *d_weights, *d_output;

    // Allocate device memory
    CHECK_CUDA(cudaMalloc(&d_input, sizeof(float) * batchSize * inputSize));
    CHECK_CUDA(cudaMalloc(&d_weights, sizeof(float) * inputSize * outputSize));
    CHECK_CUDA(cudaMalloc(&d_output, sizeof(float) * batchSize * outputSize));

    // Copy data from host to device
    CHECK_CUDA(cudaMemcpy(d_input, h_input, sizeof(float) * batchSize * inputSize, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_weights, h_weights, sizeof(float) * inputSize * outputSize, cudaMemcpyHostToDevice));

    // Create and initialize cuBLAS context
    cublasHandle_t cublasHandle;
    CHECK_CUBLAS(cublasCreate(&cublasHandle));

    // Perform the matrix multiplication for the fully connected layer: output = weights * input
    // Note: Leading dimension parameters and batch sizes are adjusted for batched operations
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CHECK_CUBLAS(cublasSgemm(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, 
                             outputSize, batchSize, inputSize, 
                             &alpha, 
                             d_weights, outputSize, 
                             d_input, inputSize, 
                             &beta, 
                             d_output, outputSize));

    // Apply ReLU activation across all elements
    reluActivation<<<(batchSize * outputSize + 255) / 256, 256>>>(d_output, batchSize * outputSize);

    // Copy the result back to host memory
    CHECK_CUDA(cudaMemcpy(h_output, d_output, sizeof(float) * batchSize * outputSize, cudaMemcpyDeviceToHost));

    // Print the output for each input in the batch
    std::cout << "Output after fully connected layer and ReLU activation for each input in the batch:" << std::endl;
    for (int batch = 0; batch < batchSize; batch++)
    {
        std::cout << "Output for input " << (batch + 1) << ": ";
        for (int i = 0; i < outputSize; i++) {
            std::cout << h_output[batch * outputSize + i] << " ";
        }
        std::cout << std::endl;
    }

    // Cleanup
    cudaFree(d_input);
    cudaFree(d_weights);
    cudaFree(d_output);
    cublasDestroy(cublasHandle);

    return 0;
}


class neural_network
{
private:
    /* data */
public:
 neural_network(float *weights, float *biases, int num_layers, int *layer_sizes);     
};