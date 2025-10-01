/**
It would be desirable to implement the neural network completely in CUDA C++ and avoid communication with the CPU and thus python
that copies data between CPU and GPU. This is a test implementation to see how this could be done. Not used as of now.
*/

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <iostream>
#include "neural_network.cuh"

#define TILE_WIDTH 128
#define BLOCKSIZE 1024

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


// output is of shape (layer_width, batchsize) column major
__global__ void addBiasAndReLU(float *output, const float *bias, int layer_width, int batchsize) {
    int blocks_per_col = ceil(layer_width/blockDim.x); // how many blocks it takes to fill a column
    int tile_idx = blockIdx.x / blocks_per_col; // which column this block is in
    int block_inter_col_idx = blockIdx.x % blocks_per_col; // which row this block is in
    int row_idx = threadIdx.x + block_inter_col_idx * blockDim.x; // which row this thread is in
    __shared__ float sharedBias[BLOCKSIZE]; // Shared memory for bias
    
    // Load bias into shared memory
    if (threadIdx.x < layer_width) {
        sharedBias[threadIdx.x] = bias[threadIdx.x];
    }
    __syncthreads();

    // Apply bias and ReLU activation
    if (row_idx < layer_width) {
        for(int i =0; i < TILE_WIDTH; i++){
            int row = row_idx;
            int col = tile_idx * TILE_WIDTH + i;
            if(col < batchsize){
                output[col * layer_width + row] = max(0.0f, output[col * layer_width + row] + sharedBias[row]);
            }
        }
    }
}

__global__ void addBias(float *output, const float *bias, int layer_width, int batchsize) {
    int blocks_per_col = ceil(layer_width/blockDim.x); // how many blocks it takes to fill a column
    int tile_idx = blockIdx.x / blocks_per_col; // which column this block is in
    int block_inter_col_idx = blockIdx.x % blocks_per_col; // which row this block is in
    int row_idx = threadIdx.x + block_inter_col_idx * blockDim.x; // which row this thread is in
    __shared__ float sharedBias[BLOCKSIZE]; // Shared memory for bias
    
    // Load bias into shared memory
    if (threadIdx.x < layer_width) {
        sharedBias[threadIdx.x] = bias[threadIdx.x];
    }
    __syncthreads();

    // Apply bias and ReLU activation
    if (row_idx < layer_width) {
        for(int i =0; i < TILE_WIDTH; i++){
            int row = row_idx;
            int col = tile_idx * TILE_WIDTH + i;
            if(col < batchsize){
                output[col * layer_width + row] = output[col * layer_width + row] + sharedBias[row];
            }
        }
    }
}

neural_network::neural_network(float **weights, float **biases, int num_layers, int *layer_sizes)
{
    // Create and initialize cuBLAS context
    cublasHandle;
    CHECK_CUBLAS(cublasCreate(&cublasHandle));
    
    this->num_layers = num_layers;

    this->layer_sizes = new int[num_layers];
    memccpy(this->layer_sizes, layer_sizes, num_layers, sizeof(int));

    this->max_width=layer_sizes[0];

    for(int i = 1; i < num_layers; i++){
        if(layer_sizes[i] > this->max_width){
            this->max_width = layer_sizes[i];
        }
    }

    // Allocate pointer memory for weights and biases
    float **d_weights = new float*[num_layers];
    float **d_biases = new float*[num_layers];
    
    for(int l = 0; l < num_layers; l++){
        int rows = layer_sizes[l+1];
        int cols = layer_sizes[l];
        // Allocate device memory
        CHECK_CUDA(cudaMalloc(&d_weights[l], sizeof(float) * rows * cols));
        CHECK_CUDA(cudaMalloc(&d_biases[l], sizeof(float) * rows));

        // Copy data from host to device
        CHECK_CUDA(cudaMemcpy(d_weights[l], weights[l], sizeof(float) * rows * cols, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_biases[l], biases[l], sizeof(float) * rows, cudaMemcpyHostToDevice));
        }
}

neural_network::~neural_network()
{
    // Cleanup
    for(int l = 0; l < num_layers; l++){
        cudaFree(d_weights[l]);
        cudaFree(d_biases[l]);
    }
    cublasDestroy(cublasHandle);
}

void neural_network::transition(float *d_input, float *d_output, int layer, int batch_size, bool preact = false)
{
    const float alpha = 1.0f;
    const float beta = 0.0f;

    int rows = layer_sizes[layer+1];
    int cols = layer_sizes[layer];

    // Transpose the weights matrix for cuBLAS. Effectively we calc (X * W^T)^T on the device which is X * W^T on the host
    CHECK_CUBLAS(cublasSgemm(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
                             rows, batch_size, cols,
                             &alpha, 
                             d_weights[layer], rows, 
                             d_input, cols, 
                             &beta, 
                             d_output, rows));

    if (!preact){
        // Apply only bias
        // d_output is of shape (rows, batch_size) on the device         
        int blocksize = min(BLOCKSIZE, rows);
        int block_per_col = ceil(rows/blocksize);
        int gridsize = block_per_col * ceil(batch_size/TILE_WIDTH);
        addBias<<<gridsize, blocksize>>>(d_output, d_biases[layer], layer_sizes[layer+1], batch_size);
    }    
    else{
        // Apply bias and ReLU activation
        int blocksize = min(BLOCKSIZE, rows);
        int block_per_col = ceil(rows/blocksize);
        int gridsize = block_per_col * ceil(batch_size/TILE_WIDTH);
        addBiasAndReLU<<<gridsize, blocksize>>>(d_output, d_biases[layer], layer_sizes[layer+1], batch_size);
    }    
}

// Forward pass through the neural network till preactivation of layer
// d_input: of shape (batch_size, input_size)
// d_output: of shape (batch_size, layer_sizes[layer])
void neural_network::forward(float *d_input, float *d_output, int layer, int batch_size)
{
    float * d_X;
    float * d_Y;

    // universal holders of intermediate results
    CHECK_CUDA(cudaMalloc(&d_X, sizeof(float) * batch_size * this->max_width));
    CHECK_CUDA(cudaMalloc(&d_Y, sizeof(float) * batch_size * this->max_width));

    // Copy data from old input to new input
    CHECK_CUDA(cudaMemcpy(d_X, d_input, sizeof(float) * batch_size * this->layer_sizes[0], cudaMemcpyDeviceToDevice));

    for(int l=0; l< layer-1; l++){
        transition(d_X, d_Y, l, batch_size, false);
        float *temp = d_X;
        d_X = d_Y;
        d_Y = temp;
    }
    transition(d_X, d_Y, layer-1, batch_size, true); //last one without ReLU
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