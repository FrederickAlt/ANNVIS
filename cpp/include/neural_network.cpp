#include "neural_network.h"
#include <cuda_runtime.h>

Neural_Network::Neural_Network(int32_t num_arrays, int32_t *shapes, double **buffers)
{
    // CUBLAS context    
    cublasCreate_v2(&handle);

    h_matrices = new double*[num_arrays];
    h_biases = new double*[num_arrays];
    d_matrices = new float*[num_arrays];
    d_biases = new float*[num_arrays];
    this->shapes = shapes;
    for(int i=0; i<num_arrays; i++)
    {
        int base_idx = i*2;
        //don't want to mess with cuda kernels for casting
        float* float_matrix = new float[shapes[i]*shapes[i+1]];
        float* float_bias = new float[shapes[i]];
        h_matrices[i] = buffers[base_idx];
        h_biases[i] = buffers[base_idx+1];
        for(int j=0; j<shapes[i]*shapes[i+1]; j++)
            float_matrix[j] = (float)h_matrices[i][j];
        for(int j=0; j<shapes[i]; j++)
            float_bias[j] = (float)h_biases[i][j];
        cudaMalloc(&d_matrices[i], shapes[i]*shapes[i+1]);
        cudaMalloc(&d_biases[i], shapes[i]);
        cublasSetMatrix(shapes[i], shapes[i+1], sizeof(float), float_matrix, shapes[i], d_matrices[i], shapes[i]);
        cublasSetVector(shapes[i], sizeof(float), float_bias, 1, d_biases[i], 1);

        delete[] float_matrix;
        delete[] float_bias;
    }
}

Neural_Network::~Neural_Network()
{
    for(int i=0; i<num_layers; i++)
    {
        cudaFree(d_matrices[i]);
        cudaFree(d_biases[i]);
    }
    delete[] h_matrices;
    delete[] h_biases;
    delete[] d_matrices;
    delete[] d_biases;
    cublasDestroy_v2(handle);
}

/// @brief 
/// @param input matrix of size nsamples*2
/// @param nsamples 
/// @param results 
void Neural_Network::evaluate(float *input, int nsamples, float *results) const
{
    int sample_dim = 2;
    float alpha = 1.0f;
    float beta = 0.0f;

    float* current_input;
    float* current_output;
    cublasSetMatrix(nsamples, sample_dim, sizeof(float), input, nsamples, current_input, nsamples);
    cudaMalloc(&current_output, nsamples*shapes[num_layers-2]);
    

    
}
