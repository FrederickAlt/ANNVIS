#include "neural_network.h"
#include <cuda_runtime.h>
#include <iostream>
#include "matrix_vect_sum.cuh"


Neural_Network::Neural_Network(int32_t num_layers, const int32_t *layer_widths, const double **buffers)
{
    // CUBLAS context    
    cublasCreate_v2(&handle);

    h_matrices = new double*[num_layers];
    h_biases = new double*[num_layers];
    d_matrices = new float*[num_layers];
    d_biases = new float*[num_layers];
    this->layer_widths = layer_widths;
    this->num_layers = num_layers;
    this->max_width = 0;
    for(int l_idx=0; l_idx<num_layers-1; l_idx++)
    {
        int buffer_idx = l_idx*2; //each layer has a matrix and a bias        
        int rows = layer_widths[l_idx + 1];
        int cols = layer_widths[l_idx];  
        h_matrices[l_idx] = new double[rows*cols];
        h_biases[l_idx] = new double[rows];              
        memccpy(h_matrices[l_idx], buffers[buffer_idx], rows*cols, sizeof(double));
        memccpy(h_biases[l_idx], buffers[buffer_idx+1], rows, sizeof(double));

        //don't want to mess with cuda kernels for casting, cpu casting to float
        float* float_matrix = new float[layer_widths[rows]*layer_widths[cols]];
        float* float_bias = new float[layer_widths[rows]];
        for(int j=0; j<rows*cols; j++){
            float_matrix[j] = (float)h_matrices[l_idx][j];
        }
        for(int j=0; j<rows; j++)
            float_bias[j] = (float)h_biases[l_idx][j];
        
        //copying to device
        //             (rows, cols, elemSize,          *A,       lda,    *B               ldb);
        // rows, cols is only for convenience and only used for copying.
        cublasSetMatrix(rows, cols, sizeof(float), float_matrix, rows, d_matrices[l_idx], rows);
        cublasSetVector(rows, sizeof(float), float_bias, 1, d_biases[l_idx], 1);

        delete[] float_matrix;
        delete[] float_bias;

        // for memory management later on
        if(layer_widths[l_idx] > max_width)
            max_width = layer_widths[l_idx];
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
/// @param X matrix of size nsamples*2
/// @param nsamples 
/// @param results 
void Neural_Network::evaluate(float *X, int nsamples, float *results) const
{
    // This is on the device 2 * nsamples matrix
    int X_rows = layer_widths[0];
    int X_cols = nsamples;
    float one = 1.0f;
    float zero = 0.0f;

    // We need to matrices. One input one output. The maximum elem they will hold is max_width*nsamples
    // If that overlflows memory we can use batching
    float *X_d,*Y_d;
    cudaMalloc((void**)&X_d, nsamples*this->max_width*sizeof(float));
    cudaMalloc((void**)&Y_d, nsamples*this->max_width*sizeof(float));
    cudaMemcpy(X_d, X, X_cols*X_rows*sizeof(float), cudaMemcpyHostToDevice);

    for(int l_idx=0; l_idx<num_layers-1; l_idx++)
    {
        std::cout << "Layer: " << l_idx << std::endl;
        // our resulting matrix dimensions
        int Y_rows = layer_widths[l_idx+1];
        int Y_cols = X_cols;
        // our weight matrix dimensions. A is transposed on the device (!). Thus we use CUBLAS_OP_T
        int A_rows = layer_widths[l_idx+1];
        int A_cols = layer_widths[l_idx];        
        float *A_d = d_matrices[l_idx];
        // the bias vector
        float *b_d = d_biases[l_idx];

        // Y = A^T * X        
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, A_rows, X_cols, A_cols, &one, A_d, A_cols, X_d, X_rows, &zero, Y_d, Y_rows);
        // copy Y,A,X to host and print them
        float *Y = new float[Y_rows*Y_cols];
        cudaMemcpy(Y, Y_d, Y_rows*Y_cols*sizeof(float), cudaMemcpyDeviceToHost);
        std::cout << "Y: " << std::endl;
        for(int i=0; i<Y_rows; i++)
        {
            for(int j=0; j<Y_cols; j++)
                std::cout << Y[i*Y_cols+j] << " ";
            std::cout << std::endl;
        }

        float *A = new float[A_rows*A_cols];
        cudaMemcpy(A, A_d, A_rows*A_cols*sizeof(float), cudaMemcpyDeviceToHost);
        std::cout << "A: " << std::endl;
        for(int i=0; i<A_rows; i++)
        {
            for(int j=0; j<A_cols; j++)
                std::cout << A[i*A_cols+j] << " ";
            std::cout << std::endl;
        }

        float *X = new float[X_rows*X_cols];
        cudaMemcpy(X, X_d, X_rows*X_cols*sizeof(float), cudaMemcpyDeviceToHost);
        std::cout << "X: " << std::endl;
        for(int i=0; i<X_rows; i++)
        {
            for(int j=0; j<X_cols; j++)
                std::cout << X[i*X_cols+j] << " ";
            std::cout << std::endl;
        }
        delete[] A;
        delete[] X;
        delete[] Y;

        std::cout << std::endl;
        // Y = ReLU(Y + b)        
        addVectorToMatrixColumns(Y_d, b_d, Y_rows, Y_cols);
        
        //set new dimensions
        X_rows = layer_widths[l_idx+1];
    }

    //copying back to host
    cudaMemcpy(results, X_d, X_rows*X_cols*sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(X_d);
    cudaFree(Y_d);

    return;
}
