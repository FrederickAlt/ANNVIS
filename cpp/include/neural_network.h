#pragma once
#include <cublas_v2.h>
struct Point;

class Neural_Network
{
    double** h_matrices;
    double** h_biases;
    float** d_matrices;
    float** d_biases;
    size_t num_layers;
    const int32_t* layer_widths;
    cublasHandle_t handle;
    int32_t max_width;

public:
    Neural_Network(int32_t num_arrays, const int32_t* layer_widths, const double** buffers);
    ~Neural_Network();
    //delete everything, should not be used
    Neural_Network(const Neural_Network&) = delete;
    Neural_Network& operator=(const Neural_Network&) = delete;
    Neural_Network(Neural_Network&&) = delete;
    Neural_Network& operator=(Neural_Network&&) = delete;

    void evaluate(float* input, int nsamples, float* results) const;
    //void evaluate(float* input, int nsamples, float* results, int out_layer, bool preact=false) const;
};