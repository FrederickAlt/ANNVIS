#pragma once

#include "basic_math.h"

class Neural_Network
{
    Matrix* matrices;
    Vector* biases;
    size_t num_layers;    

    double relu(double val) const;
    Vector relu(Vector val) const;
    Vector transition(int layer_in, Vector input) const;
public:
    Neural_Network(int32_t num_arrays, int32_t** shapes, double** buffers);
    Neural_Network() : matrices(nullptr), biases(nullptr), num_layers(0) {};
    ~Neural_Network();

    Vector evaluate(Vector input) const;
    Vector evaluate(Vector input, int out_layer) const;
};