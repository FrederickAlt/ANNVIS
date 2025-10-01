#pragma once

#include "basic_math.h"
struct Point;

class Neural_Network
{
    std::unique_ptr<Matrix[]> matrices;
    std::unique_ptr<Vector[]> biases;    
    size_t num_layers;    

    double relu(double val) const;
    Vector relu(Vector val) const;
    Vector transition(int layer_in, Vector input) const;
public:
    Neural_Network(int32_t num_arrays, int32_t** shapes, double** buffers);
    Neural_Network() : matrices(nullptr), biases(nullptr), num_layers(0) {};
    Neural_Network& operator=(Neural_Network&& other) = default;
    Neural_Network(Neural_Network&& other) = default;

    Vector evaluate(Vector input) const;
    Vector evaluate(Vector input, int out_layer, bool preact=false) const;
    void evaluate(Point input, int out_layer, bool preact=false) const;
};