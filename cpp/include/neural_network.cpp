#include "neural_network.h"

double Neural_Network::relu(double val) const
{
    return val > 0 ? val : 0;
}

Vector Neural_Network::relu(Vector val) const
{
    for(size_t i = 0; i < val.rows(); i++){
        val[i] = relu(val[i]);
    }
    return val;
}

// transition from postactivation to preactivation of layer
Vector Neural_Network::transition(int layer, Vector input) const
{
    return (matrices[layer] * input) + biases[layer];
}


Neural_Network::Neural_Network(int32_t num_arrays, int32_t **shapes, double **buffers)
{
    #ifdef DEBUG
    if(num_arrays % 2 != 0){
        throw std::invalid_argument("num_arrays must be even");
    }
    #endif

    num_layers = num_arrays / 2;

    matrices = new Matrix[num_layers];
    biases = new Vector[num_layers];

    for (int i = 0; i < num_arrays; i += 2)
    {
        matrices[i / 2] = std::move(Matrix(shapes[i][0], shapes[i][1], buffers[i]));
        biases[i / 2] = std::move(Vector(shapes[i + 1][0], buffers[i + 1]));
    }
}

Neural_Network::~Neural_Network()
{
    if(matrices){
        delete[] matrices;
        matrices = nullptr;
    }
    if(biases)
    {
        delete[] biases;
        biases = nullptr;
    }
}

Vector Neural_Network::evaluate(Vector input) const
{
    return transition(num_layers,evaluate(input, num_layers-1));
}

Vector Neural_Network::evaluate(Vector input, int out_layer) const
{
    for(int layer = 0; layer < out_layer; layer++){
        input = transition(layer, input);
        input = relu(input);
    }
    for(size_t row = 0; row < input.rows(); row++){
        if(input[row] < 0){
            throw std::runtime_error("Negative value in output layer");
        }
    }
    return input;
}
