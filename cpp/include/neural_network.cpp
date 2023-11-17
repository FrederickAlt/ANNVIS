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


Neural_Network::Neural_Network(int32_t num_arrays, int32_t **shapes, double **buffers) :
    matrices(std::make_unique<Matrix[]>(num_arrays / 2)), biases(std::make_unique<Vector[]>(num_arrays / 2)), num_layers(0)
{
    #ifdef DEBUG
    if(num_arrays % 2 != 0){
        throw std::invalid_argument("num_arrays must be even");
    }
    #endif

    for (int i = 0; i < num_arrays; i += 2)
    {
        matrices[i / 2] = Matrix(shapes[i][0], shapes[i][1], buffers[i]);
        biases[i / 2] = Vector(shapes[i + 1][0], buffers[i + 1]);
    }
}

Vector Neural_Network::evaluate(Vector input) const
{
    return transition(num_layers,evaluate(input, num_layers-1,true));
}

Vector Neural_Network::evaluate(Vector input, int out_layer,bool preact) const
{
    for(int layer = 0; layer < out_layer; layer++){
        input = transition(layer, input);
        if(!preact)
            input = relu(input);
        else if(layer != out_layer-1)
            input = relu(input);
    }
    #if DEBUG>0
    if(!preact)
        for(size_t row = 0; row < input.rows(); row++){
            if(input[row] < 0){
                throw std::runtime_error("Negative value " + std::to_string(input[row]) + " in post activations");
            }
        }
    #endif
    return input;
}
