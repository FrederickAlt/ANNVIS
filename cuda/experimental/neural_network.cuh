/**
It would be desirable to implement the neural network completely in CUDA C++ and avoid communication with the CPU and thus python
that copies data between CPU and GPU. This is a test implementation to see how this could be done. Not used as of now.
*/

class neural_network
{
private:
    float **d_weights, **d_biases;
    int *layer_sizes;
    int num_layers;
    int max_width;
    cublasHandle_t cublasHandle;

void transition(float *d_input, float *d_output, int layer, int batch_size, bool preact);

public:
 neural_network(float **weights, float **biases, int num_layers, int *layer_sizes);     
 ~neural_network();
void forward(float *d_input, float *d_output, int layer, int batch_size);
};