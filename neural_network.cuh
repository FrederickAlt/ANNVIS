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