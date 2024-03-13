#include "neural_network.h"
#include <cuda_runtime.h>
#include <iostream>
#include "matrix_vect_sum.cuh"

using std::cout;
using std::endl;

int main() {
    int num_layers = 3;
    int layer_widths[] = {2, 3, 2};

    double weight1[] = {1, 2, 3, 4, 5, 6};
    double weight2[] = {7, 8, 9, 10, 11, 12};
    double bias1[] = {13, 14, 15};
    double bias2[] = {16, 17};
    double* buffers[] = {weight1, bias1, weight2, bias2};

    Neural_Network nn(num_layers, layer_widths, (const double**)buffers);

    float input[] = {1, 2, 3, 4, 5, 6};
    // 3x2 matrix
    float results[6];

    nn.evaluate(input, 3, results);

    cout << "Results: ";
    for (int i = 0; i < 3; i++) {
        for(int j = 0; j < 2; j++) {
            cout << results[i*2 + j] << " ";
        }
        cout << endl;        
    }

    return 0;
}
