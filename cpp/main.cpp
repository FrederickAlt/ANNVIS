// my_c_library.cpp

#include <iostream>

extern "C" void process_numpy_arrays(int32_t num_arrays, int32_t** shapes, float** buffers) {
    for (int i = 0; i < num_arrays; i++) {
        int32_t dim1 = shapes[i][0];
        int32_t dim2 = shapes[i][1];
        
        std::cout << "Shape of array " << i << " is (" << dim1 << ", " << dim2 << ")" << std::endl;

        float* buffer = buffers[i];
        
        for (int j = 0; j < dim1; j++) {
            for (int k = 0; k < dim2; k++) {
                    int index = j * dim2 + k;
                    std::cout << "Value at (" << i << ", " << j << ", " << k << ") is " << buffer[index] << std::endl;
                }
            
        }
    }
}