#include <iostream>
#include <cuda_runtime.h>

extern "C" {
    // Function to dump memory from GPU to console as an int
    void dump_gpu_memory_as_int(void* device_ptr, int num_elements) {
        int host_data[num_elements];
        // Copy 4 bytes from GPU to host
        cudaMemcpy(&host_data, device_ptr, sizeof(int)*num_elements, cudaMemcpyDeviceToHost);
        
        // Print the int value
        for (int i = 0; i < num_elements; i++) {
            std::cout << host_data[i] << ", ";
        }
        std::cout << std::endl;
    }
}
