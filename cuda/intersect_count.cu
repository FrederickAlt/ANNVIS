#define DEBUG 0

#include "types.cuh"
#include "utils.cu"

// calculates the amount of inpoly_upper_bound_kernel = cp.ElementwiseKernel('int16 N', 'int16 R',     "R = (N**2 + N + 2)/2",     "poly_upper_bound_kernel" )tersections for each polygone to prepare new memory allocation and batch the cutting neurons
#if DEBUG
__global__ void calc_poly_intersection_count_kernel(poly_idx* poly_idxs, h_point *points, half* values, u_int16_t* intersection_counts, u_int32_t layer_width, u_int32_t poly_count, u_int8_t batchsize,unsigned int* results){
#else
__global__ void calc_poly_intersection_count_kernel(poly_idx* poly_idxs, half* values, u_int16_t* intersection_counts, u_int32_t layer_width, u_int32_t poly_count, u_int32_t batchsize, unsigned int* results){
#endif
    extern __shared__ char shared_mem[];
    int glob_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (glob_idx >= poly_count) return;
    shared_mem[threadIdx.x] = 0;
    poly_idx &poly_ref = poly_idxs[glob_idx];
    u_int16_t &intersection_count = intersection_counts[glob_idx];
    intersection_count = 0;
    
    for(u_int16_t l_idx = 0; l_idx < layer_width; l_idx++){     
        if (evaluates_to_zero(poly_ref, values,layer_width, l_idx)){
            #if DEBUG
            line intersection = line_from_values(poly_ref, values, points, layer_width, l_idx);
            D(CUDA_PRINTF("line (%p,%u): v=(%f,%f), b=(%f,%f)\n", &poly_ref, l_idx, intersection.get_v().x, intersection.get_v().y, intersection.get_b().x, intersection.get_b().y));
            #endif   
            intersection_count++;
            if (intersection_count >= batchsize){
                printf("poly_idx: %u, intersection_count: %hu\n", glob_idx, intersection_count);
                shared_mem[threadIdx.x] = 1;
                break;
            }
        }
    }

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_mem[threadIdx.x] |= shared_mem[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        if (shared_mem[0] != 0) {
            unsigned int mask = 1U << (blockIdx.x % 32);
            atomicOr(&results[blockIdx.x / 32], mask);
        }
    }
}

#if DEBUG
extern "C" bool calc_poly_intersection_count(poly_idx* poly_idxs, h_point *points, half* values, u_int16_t* intersection_counts, u_int16_t layer_width, u_int32_t poly_count, u_int32_t block_size, u_int8_t batchsize){    
    int grid_size = (poly_count + block_size - 1) / block_size; //hack for ceil without using
    int results_size = (grid_size + 31) / 32;
    unsigned int results[results_size];
    calc_poly_intersection_count_kernel<<<grid_size, block_size>>>(poly_idxs, points, values, intersection_counts, layer_width, poly_count, batchsize,results);
    for(int i = 0; i < results_size; i++){
        if (results[i] != 0){
            return true;
        }
    }
    return false;
}
#else
extern "C" bool calc_poly_intersection_count(poly_idx* poly_idxs, half* values, u_int16_t* intersection_counts, u_int16_t layer_width, u_int32_t poly_count, u_int32_t block_size, u_int32_t batchsize){    
    int grid_size = (poly_count + block_size - 1) / block_size; //hack for ceil without using ceil
    int results_size = (grid_size + 31) / 32;
    unsigned int* d_results;
    cudaMalloc((void**)&d_results, results_size * sizeof(unsigned int));
    cudaMemset(d_results, 0, results_size * sizeof(unsigned int));
    unsigned int shared_mem_size = block_size;
    calc_poly_intersection_count_kernel<<<grid_size, block_size, shared_mem_size>>>(poly_idxs, values, intersection_counts, layer_width, poly_count, batchsize, d_results);
    unsigned int results[results_size];    
    cudaMemcpy(results, d_results, results_size * sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaFree(d_results);
    for(int i = 0; i < results_size; i++){
        if (results[i] != 0){
            return true;
        }
    }
    return false;
}
#endif