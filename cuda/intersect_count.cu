#define DEBUG 1

#include "types.cuh"
#include "utils.cu"

// calculates the amount of inpoly_upper_bound_kernel = cp.ElementwiseKernel('int16 N', 'int16 R',     "R = (N**2 + N + 2)/2",     "poly_upper_bound_kernel" )tersections for each polygone to prepare new memory allocation and batch the cutting neurons
__global__ void calc_poly_intersection_count_kernel(poly_idx* poly_idxs, half* values, u_int16_t* intersection_counts, u_int16_t layer_width, u_int32_t poly_count, u_int8_t batchsize){
    
    int glob_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (glob_idx >= poly_count) return;
    poly_idx &poly_ref = poly_idxs[glob_idx];
    u_int16_t &intersection_count = intersection_counts[glob_idx];
    D(CUDA_PRINTF("calculating intersections for polygon %d\n", glob_idx, *(int*) &poly_ref));
    
    for(u_int16_t l_idx = 0; l_idx < layer_width; l_idx++){        
        D(printf("next line\n");)
        if (evaluates_to_zero(poly_ref, values,layer_width, l_idx)){
            D(printf("polyidx %u, intersection %u = %u\n",glob_idx, intersection_count, l_idx);)
            intersection_count++;
            if (intersection_count == batchsize){
                break;
            }
        }
    }
}

extern "C" void calc_poly_intersection_count(poly_idx* poly_idxs, half* values, u_int16_t* intersection_counts, u_int16_t layer_width, u_int32_t poly_count, u_int32_t block_size, u_int8_t batchsize){    
    int grid_size = (poly_count + block_size - 1) / block_size; //hack for ceil without using
    calc_poly_intersection_count_kernel<<<grid_size, block_size>>>(poly_idxs, values, intersection_counts, layer_width, poly_count, batchsize);
}