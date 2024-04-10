#define DEBUG 1

#include "types.cuh"
#include "utils.cu"

// calculates the amount of inpoly_upper_bound_kernel = cp.ElementwiseKernel('int16 N', 'int16 R',     "R = (N**2 + N + 2)/2",     "poly_upper_bound_kernel" )tersections for each polygone to prepare new memory allocation and batch the cutting neurons
#if DEBUG
__global__ void calc_poly_intersection_count_kernel(poly_idx* poly_idxs, h_point *points, half* values, u_int16_t* intersection_counts, u_int32_t layer_width, u_int32_t poly_count, u_int8_t batchsize){
#else
__global__ void calc_poly_intersection_count_kernel(poly_idx* poly_idxs, half* values, u_int16_t* intersection_counts, u_int32_t layer_width, u_int32_t poly_count, u_int8_t batchsize){
#endif
    int glob_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (glob_idx >= poly_count) return;
    poly_idx &poly_ref = poly_idxs[glob_idx];
    u_int16_t &intersection_count = intersection_counts[glob_idx];
    
    for(u_int16_t l_idx = 0; l_idx < layer_width; l_idx++){                
        if (evaluates_to_zero(poly_ref, values,layer_width, l_idx)){
            #if DEBUG
            line intersection = line_from_values(poly_ref, values, points, layer_width, l_idx);
            CUDA_PRINTF("line (%p,%u): v=(%f,%f), b=(%f,%f)\n", &poly_ref, l_idx, intersection.get_v().x, intersection.get_v().y, intersection.get_b().x, intersection.get_b().y);
            #endif   
            intersection_count++;
            if (intersection_count == batchsize){
                break;
            }
        }
    }
}

#if DEBUG
extern "C" void calc_poly_intersection_count(poly_idx* poly_idxs, h_point *points, half* values, u_int16_t* intersection_counts, u_int16_t layer_width, u_int32_t poly_count, u_int32_t block_size, u_int8_t batchsize){    
    int grid_size = (poly_count + block_size - 1) / block_size; //hack for ceil without using
    calc_poly_intersection_count_kernel<<<grid_size, block_size>>>(poly_idxs, points, values, intersection_counts, layer_width, poly_count, batchsize);
}
#else
extern "C" void calc_poly_intersection_count(poly_idx* poly_idxs, half* values, u_int16_t* intersection_counts, u_int16_t layer_width, u_int32_t poly_count, u_int32_t block_size, u_int8_t batchsize){    
    int grid_size = (poly_count + block_size - 1) / block_size; //hack for ceil without using
    calc_poly_intersection_count_kernel<<<grid_size, block_size>>>(poly_idxs, values, intersection_counts, layer_width, poly_count, batchsize);
}
#endif