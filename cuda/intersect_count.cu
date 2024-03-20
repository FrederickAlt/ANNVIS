#include "types.cuh"
#include "utils.cuh"

// calculates the amount of intersections for each polygone to prepare new memory allocation and batch the cutting neurons
__global__ void calc_poly_intersection_count(poly_idx* poly_idxs, half* values, short* intersection_counts, short layer_width, int poly_count){
    int glob_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (glob_idx >= poly_count) return;
    poly_idx &poly_ref = poly_idxs[glob_idx];
    short &intersection_count = intersection_counts[glob_idx];
    intersection_count = 0;
    
    for(short i = 0; i < layer_width; i++){        
        if (evaluates_to_zero(poly_ref, values, i,layer_width)){
            intersection_count++;
        }
    }
}