#pragma once
#include "types.cuh"
#include <stdio.h>
#include <cassert>

#define IDX(i, j, stride) ((i)* (stride) + (j)) // column major indexing for device arrays

#if DEBUG
#define D(x) x
#define CUDA_PRINTF(format, ...) printf("t_id=%d: " format, threadIdx.x + blockIdx.x * blockDim.x, ##__VA_ARGS__)
#else
#define D(x)
#define CUDA_PRINTF(format, ...)
#endif
#define CUDA_PRINTF2(format, ...) printf("t_id=%d: " format, threadIdx.x + blockIdx.x * blockDim.x, ##__VA_ARGS__)
#define ASSERT(X) if(!(X)){printf("t_id=%d:\033[31mERROR: assertion failed: %s\033[0m\n", threadIdx.x + blockIdx.x * blockDim.x, #X); assert(X);}
#ifndef EPSILON
#define EPSILON 1e-5
#endif

#define mainPrint(...) if(threadIdx.x == 0 && blockIdx.x == 0) printf(__VA_ARGS__)

__device__ void print_poly(poly_idx &poly_ref, point* points);
__device__ void print_poly_values(poly_idx &poly_ref, float* values, u_int32_t l_idx, u_int32_t layer_width);

// check if a neuron evaluates to zero on a given polygone
__device__ inline bool evaluates_to_zero(poly_idx poly_idx, float* values, u_int16_t layer_width, u_int16_t l_idx){
    float max, min;
    // D(printf("poly_idx: start=%u, len=%u\n", poly_idx.get_start(), poly_idx.get_len());)
    // D(printf("l_idx: %u\n", l_idx);)
    int val_index = IDX(poly_idx.get_start(), l_idx, layer_width);
    max = min = values[val_index];
    for (u_int16_t i = 1; i < poly_idx.get_len(); i++){
        val_index = IDX(poly_idx.get_start() + i, l_idx, layer_width);
        float val = values[val_index]; // float allows comparisons
        if (val > max){
            max = val;
        }
        if (val < min){
            min = val;
        }
    }
    return (min < -EPSILON && max > EPSILON);
}

// generate a line based on the corners of the polygone and the values of the neurons
__device__ inline line line_from_values(poly_idx poly_ref, float* values, point* points, u_int16_t layer_width, u_int16_t l_idx){
    line l;
    u_int16_t len = poly_ref.get_len();

    u_int8_t stepsize = len / 3;
    u_int16_t x_idx = poly_ref.get_start();
    u_int16_t y_idx = poly_ref.get_start() + stepsize;
    u_int16_t z_idx = poly_ref.get_start() + 2*stepsize;    

    point x = points[x_idx];
    point y = points[y_idx];
    point z = points[z_idx];

    float x_val = values[x_idx * layer_width + l_idx];
    float y_val = values[y_idx * layer_width + l_idx];
    float z_val = values[z_idx * layer_width + l_idx];

    
    y /= x_val/y_val;
    z /= x_val/z_val;

    y -= x;
    z -= x;

    //-----------------the kernel of the linear system---------------------

    point b = y;
    point v = z - y;

    point v_orth = v.orth();
    float mu = v_orth.dot(b);

    //-----------------set the line----------------------------------------

    l.set_n(v_orth);
    l.set_mu(mu);

    return l;
}

// find corner intersection. Intersection iff d(p, l) < EPSILON
__device__ inline u_int8_t find_point_intersection(point p, line l){
    float d = l.get_n().dot(p) - l.get_mu();
    return (fabs(d) < EPSILON);
}

// find the intersection of an edge with a line. INFINITY if the intersection is not in the polygon
__device__ inline float find_edge_intersection(edge e, line l){
    point v = e.get_v();
    point n = l.get_n();
    point b = e.get_b();
    float mu = l.get_mu();
    
    float norm = (v.l1_norm() + n.l1_norm())/2;

    float d = n.dot(v);

    if(fabs(d) == 0){
        return INFINITY;
    }

    float t = mu - n.dot(b);
    t /= d;

    if(t < 0 || t > 1){
        return INFINITY;
    }
        
    return t;
}


__device__ inline edge edge_from_points(point src, point dest){
    edge l;
    l.set_v(dest - src);
    l.set_b(src);
    return l;
}


__device__ void print_poly(poly_idx &poly_ref, point* points){
    CUDA_PRINTF2("start= %u, len= %u, points:\n", poly_ref.get_start(), poly_ref.get_len());
    for (u_int16_t i = 0; i < poly_ref.get_len(); i++){
        CUDA_PRINTF2("point %u: (%f, %f)\n", i, points[poly_ref.get_start() + i].x, points[poly_ref.get_start() + i].y);
    }
    CUDA_PRINTF2("\n");
}

__device__ void print_poly_values(poly_idx &poly_ref, float* values, u_int32_t l_idx, u_int32_t layer_width){
    CUDA_PRINTF2("start= %u, len= %u, points:\n", poly_ref.get_start(), poly_ref.get_len());
    for (u_int16_t i = 0; i < poly_ref.get_len(); i++){
        CUDA_PRINTF2("point %u: %f\n", i, values[(poly_ref.get_start() + i) * layer_width + l_idx]);
    }
    CUDA_PRINTF2("\n");
}

#if DEBUG


__device__ bool is_poly_healthy(poly_idx poly_ref, point* points){
    point previous = points[poly_ref.get_start() + poly_ref.get_len() - 1];    
    
    for (u_int16_t i = 0; i < poly_ref.get_len(); i++){
        point p = points[poly_ref.get_start() + i];
        if(!p.is_valid()){
            CUDA_PRINTF("point %u is invalid\n", i);
            CUDA_PRINTF("polygone failed: start= %u, len= %u\n", poly_ref.get_start(), poly_ref.get_len());
            return false;
        }
        if(previous == p){
            CUDA_PRINTF("point %u is equal to previous\n", i);
            CUDA_PRINTF("polygone failed: start= %u, len= %u\n", poly_ref.get_start(), poly_ref.get_len());
            return false;
        }
        previous = p;
    }
    return true;
}

__device__ bool unreferenced_points_check(point* points, poly_idx* poly_idxs, u_int32_t poly_start, u_int32_t poly_end, u_int32_t point_start, u_int32_t point_end){
    bool mask[10248] = {0};
    u_int32_t correct_points = 0;
    for(u_int32_t i = poly_start; i < poly_end; i++){
        if(poly_idxs[i].is_valid()){
            correct_points += poly_idxs[i].get_len();
            for(u_int8_t j = 0; j < poly_idxs[i].get_len(); j++){
                mask[poly_idxs[i].get_start() - point_start + j] = 1;
            }
        }
    }
    for(u_int32_t i = point_start; i < point_end; i++){
        if(!points[i].is_valid()){            
            correct_points++;
            mask[i-point_start] = 1;
        }
    }
    if(correct_points != point_end - point_start)
    {
        CUDA_PRINTF("first incorrect point at:\n");
        for(u_int32_t i = point_start; i < point_end; i++){
            CUDA_PRINTF("Point %u has values: (%f, %f)\n", i, points[i].x, points[i].y);
            if(mask[i-point_start] == 0){
                CUDA_PRINTF("point %u is unreferenced\n", i);                
                break;
            }
        }
    }
    return correct_points == point_end - point_start; // all points should either be used or be invalid
}

__device__ void print_valid_point_idxs(point* points, u_int32_t start, u_int32_t end){
    for(u_int32_t i = start; i < end; i++){
        if(points[i].is_valid()){
            CUDA_PRINTF("point %u is valid\n", i);            
        }
    }
}
#endif