#pragma once
#include "types.cuh"
#include <stdio.h>

#define IDX(i, j, stride) ((i)* (stride) + (j)) // column major indexing for device arrays

#if DEBUG
#include <cassert>
#define D(x) x
#define CUDA_PRINTF(format, ...) printf("t_id=%d: " format, threadIdx.x + blockIdx.x * blockDim.x, ##__VA_ARGS__)
#else
#define D(x)
#endif

#ifndef EPSILON
#define EPSILON 1e-8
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
    // heuristic to get points spaced far apart
    u_int8_t stepsize = len / 3;
    u_int16_t x_idx = poly_ref.get_start();
    u_int16_t y_idx = poly_ref.get_start() + stepsize;
    u_int16_t z_idx = poly_ref.get_start() + 2*stepsize;    

    // get the points to interpolate between for the linear map TODO load the points in shared memory and then load all values for this points
    point x = points[x_idx];
    point y = points[y_idx];
    point z = points[z_idx];
    //D(CUDA_PRINTF("x: (%f, %f), y: (%f, %f), z: (%f, %f)\n", x.x, x.y, y.x, y.y, z.x, z.y);)

    float x_val = values[x_idx * layer_width + l_idx];
    float y_val = values[y_idx * layer_width + l_idx];
    float z_val = values[z_idx * layer_width + l_idx];
    //D(CUDA_PRINTF("x_val: %f, y_val: %f, z_val: %f\n", x_val, y_val, z_val);)

    // elliminate the constant param of the linear map
    point a = z - x;
    point b = z - y;
    //D(CUDA_PRINTF("a: (%f, %f), b: (%f, %f)\n", a.x, a.y, b.x, b.y);)

    float a_val = z_val - x_val;
    float b_val = z_val - y_val;
    //D(CUDA_PRINTF("a_val: %f, b_val: %f\n", a_val, b_val);)

    // find the 0 level set of the plane spanned by a, b, c
    float v1 = a.y * b_val - a_val * b.y;
    float v2 = a_val * b.x - a.x * b_val;    
    float norm = sqrt(v1*v1 + v2*v2);
    //D(CUDA_PRINTF("v1: %f, v2: %f, norm: %f\n", v1, v2, norm);)

    if(norm <= EPSILON){
        l.invalidate();
        return l;
    }

#if DEBUG
    if(norm <= EPSILON){
        D(CUDA_PRINTF("\033[31mWARNING: Norm = %f\033[0m\n", norm);)
        CUDA_PRINTF("norm: %f\n", norm);
        for(int i = 0; i < len; i++){
            CUDA_PRINTF("value[%u]: %f\n", i, values[(poly_ref.get_start() + i) * layer_width + l_idx]);
        }        
    }
    if (norm <= EPSILON){
        print_poly_values(poly_ref, values, l_idx, layer_width);
    }
    assert(norm > 0); //if this happens, the polygone is constant and should have been elliminated before
#endif
float d = a.y *b.x - a.x*b.y;
    float mu = v1 * z.x + v2 * z.y - d * z_val;
    //D(CUDA_PRINTF("mu: %f\n", mu);)

    v1/=norm;
    v2/=norm;
    mu/=norm;
    //D(CUDA_PRINTF("normed - v1: %f, v2: %f, mu: %f\n", v1, v2, mu);)

    l.set_n(v1, v2);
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
    point v1 = e.get_v();
    point v2 = l.get_v();
    point b1 = e.get_b();
    point b2 = l.get_b();
    point b = {b2.x - b1.x,b2.y - b1.y};

    float d = v1.x*v2.y - v1.y*v2.x;
    if(fabs(d) < EPSILON)
        return INFINITY;

    float t = (v2.y * b.x - v2.x * b.y) / d;
    //make t relative to the edge length
    float norm = v1.norm();

    if (t < EPSILON/norm || t > 1 - EPSILON/norm)
        return INFINITY;
    return t;
}


__device__ inline edge edge_from_points(point src, point dest){
    edge l;
    l.set_v(dest - src);
    l.set_b(src);
    return l;
}

// __device__ inline bool is_faulty(point *points, poly_idx poly){
//     float volume = 0;
//     point mean = points[poly.get_start()];
//     for (u_int16_t i = 1; i < poly.get_len() - 1; i++){
//         mean +=points[poly.get_start() + i];
//     }
//     mean /= poly.get_len();

//     for (u_int16_t i = 0; i < poly.get_len(); i++){
//         point p1 = points[poly.get_start() + i];
//         point p2 = points[poly.get_start() + (i + 1) % poly.get_len()];
//         point b = mean;

//         p1 = p1 - b;
//         p2 = p2 - b;

//         float det = p1.x * p2.y - p1.y * p2.x;
//         if(det <= 0){
//             return false;
//         }
//         volume += det;
//     }
//     if(volume < EPSILON)
//         return false;
//     return true;
// }


#if DEBUG
__device__ void print_poly(poly_idx &poly_ref, point* points){
    CUDA_PRINTF("start= %u, len= %u, points:\n", poly_ref.get_start(), poly_ref.get_len());
    for (u_int16_t i = 0; i < poly_ref.get_len(); i++){
        CUDA_PRINTF("point %u: (%f, %f)\n", i, points[poly_ref.get_start() + i].x, points[poly_ref.get_start() + i].y);
    }
    CUDA_PRINTF("\n");
}

__device__ void print_poly_values(poly_idx &poly_ref, float* values, u_int32_t l_idx, u_int32_t layer_width){
    CUDA_PRINTF("start= %u, len= %u, points:\n", poly_ref.get_start(), poly_ref.get_len());
    for (u_int16_t i = 0; i < poly_ref.get_len(); i++){
        CUDA_PRINTF("point %u: %f\n", i, values[(poly_ref.get_start() + i) * layer_width + l_idx]);
    }
    CUDA_PRINTF("\n");
}

__device__ bool is_poly_healthy(poly_idx poly_ref, point* points){
    point previous = points[poly_ref.get_start() + poly_ref.get_len() - 1];
    //set vals to infinity
    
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