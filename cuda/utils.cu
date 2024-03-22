#pragma once
#include "cuda/types.cuh"

#ifndef EPSILON
#define EPSILON 0.0001
#endif

// check if a neuron evaluates to zero on a given polygone
__device__ inline bool evaluates_to_zero(poly_idx poly_idx, half* values, short layer_width, short l_idx){
    float max, min;
    max = min = values[poly_idx.get_start()];
    for (short i = 1; i < poly_idx.get_len(); i++){
        float val = values[(poly_idx.get_start() + i)*layer_width + l_idx];
        if (val > max){
            max = val;
        }
        if (val < min){
            min = val;
        }
    }
    return (min <= -EPSILON && max >= EPSILON);
}

// generate a line based on the corners of the polygone and the values of the neurons
__device__ inline line line_from_values(poly_idx poly_ref, half* values, h_point* points, short l_idx){
    line l;
    short len = poly_ref.get_len();
    // heuristic to get points spaced far apart
    u_int8_t stepsize = len / 3;
    short a_idx = poly_ref.get_start();
    short b_idx = poly_ref.get_start() + stepsize;
    short c_idx = poly_ref.get_start() + 2*stepsize;

    // get the points to interpolate between for the linear map
    point a = point_from(points[a_idx]);
    point b = point_from(points[b_idx]);
    point c = point_from(points[c_idx]);

    float a_val = values[a_idx];
    float b_val = values[b_idx];
    float c_val = values[c_idx];

    // elliminate the constant param of the linear map
    a = c - a;
    b = c - b;

    a_val = c_val - a_val;
    b_val = c_val - b_val;

    // find the 0 level set of the plane spanned by a, b, c
    float val_1 = (a_val * b.y - b_val * a.y);
    float val_2 = (a_val * b.x - b_val * a.x);
    // if the line is more horizontal than vertical
    if (fabs(val_1) <= fabs(val_2)){
        float inclination = val_1 / val_2;
        l.v.x = 1;
        l.v.y = inclination;
    }
    // if the line is more vertical than horizontal
    else{
        float inclination = val_2 / val_1;
        l.v.x = inclination;
        l.v.y = 1;
    }
    // set the bias correctly using c
    if (fabs(c_val) < EPSILON){
        l.b = {};
    }
    else{
        l.b = h_point_from(c/c_val);
    }
    return l;
}

// find corner intersection. Intersection iff d(p, l) < EPSILON
__device__ inline u_int8_t find_point_intersection(point p, line l){
    point v = point_from(l.v);
    point b = point_from(l.b);
    point p_b = p - b;
    v = v/ sqrt(v.dot(v));
    float d = sqrt(p_b.dot(v) - p_b.dot(p_b));
    return (d < EPSILON);
}

// find the intersection of an edge with a line. INFINITY if the intersection is not in the polygon
__device__ inline float find_edge_intersection(line edge, line line){
    point v1 = point_from(edge.v);
    point v2 = point_from(line.v);
    point b1 = point_from(edge.b);
    point b2 = point_from(line.b);
    point b = {b2.x - b1.x,b2.y - b1.y};

    float d = v1.x*v2.y - v1.y*v2.x;
    if(fabs(d) < EPSILON)
        return INFINITY;

    float t = (v2.y * b.x - v2.x * b.y) / d;

    if (t < EPSILON || t > 1 - EPSILON)
        return INFINITY;
    return t;
}


__device__ inline line line_from_points(point src, point dest){
    line l;
    l.v = h_point_from(dest - src);
    l.b = h_point_from(src);
    return l;
}