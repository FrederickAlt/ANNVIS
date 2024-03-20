#pragma once
#include "types.cuh"

__device__ bool evaluates_to_zero(poly_idx poly_idx, half* values, short layer_width, short l_idx);

__device__ line line_from_values(poly_idx poly_ref, half* values, h_point* points, short l_idx);

__device__ u_int8_t find_point_intersection(point p, line l);

__device__ float find_edge_intersection(line edge, line line);

__device__ line line_from_points(point src, point dest);
