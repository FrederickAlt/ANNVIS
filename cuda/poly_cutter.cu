#define MAX_POLY_CORNERS 10
#define BATCHSIZE 32
#define BLOCKSIZE 32
#define EPSILON 1e-4
#define DEBUG 1

#include "types.cuh"
#include "utils.cuh"

#if DEBUG
#include <assert.h>
#endif

// TODO: reuse the old point memory with one of the new polygons. This is always possible
__device__ inline void make_new_poly(poly_idx* poly_idxs, h_point* points, poly_idx old_poly_ref, h_point a, h_point b, u_int8_t before_a, u_int8_t before_b ,int &new_poly_end_offset, int &new_points_end_offset,bool a_is_corner, bool b_is_corner){
    #if DEBUG
    assert (old_poly_ref.get_len() > 254);
    #endif
    // create one new polygones
    poly_idx &poly_idx_a = poly_idxs[new_poly_end_offset++];    
    poly_idx &poly_idx_b = old_poly_ref;
    
    // initialize polygon a
    poly_idx_a.set_start(new_points_end_offset);
    points[new_points_end_offset++] = a;
    u_int8_t len = (before_b - before_a) ? (before_b - before_a) + 2 : (old_poly_ref.get_len() + (before_b - before_a)) + 2;
    len -= b_is_corner; // if b is a corner we don't need to add it
    poly_idx_a.set_len(len);
    // loop over circular array
    for(u_int8_t i = before_a + 1; ; i = (i+1)%old_poly_ref.get_len()){
        // copy the underlying points to the end
        points[new_points_end_offset++] = points[old_poly_ref.get_start() + i];
        
        // stop if we reached b
        if (i == before_b)
            break;
    }
    if(!b_is_corner) // if b is not a corner add it
        points[new_points_end_offset++] = b;

    // initialize polygon b
    int new_start = new_points_end_offset;
    points[new_points_end_offset++] = b;
    len = old_poly_ref.get_len() - len + 2;    
    len -= a_is_corner; // if a is a corner we don't need to add it
    // loop over circular array
    for(u_int8_t i = before_b + 1; ; i = (i+1)%old_poly_ref.get_len()){
        // copy the underlying points to the end
        points[new_points_end_offset++] = points[old_poly_ref.get_start() + i];        
        
        // stop if we reached a
        if (i == before_a)
            break;
    }
    if(!a_is_corner) // if a is not a corner add it
        points[new_points_end_offset++] = a;
    //overwrite old properties
    poly_idx_b.set_start(new_start);
    poly_idx_b.set_len(len);
}


__device__ inline void cut_poly(poly_idx poly_ref, line cutting_line, h_point* points, poly_idx* poly_idxs, short layer_width, int &new_poly_end_offset, int &new_points_end_offset){
    short len = poly_ref.get_len();
    short a_idx = poly_ref.get_start();
    h_point intersect_pts[2];
    u_int8_t intersect_idx[2];
    bool is_corner[2];
    short intersect_count = 0;
    
    for(short i = 0; i < len; i++){
        point src = point_from(points[a_idx + i]); // where the line originates from
        point dest = point_from(points[a_idx + (i+1)%len]); // where it goes to
        line e = line_from_points(src, dest);
        
        // check if the line intersects the edge
        float t = find_edge_intersection(e, cutting_line);
        // is there an intersection?
        if (t != INFINITY){
            intersect_pts[intersect_count] = h_point_from(e(t));
            intersect_count++;
            if(intersect_count == 2){
                make_new_poly(poly_idxs, points, poly_ref, intersect_pts[0], intersect_pts[1], intersect_idx[0], intersect_idx[1], new_poly_end_offset, new_points_end_offset, is_corner[0], is_corner[1]);
                return;
            }
        }
        else if(find_point_intersection(src, cutting_line)){
            intersect_pts[intersect_count] = points[a_idx + i];
            intersect_idx[intersect_count] = i;
            is_corner[intersect_count] = true;
            intersect_count++;
            if(intersect_count == 2){
                // check that we don't add an existing line
                if(is_corner[0] && is_corner[1])
                    if(abs(intersect_idx[0] - intersect_idx[1]) == 1 || abs(intersect_idx[0] - intersect_idx[1]) == len - 1)
                        return;
                make_new_poly(poly_idxs, points, poly_ref, intersect_pts[0], intersect_pts[1], intersect_idx[0], intersect_idx[1], new_poly_end_offset, new_points_end_offset, is_corner[0], is_corner[1]);
                return;
            }
        }
    }
}

// recover from out of memory for points. Usually should never happen so this can be expensive
__device__ inline void densify_points(poly_idx * poly_idxs, h_point* points, int insert_points_offset){
    int new_idx = 0;
    for (int i = 0; i < insert_points_offset; i++){
        if (points[i].is_valid()){
            points[new_idx++] = points[i];
        }
    }
}

// perform the cuts per batch of neurons and polygone. Saves the results in a new array. Sets unused points to INFINITY.
__global__ void poly_cutting_kernel(h_point* points, poly_idx* poly_idxs, int *new_poly_offsets, int *points_offsets, half* values, short layer_width, int batchsize, int poly_count, bool evaluates_to_zero, int intersected_poly_offset){
    // TODO: shared memory allocation based on the amount of intersecting lines as setup kernel. -> Much more free shared mem

    int glob_idx = intersected_poly_offset + threadIdx.x + blockIdx.x * blockDim.x; // gloabl threadid
    if(glob_idx >= poly_count) return; // check if we are in the bounds of the batch
    int new_poly_end_offset = new_poly_offsets[glob_idx]; // offset for the insertion of new polygones
    __shared__ line shared_line_buffer[BLOCKSIZE*BATCHSIZE]; 
    line* line_buffer = &shared_line_buffer[threadIdx.x]; // intersecting lines
    short cut_count = 0; // amount of intersecting lines
    int insert_points_offset = points_offsets[glob_idx]; // offset for the insertion of new points
    int cur_poly_offset = new_poly_end_offset; // poly to currently processed poly
    poly_idxs[new_poly_end_offset++] = poly_idxs[glob_idx]; // copy the polygon into coalescent memory
    
        
    do{
    poly_idx &cur_poly_ref = poly_idxs[cur_poly_offset]; //convenience reference to current poly

    // fill the line buffer with the intersecting lines for the polygone
    for(short l_idx = 0; l_idx < layer_width; l_idx++){
        if(evaluates_to_zero){
            line_buffer[l_idx] = line_from_values(cur_poly_ref, values, points, l_idx);            
        }
    }

    // perform the cuts
    for(short cut_idx = 0; cut_idx < cut_count; cut_idx++){
        cut_poly(cur_poly_ref, line_buffer[cut_idx], points, poly_idxs, layer_width, new_poly_end_offset, insert_points_offset);
        if(__any_sync(__activemask(), points_offsets[glob_idx+1] - insert_points_offset < cur_poly_ref.get_len() + 2)) //check if any thread in the warp is running out of memory. This should rarely happen
            densify_points(poly_idxs, points, insert_points_offset);            
        
            
    }

    cur_poly_offset++;// proceed to the next polygon
    }while(cur_poly_offset < new_poly_end_offset); // is there any next polygone?
};

//TODO copy all non cut poly's a priori to know that until index x we can dump all poly's afterwards for coalescent mem
//     also copy all their points to the new array