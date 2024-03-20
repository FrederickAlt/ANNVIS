#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define MAX_POLY_CORNERS 10
#define BATCHSIZE 32
#define BLOCKSIZE 32
#define EPSILON 1e-4
#define DEBUG 1

#if DEBUG
#include <assert.h>
#endif

// used for computing. Registers are 32bit anyway
struct point{    
    float x;
    float y;

    __device__ inline point operator-(const point& other){
        point p;
        p.x = x - other.x;
        p.y = y - other.y;
        return p;
    }

    __device__ inline point operator/(const float& other){
        point p;
        p.x = x / other;
        p.y = y / other;
        return p;
    }

    __device__ inline point operator*(const float& other){
        point p;
        p.x = x * other;
        p.y = y * other;
        return p;
    }

    __device__ inline point operator+(const point& other){
        point p;
        p.x = x + other.x;
        p.y = y + other.y;
        return p;
    }

    __device__ inline float dot(const point& other){
        return x * other.x + y * other.y;
    }
};

// for saving
struct h_point{    
    half x;
    half y;
};

struct line{
    h_point b;
    h_point v;

    __device__ inline point operator()(const float& other){
        point p;
        p.x = __half2float(b.x) + __half2float(v.x) * other;
        p.y = __half2float(b.y) + __half2float(v.y) * other;
        return p;
    }
};

// supports 134 million polygones with at most 34 corners. Otherwise expand to 64 bit in future
union poly_idx{
    private:
    struct{
        uint len :5;
        uint start : 27;
    };
    uint valid;
    public:
    
    //we can assume 3 corners minimum
    __device__ inline u_int8_t get_len(){
        return len + 3;
    }

    __device__ inline u_int32_t get_start(){
        return start;
    }

    __device__ inline void set_len(u_int8_t l){
        len = l - 3;
    }

    __device__ inline void set_start(u_int32_t s){
        start = s;
    }
};

__device__ inline point point_from(h_point h){
    point p;
    p.x = __half2float(h.x);
    p.y = __half2float(h.y);
    return p;
}

__device__ inline h_point h_point_from(point p){
    h_point h;
    h.x = __float2half(p.x);
    h.y = __float2half(p.y);
    return h;
}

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

// perform the cuts per batch of neurons and polygone. Saves the results in a new array. Sets unused points to INFINITY.
__global__ void poly_cutting_kernel(h_point* points, poly_idx* poly_idxs, int *new_poly_offsets, int *points_offsets, half* values, short layer_width, int batchsize){
    // TODO: shared memory allocation based on the amount of intersecting lines as setup kernel. -> Much more free shared mem

    int glob_idx = threadIdx.x + blockIdx.x * blockDim.x; // gloabl threadid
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
            cut_count++;
        }
    }

    // perform the cuts
    for(short cut_idx = 0; cut_idx < cut_count; cut_idx++){
        cut_poly(cur_poly_ref, line_buffer[cut_idx], points, poly_idxs, layer_width, new_poly_end_offset, insert_points_offset);
    }

    cur_poly_offset++;// proceed to the next polygon
    }while(cur_poly_offset < new_poly_end_offset); // is there any next polygone?
};

// densify an array of values such that INFINITY values are removed
__global__ void densify_array(float* values){};

// calculates the amount of intersections for each polygone to prepare new memory allocation and batch the cutting neurons
__global__ void calc_poly_intersection_count(poly_idx* poly_idxs, half* values, short* intersection_counts, int batchsize, short layer_width){
    int glob_idx = threadIdx.x + blockIdx.x * blockDim.x;
    poly_idx &poly_ref = poly_idxs[glob_idx];
    short &intersection_count = intersection_counts[glob_idx];
    intersection_count = 0;
    
    for(short i = 0; i < layer_width; i++){        
        if (evaluates_to_zero(poly_ref, values, i,layer_width)){
            intersection_count++;
        }
    }
}


//TODO copy all non cut poly's a priori to know that until index x we can dump all poly's afterwards for coalescent mem
//     also copy all their points to the new array