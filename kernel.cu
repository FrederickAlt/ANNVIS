#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define MAX_POLY_CORNERS 10
#define BATCHSIZE 32
#define BLOCKSIZE 32
#define EPSILON 1e-4

//for computing. Registers are 32bit anyway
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

    __device__ inline bool is_valid(){
        return valid != 0xFFFFFFFF;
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

// find the intersection of an edge with a line. INFINITY if the intersection is not in the polygon
__device__ inline float find_intersection(line edge, line line){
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


__device__ inline line line_from_points(point a, point b){
    line l;
    l.v = h_point_from(b - a);
    l.b = h_point_from(a);
    return l;
}


__device__ inline void make_new_poly(poly_idx poly_ref, line cut_line, h_point* points, poly_idx* results){
    
}


__device__ inline void cut_poly(poly_idx poly_ref, line cut_line, h_point* points){
    short len = poly_ref.get_len();
    short a_idx = poly_ref.get_start();
    h_point intersect_pts[2];
    short intersect_count = 0;
    
    for(short i = 0; i < len; i++){
        point a = point_from(points[a_idx + i]);
        point b = point_from(points[a_idx + (i+1)%len]);
        line e = line_from_points(a, b);
        
        // check if the line intersects the edge
        float t = find_intersection(e, cut_line);
        if (t != INFINITY){
            intersect_pts[intersect_count] = h_point_from(e(t));
            intersect_count++;
            if(intersect_count == 2){
                make_new_poly();
                break;
            }
        }
    }
}

// perform the cuts per batch of neurons and polygone. Saves the results in a new array. Sets unused points to INFINITY.
__global__ void poly_cutting_kernel(h_point* points, poly_idx* poly_idxs, poly_idx* results, half* values, short layer_width, int batchsize){
    int glob_idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    __shared__ line shared_line_buffer[BLOCKSIZE*BATCHSIZE];
    line* line_buffer = &shared_line_buffer[threadIdx.x];
    poly_idx &poly_ref = poly_idxs[glob_idx];
    
    // fill the line buffer with the intersecting lines for the polygone
    for(short l_idx = 0; l_idx < layer_width; l_idx++){
        if(evaluates_to_zero)
            line_buffer[l_idx] = line_from_values(poly_ref, values, points, l_idx);
    }

    // perform the cuts
    for(short l_idx = 0; l_idx < layer_width; l_idx){

    }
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