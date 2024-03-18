#define MAX_POLY_CORNERS 10
#define BATCHSIZE 32
#define BLOCKSIZE 32
#define EPSILON 1e-4


struct point{
    float x;
    float y;
};

struct poly_idx{
    int start;
    u_char len;
};

struct line{
    point b;
    point v;
};

__device__ inline bool evaluates_to_zero(poly_idx poly_idx, float* values, int l_idx){
    float max, min;
    max = min = values[poly_idx.corners[0]];
    for (int i = 1; i < poly_idx.len; i++){
        float val = values[poly_idx.corners[i]];
        if (val > max){
            max = val;
        }
        if (val < min){
            min = val;
        }
    }
    return (min <= -EPSILON && max >= EPSILON);
}

void poly_cutting_kernel(point* points, poly_idx* poly_idxs, float* values, int poly_idxs_end, int batchsize){
    int glob_idx = threadIdx.x + blockIdx.x * blockDim.x;
    short line_idx = 0;

    __shared__ line shared_line_buffer[BATCHSIZE];
    line* line_buffer = &shared_line_buffer[threadIdx.x];
    poly_idx &poly_ref = poly_idxs[glob_idx];

    if (glob_idx < poly_idxs_end){
        if (evaluates_to_zero(poly_ref, values, glob_idx)){            
        }
    }    
};