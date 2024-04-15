#define DEBUG 0
#define SIMULT_NEURONS 512 // must be a dividable by 16 
#define H2_EPSILON __floats2half2_rn(EPSILON, EPSILON)
#define H2_EPSILON_NEG __floats2half2_rn(-EPSILON, -EPSILON)


#if DEBUG==1
#define THREAD_if(glob_idx) if(glob_idx == threadIdx.x + blockIdx.x * blockDim.x)
#define PRINT_HALF2(val) do { \
    CUDA_PRINTF("(__half2) %f, %f\n", __half2float(__low2half(val)), __half2float(__high2half(val))); \
} while (0)
#define PRINT_BINARY_UINT32(X) \
    CUDA_PRINTF("?%c%c%c%c%c%c%c %c%c%c%c%c%c%c%c %c%c%c%c%c%c%c%c %c%c%c%c%c%c%c%c\n", \
        (X & 0x40000000 ? '1' : '0'), \
        (X & 0x20000000 ? '1' : '0'), \
        (X & 0x10000000 ? '1' : '0'), \
        (X & 0x08000000 ? '1' : '0'), \
        (X & 0x04000000 ? '1' : '0'), \
        (X & 0x02000000 ? '1' : '0'), \
        (X & 0x01000000 ? '1' : '0'), \
        (X & 0x00800000 ? '1' : '0'), \
        (X & 0x00400000 ? '1' : '0'), \
        (X & 0x00200000 ? '1' : '0'), \
        (X & 0x00100000 ? '1' : '0'), \
        (X & 0x00080000 ? '1' : '0'), \
        (X & 0x00040000 ? '1' : '0'), \
        (X & 0x00020000 ? '1' : '0'), \
        (X & 0x00010000 ? '1' : '0'), \
        (X & 0x00008000 ? '1' : '0'), \
        (X & 0x00004000 ? '1' : '0'), \
        (X & 0x00002000 ? '1' : '0'), \
        (X & 0x00001000 ? '1' : '0'), \
        (X & 0x00000800 ? '1' : '0'), \
        (X & 0x00000400 ? '1' : '0'), \
        (X & 0x00000200 ? '1' : '0'), \
        (X & 0x00000100 ? '1' : '0'), \
        (X & 0x00000080 ? '1' : '0'), \
        (X & 0x00000040 ? '1' : '0'), \
        (X & 0x00000020 ? '1' : '0'), \
        (X & 0x00000010 ? '1' : '0'), \
        (X & 0x00000008 ? '1' : '0'), \
        (X & 0x00000004 ? '1' : '0'), \
        (X & 0x00000002 ? '1' : '0'), \
        (X & 0x00000001 ? '1' : '0'))
#else
#define CUDA_PRINTF(format, ...)
#define PRINT_HALF2(val)
#define PRINT_BINARY_UINT32(X)
#endif

#include "types.cuh"
#include "utils.cu"

// acts as BITS-bit array of size max 8 bit
template <u_int8_t BITS>
struct min_max_bits_array {
    u_int32_t data;

    // Proxy class for individual bit field manipulation
    class Proxy {
    private:
        min_max_bits_array& array;
        u_int8_t idx;

    public:
        // Constructor to initialize the proxy with array reference and index
        __device__ Proxy(min_max_bits_array& arr, u_int8_t i) : array(arr), idx(i) {}

        // Assignment operator for setting the value directly
        __device__ Proxy& operator|=(u_int8_t value) {
            array.data |= (value << (BITS * idx));   // Set new value into the specific slot
            return *this;
        }
    };

    // Overload the [] operator to return a Proxy object
    __device__ Proxy operator[](u_int8_t idx) {
        return Proxy(*this, idx);
    }
};

// calculates the amount of inpoly_upper_bound_kernel = cp.ElementwiseKernel('int16 N', 'int16 R',     "R = (N**2 + N + 2)/2",     "poly_upper_bound_kernel" )tersections for each polygone to prepare new memory allocation and batch the cutting neurons

__device__ inline u_int16_t vect_evaluates_to_zero(poly_idx poly_idx, half* values, u_int16_t layer_width, u_int32_t batchsize){
    extern __shared__ char shared_mem[];
    char &more_lines = shared_mem[0];
    u_int32_t *min_max_data = (u_int32_t*) shared_mem + 1 + threadIdx.x * SIMULT_NEURONS / 16;
    u_int16_t total_chunks = (layer_width + SIMULT_NEURONS - 1)/SIMULT_NEURONS;    
    u_int16_t intersections = 0;    
    // chunk the lines to not exceed the maximum shared memory
    for(u_int16_t line_chunk_idx = 0; line_chunk_idx < total_chunks; line_chunk_idx++){        
        memset(min_max_data, 0, SIMULT_NEURONS/16*sizeof(u_int32_t)); // reset the shared memory
        //CUDA_PRINTF("line_chunk_idx: %u\n", line_chunk_idx);
        // for each line chunk we process the given polygon
        for (u_int16_t i = 0; i < poly_idx.get_len(); i++){
            //CUDA_PRINTF("i: %u\n", i);
            // for each line in the chunk keep track of weither we are higher or lower than -EPSILON and EPSILON
            for(u_int16_t l_idx = line_chunk_idx * SIMULT_NEURONS; l_idx < (line_chunk_idx+1) * SIMULT_NEURONS; l_idx+=16){
                //CUDA_PRINTF("l_idx: %u\n", l_idx);
                min_max_bits_array<4> &min_max = (min_max_bits_array<4>&)min_max_data[l_idx%SIMULT_NEURONS/16]; // pack the bits to use 4byte registers properly
                if(l_idx < layer_width){                    
                    __half2 local_vals[8];
                    memset(local_vals, 0, 8*sizeof(__half2)); //this allows us to ignore the case where we exceed layer_width
                    memcpy(local_vals, values + IDX(poly_idx.get_start() + i, l_idx, layer_width), min(16, layer_width - l_idx)*sizeof(__half)); // copy over the values from global memory
                    
                    for(u_int8_t pack_idx = 0; pack_idx < 8; pack_idx++){                                         
                        u_int32_t is_lower = __hltu2_mask(local_vals[pack_idx], H2_EPSILON_NEG);
                        u_int32_t is_higher = __hgtu2_mask(local_vals[pack_idx], H2_EPSILON);
                        min_max[pack_idx] |= (0b0001 & is_lower) | (0b0010 & is_higher) | (0b0100 & (is_lower >> 16)) | (0b1000 & (is_higher >> 16)); // set the min max bits of the two halfs                        
                        if(l_idx+pack_idx*2 == 68){
                        CUDA_PRINTF("%u: is_lower: 0x%08x, is_higher: 0x%08x\n", l_idx + pack_idx*2,is_lower, is_higher);
                        PRINT_HALF2(local_vals[pack_idx]);
                        }
                    }
                }
                min_max_data[l_idx%SIMULT_NEURONS/16] = min_max.data; //transfer the register value to the shared memory                
            }            
        }
        //evaluate the min_max bits to find the intersections
        for(u_int16_t i=0; i < SIMULT_NEURONS/16; i++){
            const u_int32_t mask = 0b01010101010101010101010101010101; //only count high bits beeing shifte into the low bits
            u_int32_t shifted_pairs = min_max_data[i] >> 1;
            u_int32_t both_set_pairs = min_max_data[i] & shifted_pairs & mask;
            if(68/16 == i + line_chunk_idx * SIMULT_NEURONS/16){
                CUDA_PRINTF("i=%u\n", i);
                PRINT_BINARY_UINT32(min_max_data[i]);
                PRINT_BINARY_UINT32(shifted_pairs);
                PRINT_BINARY_UINT32(mask);
                PRINT_BINARY_UINT32(both_set_pairs);
                CUDA_PRINTF("bits= %u\n", __popc(both_set_pairs));
            }
            //CUDA_PRINTF("__popc(both_set_pairs)=%d\n", __popc(both_set_pairs));
            intersections += __popc(both_set_pairs); // count the intersections
        }
        if(intersections > batchsize){
            CUDA_PRINTF("more_lines\n");
            more_lines |= 1;
            return batchsize;
        }
    }    
    return intersections;
}


__global__ void calc_poly_intersection_count_kernel_vect(poly_idx* poly_idxs, half* values, u_int16_t* intersection_counts, u_int32_t layer_width, u_int32_t poly_count, u_int32_t batchsize, char* results){

    extern __shared__ char shared_mem[];
    int glob_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (glob_idx >= poly_count) return;
    shared_mem[threadIdx.x] = 0;
    poly_idx &poly_ref = poly_idxs[glob_idx];
    u_int16_t &intersection_count = intersection_counts[glob_idx];
    
    intersection_count = vect_evaluates_to_zero(poly_ref, values, layer_width, batchsize);

    if (threadIdx.x == 0) {
        //printf("results[%d]: %d\n", blockIdx.x, shared_mem[0]);
        results[blockIdx.x] = shared_mem[0];
    }
}


extern "C" bool calc_poly_intersection_count_vect(poly_idx* poly_idxs, half* values, u_int16_t* intersection_counts, u_int16_t layer_width, u_int32_t poly_count, u_int32_t block_size, u_int32_t batchsize){
    int grid_size = (poly_count + block_size - 1) / block_size; //hack for ceil without using ceil
    char* d_results;
    cudaMalloc((void**)&d_results, grid_size);
    cudaMemset(d_results, 0, grid_size);    
    calc_poly_intersection_count_kernel_vect<<<grid_size, block_size, block_size * SIMULT_NEURONS / 4 + 1>>>(poly_idxs, values, intersection_counts, layer_width, poly_count, batchsize, d_results);
    char results[grid_size];    
    cudaMemcpy(results, d_results, grid_size, cudaMemcpyDeviceToHost);
    cudaFree(d_results);
    for(int i = 0; i < grid_size; i++){
        if (results[i] != 0){
            //printf("returning true because results[%d]: %hhu\n", i, results[i]);
            return true;
        }
    }
    return false;
}


__global__ void calc_poly_intersection_count_kernel(poly_idx* poly_idxs, half* values, u_int16_t* intersection_counts, u_int32_t layer_width, u_int32_t poly_count, u_int32_t batchsize, char* results){

    extern __shared__ char shared_mem[];
    int glob_idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (glob_idx >= poly_count) return;
    shared_mem[threadIdx.x] = 0;
    poly_idx &poly_ref = poly_idxs[glob_idx];
    u_int16_t &intersection_count = intersection_counts[glob_idx];
    intersection_count = 0;
    
    for(u_int16_t l_idx = 0; l_idx < layer_width; l_idx++){
        if (evaluates_to_zero(poly_ref, values,layer_width, l_idx)){
            if (intersection_count >= batchsize){
                CUDA_PRINTF("more_lines\n");
                shared_mem[0] |= 1;
                break;
            }
            CUDA_PRINTF("intersection_found: %u\n", l_idx);
            D(print_poly_values(poly_ref, values, l_idx, layer_width));

            intersection_count++;            
        }
    }

    if (threadIdx.x == 0) {
        //printf("results[%d]: %d\n", blockIdx.x, shared_mem[0]);
        results[blockIdx.x] = shared_mem[0];
    }
}


extern "C" bool calc_poly_intersection_count(poly_idx* poly_idxs, half* values, u_int16_t* intersection_counts, u_int16_t layer_width, u_int32_t poly_count, u_int32_t block_size, u_int32_t batchsize){    
    int grid_size = (poly_count + block_size - 1) / block_size; //hack for ceil without using ceil
    char* d_results;
    cudaMalloc((void**)&d_results, grid_size);
    cudaMemset(d_results, 0, grid_size);
    calc_poly_intersection_count_kernel<<<grid_size, block_size, block_size>>>(poly_idxs, values, intersection_counts, layer_width, poly_count, batchsize, d_results);
    char results[grid_size];    
    cudaMemcpy(results, d_results, grid_size, cudaMemcpyDeviceToHost);
    cudaFree(d_results);
    for(int i = 0; i < grid_size; i++){
        if (results[i] != 0){
            //printf("returning true because results[%d]: %hhu\n", i, results[i]);
            return true;
        }
    }
    return false;
}