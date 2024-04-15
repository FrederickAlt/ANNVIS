#define DEBUG 0
#define SIMULT_NEURONS 256 // must be a dividable by 16 
#define H2_EPSILON __floats2half2_rn(EPSILON, EPSILON)
#define H2_EPSILON_NEG __floats2half2_rn(-EPSILON, -EPSILON)
#define H_EPSILON __float2half(EPSILON)
#define H_EPSILON_NEG __float2half(-EPSILON)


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
    bool more_lines = *(bool*) shared_mem;
    u_int32_t *min_max_data = (u_int32_t*) shared_mem + 1;
    u_int16_t intersections = 0;
    // chunk the lines to not exceed the maximum shared memory
    for(u_int16_t line_chunk_idx = 0; line_chunk_idx < (layer_width + SIMULT_NEURONS - 1)/SIMULT_NEURONS; line_chunk_idx++){
        // for each line chunk we process the given polygon
        for (u_int16_t i = 1; i < poly_idx.get_len(); i++){
            // for each line in the chunk keep track of weither we are higher or lower than -EPSILON and EPSILON
            for(u_int16_t l_idx = line_chunk_idx * SIMULT_NEURONS; l_idx < line_chunk_idx * (SIMULT_NEURONS+1); l_idx+=16){

                // if layer_width is not divisible by 16 we process the rest differently
                if(l_idx + 16 > layer_width){
                    min_max_bits_array<2> min_max = {0}; // pack the bits to use 4byte registers properly
                    for(u_int8_t pack_idx = 0; l_idx + pack_idx < layer_width; pack_idx++){
                        u_int32_t val_index = IDX(poly_idx.get_start() + i, l_idx + pack_idx, layer_width);
                        __half val = values[val_index]; // float allows comparisons
                        min_max[pack_idx] |= (0b01 * (__hlt(val, H_EPSILON_NEG))) | (0b10 * (__hgt(val, H_EPSILON))); // set the min max bits of the two halfs
                    }
                    min_max_data[l_idx/16] = reinterpret_cast<u_int32_t&>(min_max); //transfer the register value to the shared memory
                }
                // pack the operations to fit in one register
                else{                     
                    min_max_bits_array<4> min_max = {0}; // pack the bits to use 4byte registers properly
                    for(u_int8_t pack_idx = 0; pack_idx < 8; pack_idx++){
                        u_int32_t val_index = IDX(poly_idx.get_start() + i, l_idx + pack_idx*2, layer_width);
                        __half2 val = reinterpret_cast<__half2*>(values)[val_index/2]; // float allows comparisons
                        u_int32_t is_lower = __hltu2_mask(val, H2_EPSILON_NEG);
                        u_int32_t is_higher = __hgtu2_mask(val, H2_EPSILON);
                        min_max[pack_idx] |= (0b0001 & is_lower) | (0b0010 & is_higher) | (0b0100 & (is_lower >> 16)) | (0b1000 & (is_higher >> 16)); // set the min max bits of the two halfs
                    }
                    min_max_data[l_idx/16] = reinterpret_cast<u_int32_t&>(min_max); //transfer the register value to the shared memory
                }                
            }            
        }
        //evaluate the min_max bits to find the intersections
        for(u_int16_t i=0; i < SIMULT_NEURONS/16; i++){
            min_max_data[i] = min_max_data[i] & min_max_data[i] >> 1; // each bit is one intersection
            intersections += __popc(min_max_data[i]); // count the intersections
        }
        if(intersections >= batchsize){
            more_lines |= 1;
        }
        
        return batchsize;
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
    calc_poly_intersection_count_kernel_vect<<<grid_size, block_size, block_size * SIMULT_NEURONS * 4 + 1>>>(poly_idxs, values, intersection_counts, layer_width, poly_count, batchsize, d_results);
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
            intersection_count++;
            if (intersection_count >= batchsize){
                shared_mem[0] |= 1;
                break;
            }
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