#define EPSILON 1e-3
#define DEBUG 1
# define SHARED_MEMORY 64 * 1024

#include "types.cuh"
#include "utils.cu"
#include <stdio.h>
#if DEBUG
#include <cassert>
#endif

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess) 
   {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

__device__ inline void make_new_poly(poly_idx* poly_idxs, h_point* points, poly_idx &old_poly_ref, h_point a, h_point b, u_int8_t before_a, u_int8_t before_b ,u_int32_t &last_poly_offset, u_int32_t &last_point_offset,bool a_is_corner, bool b_is_corner){
    
#if DEBUG
    assert (old_poly_ref.get_len() <= 254);
    CUDA_PRINTF("####################### generating new polygons from polygone: ###########################\n");
    CUDA_PRINTF("a=(%f,%f), b=(%f,%f), before_a %u, before_b %u, is corner: %d, %d, last_point_offset=%u, last_poly_offset=%u\n", a.get_x(),a.get_y(), b.get_x(),b.get_y(), before_a,before_b, a_is_corner, b_is_corner, last_point_offset, last_poly_offset);
    print_poly(old_poly_ref, points);
    assert(is_poly_healthy(old_poly_ref, points));
#endif

    //expand the available point memory space around the old polygon
    u_int32_t old_poly_start = old_poly_ref.get_start();
    u_int32_t old_poly_len = old_poly_ref.get_len();
    u_int32_t poly_b_start = old_poly_start;
    u_int32_t poly_b_end = old_poly_start + old_poly_len; //the first point behind the polygon
    while(!points[poly_b_end].is_valid()){poly_b_end++;}
    if(poly_b_start){ //make sure it is not the first point resulting in illegal memory access
        while(!points[--poly_b_start].is_valid()); //find the first valid point
        poly_b_start++; //move back to the first invalid point
    }    

    // calculate the length of the new polygons    
    D(assert(before_a != before_b);)
    u_int8_t len_a;
    if((before_b - before_a) >= 0){
        D(CUDA_PRINTF("len_a = %d\n", (before_b - before_a) + 2);)
        len_a = (before_b - before_a) + 2;
    }
    else{
        D(CUDA_PRINTF("len_a = %d\n", (old_poly_len + (before_b - before_a)) + 2);)
        len_a = (old_poly_len + (before_b - before_a)) + 2;
    }
    u_int8_t len_b = old_poly_len - len_a + 4;
    D(CUDA_PRINTF("len_b = %u\n", old_poly_len - len_a + 4);)
    len_a -= b_is_corner; // if b is a corner we don't need to add it
    len_b -= a_is_corner;
    D(assert(len_a >2 && len_b > 2);)    

    // make sure that the new polygon will fit in the old points memory    
    if (!b_is_corner && !a_is_corner && len_a == 3){ // if the new poly is a triangle this means that the other poly_idx_b has more points than may be available in the old points memory
        u_int32_t available_points = poly_b_end - poly_b_start;
        if(available_points < len_b){ // the new polygon wont fit so we swap a and b
            D(CUDA_PRINTF("reversing order of polygons\n");)
            h_point temp = a;
            a = b;
            b = temp;

            u_int8_t temp_idx = before_a;
            before_a = before_b;
            before_b = temp_idx;

            len_a = len_b;
            len_b = old_poly_len - len_a + 4;
        }
    }


    // create one new polygones    
    poly_idx &poly_idx_a = poly_idxs[++last_poly_offset];
    poly_idx &poly_idx_b = old_poly_ref;

    // initialize polygon a
    poly_idx_a.set_start(++last_point_offset);
    points[last_point_offset] = a;
    poly_idx_a.set_len(len_a);
    for(u_int8_t i = (before_a + 1)%old_poly_len; ; i = (i+1)%old_poly_len){        
        // copy the underlying points to the end
        points[++last_point_offset] = points[old_poly_start + i];
        
        // stop if we reached b
        if (i == before_b)
            break;
    }
    if(!b_is_corner) // if b is not a corner add it
        points[++last_point_offset] = b;
    
    // initialize polygon b
    int temp_start = ++last_point_offset;
    points[last_point_offset] = b;
    for(u_int8_t i = (before_b + 1)%old_poly_len; ; i = (i+1)%old_poly_len){
        // copy the underlying points to the end
        points[++last_point_offset] = points[old_poly_start + i];        
        
        // stop if we reached a
        if (i == before_a)
            break;
    }
    if(!a_is_corner) // if a is not a corner add it
        points[++last_point_offset] = a;
    
    //copy polygon b in the old location
    for(u_int8_t i = 0; i < len_b; i++){
        points[poly_b_start + i] = points[temp_start + i];
    }

    
    //invalidate old points
    u_int32_t remaining_points_start = poly_b_start + len_b;
    u_int32_t old_poly_end = old_poly_start + old_poly_len;
    CUDA_PRINTF("invalidating points betweent %u and %u\n", remaining_points_start, old_poly_end);
    for(u_int8_t i = 0; remaining_points_start + i < old_poly_end; i++){        
        points[remaining_points_start + i].invalidate();
    }
    last_point_offset-= len_b;

    //overwrite old reference
    D(CUDA_PRINTF("poly_idx_a: start=%u, len=%u\n", poly_idx_a.get_start(), poly_idx_a.get_len());)
    D(CUDA_PRINTF("setting poly_idx_b: start=%u, len=%u\n", poly_b_start, len_b);)
    poly_idx_b.set_start(poly_b_start);
    poly_idx_b.set_len(len_b);
    D(CUDA_PRINTF("poly_idx_a: start=%u, len=%u\n", poly_idx_a.get_start(), poly_idx_a.get_len());)

#if DEBUG   
    u_int32_t cur_poly_index = &old_poly_ref - poly_idxs;
    CUDA_PRINTF("adjusted=%u, inserted=%u\n", cur_poly_index, last_poly_offset);
    CUDA_PRINTF("finished with polygons:\n");
    
    print_poly(poly_idx_a, points);
    print_poly(poly_idx_b, points);
    CUDA_PRINTF("last_poly_offset's: %u\n", last_poly_offset);

    assert(is_poly_healthy(poly_idx_a, points));
    assert(is_poly_healthy(poly_idx_b, points));

    D(assert(poly_idx_b.get_len() == len_b);)
    D(assert(poly_idx_a.get_len() == len_a);)
    CUDA_PRINTF("##########################################################################################\n");
#endif
}

// TODO: change loop per line over poly's. Wait until all threads have a poly to cut or are finished before cutting
__device__ inline void cut_poly(poly_idx &poly_ref, line cutting_line, h_point* points, poly_idx* poly_idxs, u_int16_t layer_width, u_int32_t &last_poly_offset, u_int32_t &last_point_offset){
    u_int16_t len = poly_ref.get_len();
    u_int16_t a_idx = poly_ref.get_start();
    h_point intersect_pts[2];
    u_int8_t intersect_idx[2];
    bool is_corner[2] = {false, false};
    u_int16_t intersect_count = 0;
        
    for(u_int16_t i = 0; i < len; i++){
        point src = point_from(points[a_idx + i]); // where the line originates from
        point dest = point_from(points[a_idx + (i+1)%len]); // where it goes to
        edge e = line_from_points(src, dest);
        
        // check if the line intersects the edge
        float t = find_edge_intersection(e, cutting_line);
        // is there an intersection?
        if (t != INFINITY){
            intersect_pts[intersect_count] = h_point_from(e(t));
            intersect_idx[intersect_count++] = i;            
            D(CUDA_PRINTF("edge v=(%f,%f), b=(%f,%f) intersected by line v=(%f,%f), b=(%f,%f)\n", e.get_v().x, e.get_v().y, e.get_b().x, e.get_b().y, cutting_line.get_v().x, cutting_line.get_v().y, cutting_line.get_b().x, cutting_line.get_b().y);)
            if(intersect_count == 2){                 
                make_new_poly(poly_idxs, points, poly_ref, intersect_pts[0], intersect_pts[1], intersect_idx[0], intersect_idx[1], last_poly_offset, last_point_offset, is_corner[0], is_corner[1]);
                return;
            }
        }
        else if(find_point_intersection(src, cutting_line)){
            D(CUDA_PRINTF("corner found\n");)
            intersect_pts[intersect_count] = points[a_idx + i];
            intersect_idx[intersect_count] = i;
            is_corner[intersect_count] = true;
            intersect_count++;
            if(intersect_count == 2){
                D(CUDA_PRINTF("line: v=(%f,%f), b=(%f,%f) intersected corner (%f,%f).\n", cutting_line.get_v().x, cutting_line.get_v().y, cutting_line.get_b().x, cutting_line.get_b().y, intersect_pts[intersect_count-1].get_x(), intersect_pts[intersect_count-1].get_y());)
                // check that we don't add an existing line
                if(is_corner[0] && is_corner[1])
                    if(abs(intersect_idx[0] - intersect_idx[1]) == 1 || abs(intersect_idx[0] - intersect_idx[1]) == len - 1)
                        return;                
                make_new_poly(poly_idxs, points, poly_ref, intersect_pts[0], intersect_pts[1], intersect_idx[0], intersect_idx[1], last_poly_offset, last_point_offset, is_corner[0], is_corner[1]);
                return;
            }
        }
        else
            D(CUDA_PRINTF("edge v=(%f,%f), b=(%f,%f) not intersected by: v=(%f,%f), b=(%f,%f)\n", e.get_v().x, e.get_v().y, e.get_b().x, e.get_b().y, cutting_line.get_v().x, cutting_line.get_v().y, cutting_line.get_b().x, cutting_line.get_b().y);)
    }
    
    CUDA_PRINTF("no intersection found.\n");
    //assert(false); // should not happen
}


// recover from out of memory for points. Usually should never happen so this can be expensive TODO: insert_points_offset adjust
__device__ inline void densify_points(poly_idx * poly_idxs, h_point* points, int last_point_offset){
    u_int32_t new_idx = 0;
    u_int32_t moved_distance;
    int32_t moved_block_start = -1, moved_block_end = -1;
    for (int i = 0; i < last_point_offset+1; i++){
        if (points[i].is_valid() && i < last_point_offset){
            if(moved_block_start == -1) // if we are not in a block of moved points
                moved_block_start = i;            
            points[new_idx++] = points[i];
        }
        else{
            if(moved_block_start != -1) // if we are in a block of moved points
                moved_block_end = i;
            moved_distance = moved_block_end - new_idx;
            // fixup the polygon references
            for(int j = 0; j < poly_idxs->get_len(); j++){
                if(poly_idxs[j].get_start() >= moved_block_start && poly_idxs[j].get_start() < moved_block_end)
                    poly_idxs[j].set_start(poly_idxs[j].get_start() - moved_distance);
            }
        }
    }
    last_point_offset -= moved_distance; //the last moved distance
}

// perform the cuts per batch of neurons and polygone. Saves the results in a new array.
// points_offsets starts with the first intersected polygon
// new_poly_offsets starts with the first intersected polygon
__global__ void poly_cutting_kernel(h_point* points, half* values, u_int32_t *points_offsets, poly_idx* poly_idxs, u_int32_t *new_poly_offsets, u_int16_t layer_width,
                                    u_int32_t bin_len, int16_t* line_offsets, u_int8_t batchsize){
    
    u_int32_t glob_idx = threadIdx.x + blockIdx.x * blockDim.x;
    D(mainPrint("kernel start\n");)
    if(glob_idx >= bin_len) return;
        
    extern __shared__ line shared_line_buffer[];
    u_int32_t line_buffer_offset = line_offsets[threadIdx.x]; // the shared memory that belongs to this thread
    line* line_buffer = &shared_line_buffer[line_buffer_offset]; // intersecting lines
    
    u_int32_t last_point_offset = points_offsets[glob_idx] - 1; // pointer to the last point in the point buffer for this thread (increased at every insertion)
    
    D(CUDA_PRINTF("inserting points at %u and polys at %u\n", points_offsets[glob_idx], new_poly_offsets[glob_idx]);)
    u_int32_t last_poly_offset = new_poly_offsets[glob_idx]; // the index of the last polygon
    poly_idxs[last_poly_offset] = poly_idxs[glob_idx]; // copy the polygon into coalescent memory
    poly_idxs[glob_idx].invalidate(); // invalidate the old polygon
    u_int32_t cur_poly_offset = last_poly_offset; // currently processed poly
    
    D(CUDA_PRINTF("generating lines\n");)
    // fill the line buffer with the intersecting lines for the polygone
    u_int16_t cut_count = 0; // amount of intersecting lines    
    for(u_int16_t l_idx = 0; l_idx < layer_width; l_idx++){
        if(evaluates_to_zero(poly_idxs[cur_poly_offset], values, layer_width, l_idx)){
            D(CUDA_PRINTF("generating line %u\n", (unsigned int) cut_count);)
            line temp = line_from_values(poly_idxs[cur_poly_offset], values, points, layer_width, l_idx);
            D(CUDA_PRINTF("line %u: v=(%f,%f), b=(%f,%f), mu=%f\n", (unsigned int) cut_count, temp.get_v().x, temp.get_v().y, temp.get_b().x, temp.get_b().y, temp.get_mu());)
            line_buffer[cut_count++] = temp;
            if(batchsize == cut_count)
                break;
        }
    }
    D(CUDA_PRINTF("generated %u lines\n", cut_count);)


    do{
    // perform the cuts
    for(u_int16_t cut_idx = 0; cut_idx < cut_count; cut_idx++){
        D(CUDA_PRINTF("------------------------------------------- cutting poly %u with line %u----------------------------\n",(unsigned int) cur_poly_offset, (unsigned int) cut_idx);)
        cut_poly(poly_idxs[cur_poly_offset], line_buffer[cut_idx], points, poly_idxs, layer_width, last_poly_offset, last_point_offset);
        D(CUDA_PRINTF("last_poly_offset=%u\n", last_poly_offset);)
        D(assert(last_poly_offset < new_poly_offsets[glob_idx+1]));
        D(CUDA_PRINTF("------------------------------------------- ------------ -------------------------------------------\n");)
        if(__any_sync(__activemask(), points_offsets[glob_idx+1] - last_point_offset < poly_idxs[cur_poly_offset].get_len() + 5)){ //check if any thread in the warp could be running out of memory. This should rarely happen
            D(CUDA_PRINTF("recovering from out of memory\n");)
            densify_points(poly_idxs, points, last_point_offset);
#if DEBUG
            if(points_offsets[glob_idx+1] - last_point_offset < poly_idxs[cur_poly_offset].get_len() + 5){
                CUDA_PRINTF("Thread ran out of memory and was unable to recover from it. Free memory is %u, needed memory is %u\n", points_offsets[glob_idx+1] - last_point_offset, poly_idxs[cur_poly_offset].get_len() + 5);
                asm("trap;");
            }
#endif
        }
    }
#if DEBUG
    CUDA_PRINTF("###########finished cutting poly with following polys###########\n\n");
    D(CUDA_PRINTF("new_poly_offsets=%u last_point_offset=%u, last_poly_offset=%u\n",new_poly_offsets[glob_idx], last_point_offset, last_poly_offset);)    
    for(uint pidx=new_poly_offsets[glob_idx]; pidx <= last_poly_offset; pidx++){
        poly_idx to_print_pidx = poly_idxs[pidx];
        CUDA_PRINTF("poly %u: \n", (unsigned int) pidx);
        print_poly(to_print_pidx, points);
        printf("\n");
    }
    CUDA_PRINTF("###############################################################\n");
#endif
    cur_poly_offset++;// proceed to the next polygon
    }while(cur_poly_offset <= last_poly_offset); // is there any next polygone?

    D(CUDA_PRINTF("finished with last_point_offset %u and last_poly_offset %u\n", last_point_offset , last_poly_offset );)
};

extern "C" void cut_polys(h_point* d_points, half* d_values, u_int32_t *d_new_point_offsets, poly_idx *d_poly_idxs, u_int32_t *d_new_poly_offsets, 
u_int16_t *intersection_counts, u_int32_t *d_bin_edge_offsets, u_int32_t bin_count, u_int16_t layer_width, u_int32_t blocksize, u_int8_t batchsize){
    
    D(printf("starting poly cutting\n");)

    // copy this to host for calculations
    int *bin_edge_offsets = new int32_t[bin_count + 1];
    gpuErrchk(cudaMemcpy(bin_edge_offsets, d_bin_edge_offsets, (bin_count + 1) * sizeof(int), cudaMemcpyDeviceToHost));


    // find the maximum bin size
    int max_bin_size = 0;
    for(int i = 0; i < bin_count; i++){
        D(printf("%d/%d\n", i,bin_count);)
        max_bin_size = max(max_bin_size, bin_edge_offsets[i+1] - bin_edge_offsets[i]);
    }


    // shared memory offsets
    int16_t line_offsets[max_bin_size];


#if DEBUG
    //print out all intersections
    for(int i = 0; i < bin_count; i++){
        printf("bin %d: ", i);
        for(int j = bin_edge_offsets[i]; j < bin_edge_offsets[i+1]; j++){
            printf("%d -> %u; ",j, (unsigned int) intersection_counts[j]);
        }
        printf("\n");
    }
#endif
    

    //launch a kernel for every bin
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    u_int32_t zero_poly_start = bin_edge_offsets[0];
    for(int bin_idx=0; bin_idx < bin_count; bin_idx++){
        u_int32_t bin_len = bin_edge_offsets[bin_idx+1] - bin_edge_offsets[bin_idx]; //total amount of polygons in the bin
        if (bin_len == 0){
            D(printf("bin is empty\n");)
            continue;
        }
        u_int32_t bin_start = bin_edge_offsets[bin_idx]; // start index of the bin in the polygons array
        u_int32_t zero_intersect_bin_start = bin_start-zero_poly_start; // start index of the bin in the intersections array. This leaves out the 0 intersections in the beginning as that is useless information (all 0)
        u_int32_t max_block_intersections, block_intersections;
        block_intersections = max_block_intersections = intersection_counts[zero_intersect_bin_start];
        restart:
        for(int i = 1; i < bin_len; i++){
            if (i % blocksize == 0){
                max_block_intersections = max(max_block_intersections, block_intersections);
                block_intersections = 0;
            }
            block_intersections += intersection_counts[zero_intersect_bin_start + i];
            if (block_intersections > SHARED_MEMORY / sizeof(line)){
                blocksize/=2; // reduce the blocksize
                max_block_intersections = 0; // restart the loop
                goto restart; 
            }
        }
        max_block_intersections = max(max_block_intersections, block_intersections);
        if (DEBUG)
            assert(max_block_intersections > 0); // should not be possible

        u_int32_t shared_memory_usuage = max_block_intersections * sizeof(line); // the amount of shared memory that will be used
                
        // for every block segment the shared memory properly
        for(int i = 0; i < bin_len; i++){
            if(i % blocksize == 0) // new blocks startes -> new shared memory starts
                line_offsets[i] = 0;
            else
                line_offsets[i] = line_offsets[i-1] + intersection_counts[zero_intersect_bin_start+i-1];
        }

        int16_t *d_line_offsets;
        gpuErrchk(cudaMallocAsync(&d_line_offsets, bin_len * sizeof(int16_t), stream));
        gpuErrchk(cudaMemcpyAsync(d_line_offsets, line_offsets, bin_len * sizeof(int16_t), cudaMemcpyHostToDevice, stream));

        // start the kernel array's at bin start
        u_int32_t *d_bin_new_poly_offsets = d_new_poly_offsets + zero_intersect_bin_start;
        u_int32_t *d_bin_new_point_offsets = d_new_point_offsets + zero_intersect_bin_start;
        poly_idx *d_bin_poly_idxs = d_poly_idxs + bin_start;

        D(printf("starting kernel execution with parameters (%u,%u,%u)\n", (bin_len + blocksize - 1) / blocksize, blocksize, shared_memory_usuage);)
        poly_cutting_kernel<<<(bin_len + blocksize - 1) / blocksize, blocksize, shared_memory_usuage, stream>>>(
            d_points, d_values, d_bin_new_point_offsets, d_bin_poly_idxs, d_bin_new_poly_offsets, layer_width, bin_len, d_line_offsets, batchsize);

        gpuErrchk(cudaFreeAsync(d_line_offsets, stream));
    }

    // cleanup    
    delete[] bin_edge_offsets;

    // Check if kernel launch (and execution) caused any errors
    cudaError_t cudaStatus = cudaGetLastError();
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "poly_cutting_kernel launch failed: %s\n", cudaGetErrorString(cudaStatus));
    }
    D(printf("finished poly cutting\n");)
}