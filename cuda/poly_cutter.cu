/**
 * This implements the actualy polygon cutting algorithm in CUDA. 
 */


#define EPSILON 1e-5
#define DEBUG 0
#define WARN 0
#define SHARED_MEMORY 64 * 1024

#include "types.cuh"
#include "utils.cu"
#include <stdio.h>
#if DEBUG or WARN
#include <cassert>
#endif

#define REST_SUBSTRACT(a, b, c) ((a + (c-b))%c)


__device__ inline void make_new_poly(poly_idx* poly_idxs, point* points, poly_idx &old_poly_ref, point a, point b, u_int8_t before_a, u_int8_t before_b ,u_int32_t &last_poly_offset, u_int32_t &last_point_offset ,u_int32_t &first_point_offset,bool a_is_corner, bool b_is_corner){
    
#if DEBUG
    assert (old_poly_ref.get_len() <= 254);
    CUDA_PRINTF("####################### generating new polygons from polygone: ###########################\n");
    CUDA_PRINTF("a=(%f,%f), b=(%f,%f), before_a %u, before_b %u, is corner: %d, %d, last_point_offset=%u, last_poly_offset=%u\n", a.x,a.y, b.x,b.y, before_a,before_b, a_is_corner, b_is_corner, last_point_offset, last_poly_offset);
    print_poly(old_poly_ref, points);
    assert(is_poly_healthy(old_poly_ref, points));
#endif

    //expand the available point memory space around the old polygon
    u_int32_t old_poly_start = old_poly_ref.get_start();
    u_int32_t old_poly_len = old_poly_ref.get_len();
    u_int32_t poly_b_start = old_poly_start;
    u_int32_t poly_b_end = old_poly_start + old_poly_len; //the first point behind the polygon
    while(!points[poly_b_end].is_valid() && poly_b_end <= last_point_offset){poly_b_end++;}
    if(poly_b_start){ //make sure it is not the first point resulting in illegal memory access
        while(!points[--poly_b_start].is_valid() and poly_b_start >= first_point_offset); //find the first valid point
        poly_b_start++; //move back to the first invalid point
    }    

    // calculate the length of the new polygons    
    #if DEBUG
    if (before_a == before_b){
        CUDA_WARN("before_a == before_b, a=(%f,%f), b=(%f,%f)\n", a.x,a.y, b.x,b.y);
        CUDA_WARN("Their distance is %f >= %f\n", (a-b).norm(), EPSILON);
        D(assert(before_a != before_b);)
    }    
    #endif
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
    if(len_a <=2 || len_b <= 2){
        CUDA_WARN("len_a=%u, len_b=%u\n", len_a, len_b);
        CUDA_WARN("a=(%f,%f), b=(%f,%f), before_a %u, before_b %u, is corner: %d, %d, last_point_offset=%u, last_poly_offset=%u\n", a.x,a.y, b.x,b.y, before_a,before_b, a_is_corner, b_is_corner, last_point_offset, last_poly_offset);
        return;
    }

    // make sure that the new polygon will fit in the old points memory    
    if (!b_is_corner && !a_is_corner && len_a == 3){ // if the new poly is a triangle this means that the other poly_idx_b has more points than may be available in the old points memory
        u_int32_t available_points = poly_b_end - poly_b_start;
        if(available_points < len_b){ // the new polygon wont fit so we swap a and b
            D(CUDA_PRINTF("reversing order of polygons\n");)
            point temp = a;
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
        D(CUDA_PRINTF("i=%u, last_point_offset=%u\n", i, last_point_offset+1));   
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
        points[temp_start + i].invalidate();
    }

    
    //invalidate old points
    u_int32_t remaining_points_start = poly_b_start + len_b;
    u_int32_t old_poly_end = old_poly_start + old_poly_len;
    D(CUDA_PRINTF("invalidating points betweent %u and %u\n", remaining_points_start, old_poly_end);)
    for(u_int8_t i = 0; remaining_points_start + i < old_poly_end; i++){        
        points[remaining_points_start + i].invalidate();
    }
    last_point_offset-= len_b;

    //overwrite old reference
    poly_idx_b.set_start(poly_b_start);
    poly_idx_b.set_len(len_b);

#if DEBUG   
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
__device__ inline void cut_poly(poly_idx &poly_ref, line cutting_line, point* points, poly_idx* poly_idxs, u_int16_t layer_width, u_int32_t &last_poly_offset, u_int32_t &last_point_offset, u_int32_t first_point_offset){
    
    point intersect_pts[2];
    u_int8_t intersect_idx[2];
    bool is_corner[2] = {false, false};
    u_int16_t intersect_count = 0;
        
    for(u_int16_t i = 0; i < poly_ref.get_len(); i++){
        point src = points[poly_ref.get_start() + i]; // where the line originates from
        point dest = points[poly_ref.get_start() + (i+1)%poly_ref.get_len()]; // where it goes to
        edge e = edge_from_points(src, dest);

        D(CUDA_PRINTF("Processing edge b=(%f,%f), v=(%f,%f)\n", e.b.x, e.b.y, e.v.x, e.v.y);)
               
        // check if the line intersects the edge
        float t = find_edge_intersection(e, cutting_line);
        // is there an intersection?
        if (t != INFINITY){
            intersect_pts[intersect_count] = e(t);            

            if(intersect_count > 0)
                if((intersect_pts[0] - intersect_pts[1]).norm() < EPSILON)
                    continue;
            
            if((intersect_pts[intersect_count] - dest).norm() < EPSILON){
                D(CUDA_PRINTF("dest-Corner intersected\n");)      
                // parallel case
                is_corner[intersect_count] = true;
                intersect_idx[intersect_count++] = (i+ (poly_ref.get_len()+1))%poly_ref.get_len();
                // if we intersected the destination, then any intersection with following line or its dest node will induce a parallel line, thus skip
                i++;
            }
            else if((intersect_pts[intersect_count] - src).norm() < EPSILON){                
                D(CUDA_PRINTF("src-Corner intersected\n");)
                // parallel case
                is_corner[intersect_count] = true;   
                intersect_idx[intersect_count++] = i;
            }
            else{
                is_corner[intersect_count] = false;
                intersect_idx[intersect_count++] = i;
            }
            
            D(CUDA_PRINTF("edge v=(%f,%f), b=(%f,%f) intersected by line v=(%f,%f), b=(%f,%f) in point (%f,%f)\n", e.v.x, e.v.y, e.b.x, e.b.y, cutting_line.get_v().x, cutting_line.get_v().y, cutting_line.get_b().x, cutting_line.get_b().y, intersect_pts[intersect_count-1].x, intersect_pts[intersect_count-1].y);)
            if(intersect_count == 2){                 
                if((intersect_pts[0] - intersect_pts[1]).norm() < EPSILON or (intersect_idx[0] == intersect_idx[1])){
                    intersect_count--;
                    continue;
                }
                if(is_corner[0] and REST_SUBSTRACT(intersect_idx[0], intersect_idx[1], poly_ref.get_len()) == 1){
                    intersect_count--;
                    continue;           
                }
                if(is_corner[1] and REST_SUBSTRACT(intersect_idx[1], intersect_idx[0], poly_ref.get_len()) == 1){
                    intersect_count--;
                    continue;           
                }
                make_new_poly(poly_idxs, points, poly_ref, intersect_pts[0], intersect_pts[1], intersect_idx[0], intersect_idx[1], last_poly_offset, last_point_offset, first_point_offset, is_corner[0], is_corner[1]);
                return;
            }
        }        
    }
    
    D(CUDA_PRINTF("no intersection found.\n");)
    //assert(false); // should not happen
}


// recover from out of memory for points. Usually should never happen so this can be expensive
__device__ inline void densify_points(poly_idx * poly_idxs, point* points, u_int32_t &first_point_offset, u_int32_t &last_point_offset, u_int32_t &first_poly_offset, u_int32_t &last_poly_offset){
    
    u_int32_t moved_distance;
    int32_t invalid_block_start = -1, invalid_block_end = -1;
    
    for(int32_t i = last_point_offset; i >= first_point_offset; i--){
        if(!points[i].is_valid()){
            if(invalid_block_end == -1){ //new block beginning
                invalid_block_start = i;
                invalid_block_end = i;
            }
            else{ //old block exanding
                invalid_block_start = i;
            }
        }
        else if(invalid_block_start != -1 || i == first_point_offset){ //block ending or finished with all points (ending with invalid points)
            moved_distance = invalid_block_end - invalid_block_start + 1; //the end is inclusive so add 1
            for(u_int32_t j = invalid_block_end + 1; j <= last_point_offset; j++){ //move all points that follow
                points[j - moved_distance] = points[j];
                points[j].invalidate(); // invalidate old position as its duplicated now
            }
            invalid_block_start = -1;
            invalid_block_end = -1;
            D(CUDA_PRINTF("last_point_offset=%u", last_point_offset);)
            last_point_offset -= moved_distance;
            D(CUDA_PRINTF(" reduced to =%u\n", last_point_offset);)

            //update poly_idx's
            for(u_int32_t j = first_poly_offset; j <= last_poly_offset; j++){
                poly_idx &poly = poly_idxs[j];
                if(poly.is_valid() and poly.get_start() > invalid_block_end){
                    poly.set_start(poly.get_start() - moved_distance);
                }
            }
            #if WARN
            for(u_int32_t k = first_poly_offset; k <= last_poly_offset; k++){
                if(poly_idxs[k].is_valid()){
                    assert(is_poly_healthy(poly_idxs[k], points));
                }
            }    
            #endif
        }
    }
    #if WARN
    //check that all polygons are healthy
    for(u_int32_t i = first_poly_offset; i <= last_poly_offset; i++){
        if(poly_idxs[i].is_valid()){
            assert(is_poly_healthy(poly_idxs[i], points));
        }
    }    
    #endif
}


//TODO: <v,x> > mu berechnen fuer x in polygon
__device__ inline bool find_next_line(point* points,float* values,poly_idx* poly_idxs, poly_idx &initial_poly, u_int32_t &layer_width, line &intersection, u_int32_t &l_idx, u_int32_t &cut_count){

    for(; l_idx<layer_width; l_idx++){
        if(evaluates_to_zero(initial_poly, values, layer_width, l_idx)){
            #if DEBUG >1
            D(CUDA_PRINTF("following values qualified for a line:\n");)
            for(int i = 0; i < initial_poly.get_len(); i++){
                int val_index = (initial_poly.get_start()+i) * layer_width + l_idx;
                D(CUDA_PRINTF("value[%u]: %f\n", i, values[val_index]);)
            }            
            #endif
            intersection = line_from_values(initial_poly, values, points, layer_width, l_idx);
            if(!intersection.is_valid())
                continue;                
            D(CUDA_PRINTF("found line (%p,%u): v=(%f,%f), b=(%f,%f)\n", &initial_poly, l_idx, intersection.get_v().x, intersection.get_v().y, intersection.get_b().x, intersection.get_b().y);)
            cut_count++;
            l_idx++; // because we return after, increment the line            
            return true;
        }
    }
    return false;
};

// finds the next intersected polygon. If polygons are exhausted it returns false
__device__ inline bool find_next_intersected_poly(point* points,float* values, u_int32_t *points_offsets, poly_idx* poly_idxs, u_int32_t &layer_width, u_int32_t &last_poly_offset, u_int32_t &cur_poly_offset, 
                                                u_int32_t &last_poly_to_process, line &intersection){

    bool smaller = false;
    bool larger = false;    
    while(cur_poly_offset <= last_poly_to_process){
        poly_idx &cur_poly = poly_idxs[cur_poly_offset];

        for(point *corner = points + cur_poly.get_start(); corner < points + cur_poly.get_start() + cur_poly.get_len(); corner++){
            if(intersection(*corner) <EPSILON)
                smaller = true;
            else if(intersection(*corner) > EPSILON)
                larger = true;

            if(smaller && larger)
                return true;
        }
        
        cur_poly_offset++;
    }
    return false;
}


__device__ inline void deepcopy_initial_poly(poly_idx &poly_ref, point* points, poly_idx* poly_idxs, u_int32_t &last_poly_offset, u_int32_t &last_point_offset){
    poly_idx &new_poly = poly_idxs[last_poly_offset];
    new_poly.set_start(last_point_offset+1);
    new_poly.set_len(poly_ref.get_len());
    for(u_int8_t i = 0; i < poly_ref.get_len(); i++){
        points[++last_point_offset] = points[poly_ref.get_start() + i];
    }
}


__device__ inline  void invalidate_initial_poly(poly_idx &poly_ref, point* points){
    for(u_int8_t i = 0; i < poly_ref.get_len(); i++){
        points[poly_ref.get_start() + i].invalidate();
    }
    poly_ref.invalidate();
}


__global__ void poly_cutting_kernel(point* points, float* values, u_int32_t *points_offsets, poly_idx* poly_idxs, u_int32_t *new_poly_offsets, u_int32_t layer_width,
                                    u_int32_t processed_poly_count, u_int8_t batchsize, u_int32_t *last_lines, int32_t last_line){
    
    u_int32_t glob_idx = threadIdx.x + blockIdx.x * blockDim.x;
    extern __shared__ u_int32_t local_l_idx[];    
    if(glob_idx >= processed_poly_count){
        local_l_idx[threadIdx.x] = layer_width-1;
        return;
    }    

    D(CUDA_PRINTF("starting cutting poly %u with points_offsets=(%u,%u), new_poly_offsets=(%u,%u),\n", glob_idx, points_offsets[glob_idx], points_offsets[glob_idx+1], new_poly_offsets[glob_idx], new_poly_offsets[glob_idx+1]);)
    
    u_int32_t last_point_offset = points_offsets[glob_idx] -1; // pointer to the last point in the point buffer for this thread (increased at every insertion)    
    u_int32_t last_poly_offset = new_poly_offsets[glob_idx]; // the index of the last polygon
    u_int32_t first_poly_offset = last_poly_offset; // the index of the first polygon
    u_int32_t first_point_offset = last_point_offset; // the index of the first point
    poly_idx &initial_poly = poly_idxs[glob_idx];
    deepcopy_initial_poly(initial_poly, points, poly_idxs, last_poly_offset, last_point_offset);
    

    u_int32_t l_idx = last_line+1;
    u_int32_t cut_count = 0;
    line intersection;    
    u_int32_t last_poly_to_process = last_poly_offset; // next line cuts all current polys
    u_int32_t cur_poly_offset = first_poly_offset; // start over    
    bool poly_found = false;        
    if(!find_next_line(points, values, poly_idxs, initial_poly, layer_width, intersection, l_idx, cut_count)){
        CUDA_WARN("no lines to cut for poly %u at address %p\n", glob_idx, &initial_poly);
        goto pre_exit;
    }
        
    
    while(true){
        #if DEBUG
        // if(!unreferenced_points_check(points, poly_idxs, new_poly_offsets[glob_idx], new_poly_offsets[glob_idx+1], points_offsets[glob_idx], points_offsets[glob_idx+1])){
        //     CUDA_PRINTF("\033[31mERROR: unreferenced points found\033[0m\n");
        //     print_valid_point_idxs(points, points_offsets[glob_idx], points_offsets[glob_idx+1]);            
        //     assert(false);
        // }
        // else
        //     CUDA_PRINTF("no unreferenced points found\n");
        #endif
        while(!poly_found){
            poly_found = find_next_intersected_poly(points, values, points_offsets, poly_idxs, layer_width, last_poly_offset, cur_poly_offset, last_poly_to_process, intersection);
            D(if(poly_found))
                D(CUDA_PRINTF("found intersecting poly %u\n", cur_poly_offset);)
            if(!poly_found){ //finished cutting all polys with current line
                if(cut_count == batchsize)
                    goto pre_exit;

                if(!find_next_line(points, values, poly_idxs, initial_poly, layer_width, intersection, l_idx, cut_count)){
                    D(CUDA_PRINTF("no more lines to cut\n");)
                    goto pre_exit;
                }
                else{                    
                    last_poly_to_process = last_poly_offset;
                    cur_poly_offset = first_poly_offset;
                }
            }
        }                                     
                
        D(CUDA_PRINTF("------------------------------------------- cutting poly ----------------------------\n");)        
        cut_poly(poly_idxs[cur_poly_offset], intersection, points, poly_idxs, layer_width, last_poly_offset, last_point_offset, first_point_offset);
        cur_poly_offset++;
        poly_found = false;
#if DEBUG
        
        if(last_poly_offset >= new_poly_offsets[glob_idx+1]){
            CUDA_PRINTF("\033[31mERROR: last_poly_offset %u exceeded upper bound %u\033[0m\n", last_poly_offset, new_poly_offsets[glob_idx+1]);
            assert(last_poly_offset < new_poly_offsets[glob_idx+1]);
        }
#endif
        D(CUDA_PRINTF("------------------------------------------- ------------ -------------------------------------------\n");)
        if(__any_sync(__activemask(), points_offsets[glob_idx+1] <= last_point_offset + poly_idxs[cur_poly_offset].get_len() + 4)){ //check if any thread in the warp could be running out of memory. This should rarely happen but if it does we need the remove points that are not refernced to make space
            asm("trap;"); // currently densify_points is buggy. Crash the program. If this happens the kernel has to be re-run with a larger point buffer.
            D(CUDA_PRINTF("recovering from out of memory, last_point_offset has to be smaller than %u, but is %u\n", points_offsets[glob_idx+1]- poly_idxs[cur_poly_offset].get_len() - 4, last_point_offset);)
            densify_points(poly_idxs, points, first_point_offset, last_point_offset, first_poly_offset, last_poly_offset);
#if DEBUG
            if(points_offsets[glob_idx+1] <= last_point_offset + poly_idxs[cur_poly_offset].get_len() + 4){
                D(CUDA_PRINTF("recovering from out of memory failed, last_point_offset has to be smaller than %u, but is %u\n", points_offsets[glob_idx+1]- poly_idxs[cur_poly_offset].get_len() - 4, last_point_offset);)
                assert(false);
            }
#endif
        }
    }
    pre_exit:


#if DEBUG
    CUDA_PRINTF("###########finished cutting poly with following polys###########\n\n");
    D(CUDA_PRINTF("new_poly_offsets=%u last_point_offset=%u, last_poly_offset=%u\n",new_poly_offsets[glob_idx], last_point_offset, last_poly_offset);)    
    for(uint pidx=new_poly_offsets[glob_idx]; pidx <= last_poly_offset; pidx++){
        poly_idx to_print_pidx = poly_idxs[pidx];
        CUDA_PRINTF("poly %u: \n", (unsigned int) pidx);
        print_poly(to_print_pidx, points);
        CUDA_PRINTF("\n");
    }
    CUDA_PRINTF("###############################################################\n");
#endif
    invalidate_initial_poly(initial_poly, points);
        
    
    local_l_idx[threadIdx.x] = l_idx - 1;
    __syncthreads();

    // Find minimum l_idx
    for (uint i = 1; i < blockDim.x; i *= 2) {
        if (threadIdx.x % (2 * i) == 0 && (threadIdx.x + i) < blockDim.x) {
            local_l_idx[threadIdx.x] = min(local_l_idx[threadIdx.x], local_l_idx[threadIdx.x + i]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        last_lines[blockIdx.x] = local_l_idx[0];
    }

};


extern "C" int32_t cut_polys(point* d_points, float* d_values, u_int32_t *d_new_point_offsets, poly_idx *d_poly_idxs, u_int32_t *d_new_poly_offsets,u_int32_t zero_poly_start, u_int32_t process_poly_count, u_int32_t bin_count, u_int32_t layer_width, u_int32_t blocksize, u_int8_t batchsize, int32_t last_line){
    
    D(printf("starting poly cutting\n");)    
    d_poly_idxs = d_poly_idxs + zero_poly_start;

    u_int32_t *d_last_line;
    cudaMalloc(&d_last_line, (process_poly_count + blocksize - 1) / blocksize * sizeof(int32_t));        
    
    if (process_poly_count == 0){
        D(printf("nothing to process\n");)
        return 0;
    }
    D(printf("starting kernel execution with parameters (%u,%u,%u)\n", (process_poly_count + blocksize - 1) / blocksize, blocksize, 0);)
    poly_cutting_kernel<<<(process_poly_count + blocksize - 1) / blocksize, blocksize, blocksize* sizeof(u_int32_t)>>>(
        d_points, d_values, d_new_point_offsets, d_poly_idxs, d_new_poly_offsets, layer_width, process_poly_count, batchsize, d_last_line, last_line);

    u_int32_t *h_last_line = (u_int32_t *) malloc((process_poly_count + blocksize - 1) / blocksize * sizeof(u_int32_t));
    cudaMemcpy(h_last_line, d_last_line, (process_poly_count + blocksize - 1) / blocksize * sizeof(u_int32_t), cudaMemcpyDeviceToHost);
    
    for(uint i = 1; i < (process_poly_count + blocksize - 1) / blocksize; i++){
        h_last_line[0] = min(h_last_line[0], h_last_line[i]);
    }

    // Check if kernel launch (and execution) caused any errors
    cudaError_t cudaStatus = cudaGetLastError();
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "poly_cutting_kernel launch failed: %s\n", cudaGetErrorString(cudaStatus));
    }
    D(printf("finished poly cutting\n");)
    return h_last_line[0];
}