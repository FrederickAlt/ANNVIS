import torch
import cupy as cp
import subprocess
from math import ceil

BATCH_SIZE = 8
DEBUG = True
COUNTER_BLOCKSIZE = 256
CUTTER_BLOCKSIZE = 256
SHARED_MEMORY = 64 * 1024
CUTTING_LINES_BINS = 4
POINTS_SPARE_MEMORY = 2 #multiples of worst case memory usage for points thats allocated for spare. Results in less copying

#TODO use streams and move initialization to early points

nvcc_options = ('use_fast_math', '-03')

# precompile cuda code
try:
    poly_cutter_src = subprocess.run(["nvcc", "-E", "cuda/poly_cutter.cu"], text=True, capture_output=True,check=True).stdout
except subprocess.CalledProcessError as e:
    print(e.stderr)

try:
    intersect_counter_src = subprocess.run(["nvcc", "-E", "cuda/intersect_counter.cu"], text=True, capture_output=True,check=True).stdout
except subprocess.CalledProcessError as e:
    print(e.stderr)


def dbg_print(*args, **kwargs):
    if DEBUG:
        print(*args, **kwargs)


# compile cuda code
#poly_cutting_kernel(h_point* points, poly_idx* poly_idxs, int *new_poly_offsets, int *points_offsets, half* values, short layer_width, int batchsize, int poly_count, int intersected_poly_offset)
cutting_kernel = cp.RawKernel(poly_cutter_src, "cut_polygones", options=nvcc_options)
#calc_poly_intersection_count(poly_idx* poly_idxs, half* values, short* intersection_counts, short layer_width, int poly_count)
intersect_counter_kernel = cp.RawKernel(intersect_counter_src, "count_intersections", options=nvcc_options)
#simple kernel to upper bound the generated polygones per thread
poly_upper_bound_kernel = cp.elementwise.ElementwiseKernel('int16 N', 'int16 R',
    "R = (N**2 + N + 2)/2",
    "poly_upper_bound_kernel"
)

# helper to deal with bitfields
def _set_polygone(start,len):
    return (start << 5) | len

# bins poly_idx such that the intersection counts are balanced. Returns the bin_edge_idx's. Expects result to be at least the size of poly_idxs
def _balance_blocks(poly_idxs, intersection_counts):
    result = cp.empty(len(poly_idxs), dtype=cp.int32)
    new_intersection_counts = cp.empty(len(intersection_counts), dtype=cp.int32)
    bin_edges = cp.linspace(0, BATCH_SIZE, CUTTING_LINES_BINS + 1, dtype=cp.int32)
    r_idx= cp.empty(CUTTING_LINES_BINS + 1, dtype=cp.int32)
    a=-1 #dirty way to have the first bin beeing 0

    for i in range(CUTTING_LINES_BINS + 1):
        b = bin_edges[i]        
        mask = (intersection_counts > a) & (intersection_counts <= b)
        total = cp.sum(mask)
        result[r_idx[-1]:r_idx[-1]+total] = poly_idxs[mask] # copy the next bin
        new_intersection_counts[r_idx[-1]:r_idx[-1]+total] = intersection_counts[mask] # apply the same to the intersection counts
        r_idx.append(r_idx[-1]+total)
        a=b

    poly_idxs[...] = result
    intersection_counts[...] = new_intersection_counts
    return r_idx
    

def generate_polys(net, x_min, x_max, y_min, y_max):
    torch.set_grad_enabled(False) # not needed


    # try to use cuda
    device = "cpu"
    if torch.cuda.is_available() and cp.cuda.is_available():
        print("CUDA is available! Training on GPU.")
        device = "cuda"
    net.to(device).half()
    

    # gpu array's
    points = cp.array(((x_min,y_min), (x_min,y_max), (x_max,y_max), (x_max,y_min)), dtype=cp.float16)
    poly_idxs = cp.array((_set_polygone(0, 4)), dtype=cp.int32)    
    
    # helper variables
    hidden_layer_count = len([1 for layer in net if isinstance(layer, torch.nn.Linear)]) - 1


    # generate polys
    for h in range(hidden_layer_count):
        dbg_print(f"---------------------starting with layer {h}----------------------")
        more_lines = False
        
        while not more_lines:        
            dbg_print("evaluating points")
            input_tensor = torch.from_dlpack(points.toDlpack())
            values = net.partial_forwad(input_tensor, h)
            values = cp.from_dlpack(values.toDlpack())


            dbg_print("calculating intersections")
            intersection_counts = cp.zeros(len(poly_idxs) + 1, dtype=cp.int16)
            intersect_counter_kernel((ceil(len(poly_idxs)/COUNTER_BLOCKSIZE))(COUNTER_BLOCKSIZE)(poly_idxs, values, intersection_counts[1:], layer_width, len(poly_idxs)))

            if max(intersection_counts) > BATCH_SIZE:
                more_lines = True # need to loop again
                intersection_counts = intersection_counts.trunc(BATCH_SIZE)
                batchsize = BATCH_SIZE
            else:
                batchsize = max(intersection_counts)
                more_lines = False # we are done after this

            # TODO maybe find intersections should stop after batchsize is reached
            if DEBUG:
                total_intersections = cp.sum(intersection_counts)
                dbg_print(f"total intersections: {total_intersections}")


            dbg_print("balancing blocks")
            bin_edge_offsets = _balance_blocks(poly_idxs, intersection_counts) # reorganize blocks such that threads with similar workloads are grouped together
            first_processed_poly_idx = bin_edge_offsets[0] # these are not cut, we skip them
            bin_edge_offsets = bin_edge_offsets[1:] # remove the first element from our bins, it marks the non-cut poly's end
            intersection_counts = intersection_counts[first_processed_poly_idx:] # remove the non-cut poly's
            

            dbg_print("calculating new poly offsets")
            poly_upper_bounds = cp.empty(len(intersection_counts) + 1, dtype=cp.int16) 
            poly_upper_bound_kernel(intersection_counts,poly_upper_bounds[1:]) # The worst case scenario as upper bound
            poly_upper_bounds[0] = 0
            new_poly_offsets = cp.cumsum(poly_upper_bounds) # calculate the offset where new poly's are insterted by each thread


            dbg_print("calculating new points offsets")
            points_upper_bounds = poly_upper_bounds * 4 # each time a new poly is created, 4 points can be added
            points_upper_bounds *= POINTS_SPARE_MEMORY # leave some spare memory
            points_upper_bounds += poly_idxs & 0b11111 # add the new points to the old ones since we copy them over
            point_offsets = cp.cumsum(points_upper_bounds) # calculate the offset where new points are inserted by each thread


            dbg_print("allocating new space")            
            new_poly_count = new_poly_offsets[-1] # upper bound to total new polys
            new_poly_idxs = cp.full(len(poly_idxs) + new_poly_count, 0xFFFFFFFF, dtype=cp.int32) #expand size by the upper bound
            new_points_count = point_offsets[-1] # upper bound to total new points
            new_points = cp.full(len(points) + new_points_count, 0xFFFFFFFF, dtype=cp.float16) #expand size by the worst case scenario


            dbg_print("cutting polygone")
            layer_width = values.shape[1]
            poly_count = len(poly_idxs)
            point_count = len(points)
            cutting_kernel.max_dynamic_shared_size_bytes = SHARED_MEMORY
            for i in range(len(bin_edge_offsets) - 1):               
                bin_start = bin_edge_offsets[i]
                bin_end = bin_edge_offsets[i+1] 
                bin_intersections = intersection_counts[bin_start : bin_end].sum()
                blocksize = min(SHARED_MEMORY // bin_intersections, CUTTER_BLOCKSIZE)
                binsize = bin_edge_offsets[i+1] - bin_edge_offsets[i] # TODO: it seems like new_poly_offsets currently have the 0-cut poly's removed but the kernel acts like they are still there
                cutting_kernel((ceil(binsize/blocksize))(blocksize)(new_points, new_poly_idxs, new_poly_offsets, point_offsets, values, layer_width, batchsize, poly_count, bin_start)) #cut the polygons


            dbg_print("removing empty poly's")
            poly_idxs = poly_idxs[poly_count:] # remove the old poly's
            poly_idxs = new_poly_idxs[new_poly_idxs != 0xFFFFFFFF] # remove the empty poly's
            del new_poly_idxs


            dbg_print("removing empty points")
            points = points[point_count:] # remove the old points
            points = new_points[new_points != 0xFFFFFFFF] # remove the empty points
            del new_points


    torch.set_grad_enabled(True)

if __name__ == "__main__":
    net = torch.nn.Sequential(
        torch.nn.Linear(2, 4),
        torch.nn.ReLU(),
        torch.nn.Linear(4, 4),
        torch.nn.ReLU(),
        torch.nn.Linear(4, 1),
        torch.nn.Sigmoid()
    )
    generate_polys(net, 0, 1, 0, 1)