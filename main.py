import torch
import cupy as cp
import subprocess
from math import ceil

BATCH_SIZE = 8
DEBUG = True
COUNTER_BLOCKSIZE = 256
CUTTER_BLOCKSIZE = 256
SHARED_MEMORY = 64 * 1024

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
#poly_cutting_kernel(h_point* points, poly_idx* poly_idxs, int *new_poly_offsets, int *points_offsets, half* values, short layer_width, int batchsize, int poly_count)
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

def generate_polys(net, x_min, x_max, y_min, y_max):

    # try to use cuda
    device = "cpu"
    if torch.cuda.is_available() and cp.cuda.is_available():
        print("CUDA is available! Training on GPU.")
        device = "cuda"
    net.to(device).half()
    torch.set_grad_enabled(False) # not needed



    # gpu array's
    points = cp.array(((x_min,y_min), (x_min,y_max), (x_max,y_max), (x_max,y_min)), dtype=cp.float16)
    poly_idxs = cp.array((_set_polygone(0, 4)), dtype=cp.int32)
    intersection_counts = cp.zeros_like(poly_idxs, dtype=cp.int16)
    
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
            intersect_counter_kernel((ceil(len(poly_idxs)/COUNTER_BLOCKSIZE))(COUNTER_BLOCKSIZE)(poly_idxs, values, intersection_counts, layer_width, len(poly_idxs)))

            if max(intersection_counts) > BATCH_SIZE:
                more_lines = True
                intersection_counts = intersection_counts.trunc(batchsize)                

            # TODO maybe find intersections should stop after batchsize is reached
            total_intersections = cp.sum(intersection_counts)
            dbg_print(f"total intersections: {total_intersections}")
            
            dbg_print("calculating new poly offsets")
            poly_upper_bounds = cp.empty_like(poly_idxs, dtype=cp.int16) 
            poly_upper_bound_kernel(intersection_counts,poly_upper_bounds) # The worst case scenario as upper bound
            new_poly_offsets = cp.cumsum(poly_upper_bounds) 

            dbg_print("calculating new points offsets")
            points_upper_bounds = poly_upper_bounds * 4 # each time a new poly is created, 4 points can be added
            new_points_counts = poly_idxs & 0b11111 + points_upper_bounds # add the new points to the old ones
            point_offsets = cp.cumsum(new_points_counts)

            dbg_print("cutting polygone")
            layer_width = values.shape[1]
            if more_lines:
                batchsize = BATCH_SIZE
            else:
                batchsize = intersection_counts.max()
            if SHARED_MEMORY > total_intersections * 8:
                cutting_kernel.max_dynamic_shared_size_bytes = total_intersections * 8
                
            cutting_kernel((ceil(len(poly_idxs)/CUTTER_BLOCKSIZE))(CUTTER_BLOCKSIZE)(points, poly_idxs, new_poly_offsets, point_offsets, values, layer_width, batchsize, len(poly_idxs)))

        # TODO: remove old poly's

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
    assert BLOCKSIZE *(BATCH_SIZE * 16 + MAX_POLY_CORNERS * 2 * 4) < 64 * 1024, "shared memory too big for GPU!"
    generate_polys(net, 0, 1, 0, 1)