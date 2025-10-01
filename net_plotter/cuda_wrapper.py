#!/usr/bin/env python
import torch
import ctypes
import numpy as np
import os
from numba import jit

# Hyperparameters
BATCH_SIZE = 20 # Amount of polygones that each worker/thread processes at most before ending an iteration and rebalancing load.
DEBUG = False # Enable/disable debug prints
COUNTER_BLOCKSIZE = 256 # Blocksize for the intersection counting kernel. Optimal choices depend on the GPU architecture.
CUTTER_BLOCKSIZE = 128 # Blocksize for the cutting kernel. Optimal choices depend on the GPU architecture.
CUTTING_LINES_BINS = 12 # Number of cuts that a single cuda worker/thread performs per iteration. Lower values increase parallelism, higher values reduce overhead.
POINTS_SPARE_MEMORY = 2 # Multiples of worst case per iteration memory usage for points thats allocated for spare. Results in less copying

lib_name = 'intersect_count.so'
lib_path = os.path.join(os.path.dirname(__file__), lib_name)
dll = ctypes.CDLL(lib_path)

c_intersect_counter = dll.calc_poly_intersection_count
c_intersect_counter_vect = dll.calc_poly_intersection_count_vect

def intersect_counter(poly_idxs, points, values, intersection_counts, layer_width, lastLine):
    poly_count = len(poly_idxs)
    poly_idxs = ctypes.c_void_p(poly_idxs.data_ptr())
    values = ctypes.c_void_p(values.data_ptr())
    intersection_counts_ptr = ctypes.c_void_p(intersection_counts.data_ptr())
    points = ctypes.c_void_p(points.data_ptr())
    return c_intersect_counter_vect(poly_idxs, values, intersection_counts_ptr, layer_width, poly_count, COUNTER_BLOCKSIZE, BATCH_SIZE, lastLine)

lib_name = 'poly_cutter.so'
lib_path = os.path.join(os.path.dirname(__file__), lib_name)
cutting_dll = ctypes.CDLL(lib_path)
c_cutting_kernel = cutting_dll.cut_polys


# intersection count starts at first cut poly
# new_poly_offsets is always 0 in the first (0 offset for the first), then one upper bound for each poly
#
def cutting_kernel(points, values, poly_idxs, intersection_counts, bin_edge_offsets, layer_width, last_line):
    """
    Prepares and calls the cutting kernel. Returns the new points and poly_idxs after cutting, as well as the last line that was completely processed.
    """


    zero_offset = bin_edge_offsets[0] #the index of the first cut polygon

    dbg_print("calculating new poly offsets")
    poly_upper_bounds = torch.empty(len(intersection_counts) + 1, dtype=torch.int32) 
    poly_upper_bounds[1:] = (intersection_counts**2 + intersection_counts)/2 + 1 # worst case scenario for new poly's
    poly_upper_bounds[0] = len(poly_idxs) # start the first offset after the old poly's
    new_poly_offsets = torch.cumsum(poly_upper_bounds, dim=0, dtype=torch.int32) # calculate the offset where new poly's are insterted by each thread


    dbg_print("calculating new points offsets")
    points_upper_bounds = poly_upper_bounds * 4 # each time a new poly is created, 4 points can be added
    points_upper_bounds *= POINTS_SPARE_MEMORY # leave some spare memory to not relocate the points if there are gaps    
    points_upper_bounds[1:] += _get_len(poly_idxs[zero_offset:])+35 # add the new points to the old ones since we copy them over plus temp space
    points_upper_bounds[0] = len(points) # leave space for the existing points
    new_point_offsets = torch.cumsum(points_upper_bounds,dim=0,dtype=torch.int32) # calculate the offset where new points are inserted by each thread


    dbg_print("allocating new space")            
    new_poly_count = new_poly_offsets[-1].item() # upper bound to total new polys
    new_poly_idxs = torch.full((len(poly_idxs) + new_poly_count,), -1, dtype=torch.int32) #expand size by the upper bound
    new_poly_idxs[:len(poly_idxs)] = poly_idxs
    new_points_count = new_point_offsets[-1].item() # upper bound to total new points
    new_points = torch.full((len(points)+ new_points_count,2), torch.nan, dtype=torch.float32) #expand size by the worst case scenario
    new_points[:len(points)] = points # copy over the old points

    bin_count= len(bin_edge_offsets) - 1

    values = values.contiguous()
    # dim_order = _infer_layout(values)
    # dbg_print("values dim order: ", dim_order)
    new_points = new_points.contiguous()
    # dim_order = _infer_layout(new_points)
    # dbg_print("new_points dim order: ", dim_order)
    new_point_offsets = new_point_offsets.contiguous()
    # dim_order = _infer_layout(new_point_offsets)
    # dbg_print("new_point_offsets dim order: ", dim_order)
    new_poly_idxs = new_poly_idxs.contiguous()
    # dim_order = _infer_layout(new_poly_idxs)
    # dbg_print("new_poly_idxs dim order: ", dim_order)
    new_poly_offsets = new_poly_offsets.contiguous()
    # dim_order = _infer_layout(new_poly_offsets)
    # dbg_print("new_poly_offsets dim order: ", dim_order)
    intersection_counts = intersection_counts.contiguous()
    # dim_order = _infer_layout(intersection_counts)
    # dbg_print("intersection_counts dim order: ", dim_order)


    dbg_print("processing following intersections:")
    dbg_print(intersection_counts)
    dbg_print("binned as follows:")
    dbg_print(bin_edge_offsets)
    d_new_points = ctypes.c_void_p(new_points.data_ptr())
    d_values = ctypes.c_void_p(values.data_ptr())
    d_new_point_offsets = ctypes.c_void_p(new_point_offsets.data_ptr())
    d_new_poly_idxs = ctypes.c_void_p(new_poly_idxs.data_ptr())
    d_new_poly_offsets = ctypes.c_void_p(new_poly_offsets.data_ptr())
     
    zero_poly_start = bin_edge_offsets[0].item()
    process_poly_count = (bin_edge_offsets[bin_count] - zero_poly_start).item()
    dbg_print("begin cutting polygons")

    last_line = c_cutting_kernel(d_new_points, d_values, d_new_point_offsets, d_new_poly_idxs, d_new_poly_offsets, 
                     zero_poly_start, process_poly_count, bin_count, layer_width, CUTTER_BLOCKSIZE, BATCH_SIZE, last_line)

    dbg_print("removing empty poly's")    
    poly_idxs = new_poly_idxs[new_poly_idxs!=-1].contiguous() # remove the empty poly's
    
    dbg_print("removing empty points")
    valid_points = ~new_points.isnan().any(dim=1)
    points = new_points[valid_points].contiguous()
    index_mapping = valid_points.cumsum(0,dtype=torch.int32) - 1
    old_start = _get_start(poly_idxs)
    length = _get_len(poly_idxs)
    new_start = index_mapping[old_start]
    poly_idxs = _set_polygone(new_start, length)

    dbg_print("done cutting")
    return points, poly_idxs,last_line 

    
def dbg_print(*args, **kwargs):
    if DEBUG:
        print(*args, **kwargs)

# helper to deal with bitfields
def _set_polygone(start,len):
    return (start << 5) | (len - 3)

def _get_start(poly):
    return poly >> 5

def _get_len(poly):
    return (poly & 0b11111) + 3

def _balance_blocks(poly_idxs, intersection_counts):
    """
    put poly_idx's in bins such that the intersections are balanced over the workers/threads. 
    Returns the bin_edge_idx's. Expects result to be at least the size of poly_idxs
    """

    #copy destinations
    result = torch.zeros(len(poly_idxs), dtype=torch.int32) 
    new_intersection_counts = torch.empty(len(intersection_counts), dtype=torch.int16)
    
    # values of the bins
    bin_edges = torch.linspace(0, BATCH_SIZE, CUTTING_LINES_BINS + 1, dtype=torch.int32)
    # indices of the bins
    edges_idx= torch.empty(CUTTING_LINES_BINS + 1, dtype=torch.int32, device='cpu')
    
    #make one 0-bin
    mask = intersection_counts == 0
    total = torch.sum(mask)
    result[:total] = poly_idxs[mask]
    edges_idx[0] = total

    #make the other bins
    for i in range(CUTTING_LINES_BINS):
        a = bin_edges[i]
        b = bin_edges[i+1]
        mask = (intersection_counts > a) & (intersection_counts <= b)
        total = torch.sum(mask)
        edges_idx[i+1] = edges_idx[i] + total

        #copy the bin in the new location
        result[edges_idx[i]:edges_idx[i+1]] = poly_idxs[mask]
        #align the intersections with that too
        new_intersection_counts[edges_idx[i]:edges_idx[i+1]] = intersection_counts[mask]

    #copy over to the old arrays
    poly_idxs[...] = result
    intersection_counts[...] = new_intersection_counts
    return edges_idx
    

@torch.no_grad()
def generate_polys(net, x_min, x_max, y_min, y_max):
    """
    Generates the polygones created by the neural network `net` over the area defined by (x_min, y_min) and (x_max, y_max).
    Returns the points and poly_idxs defining the polygones based on the points array.
    """
    torch.set_default_device('cuda')

    # gpu array's
    points = torch.tensor(((x_min,y_min), (x_min,y_max), (x_max,y_max), (x_max,y_min)), dtype=torch.float32)
    poly_idxs = torch.tensor((_set_polygone(0, 4)), dtype=torch.int32).reshape(1) 
    
    relus = [i for i, layer in enumerate(net) if isinstance(layer, torch.nn.ReLU)]

    # helper variables
    hidden_layer_count = len(relus)

    # generate polys
    for h in range(hidden_layer_count):
        dbg_print(f"---------------------starting with layer {h+1}----------------------")        
        more_lines = True
        last_line = -1
        
        while more_lines:
            dbg_print("evaluating points")            
            values = net[:relus[h]](points)
            values = values.view(len(points), -1)
            layer_width = values.shape[1]


            dbg_print("calculating intersections of")            
            intersection_counts = torch.empty(len(poly_idxs), dtype=torch.int16)
            intersect_counter(poly_idxs,points, values, intersection_counts, layer_width, last_line)
                
            # TODO maybe find intersections should stop after batchsize is reached
            total_intersections = torch.sum(intersection_counts)
            dbg_print(f"total intersections: {total_intersections}")
            if total_intersections == 0:
                break

            dbg_print("balancing blocks")
            bin_edge_offsets = _balance_blocks(poly_idxs, intersection_counts) # reorganize blocks such that threads with similar workloads are grouped together
            first_processed_poly_idx = bin_edge_offsets[0] # these are not cut, we skip them
            intersection_counts = intersection_counts[first_processed_poly_idx:] # remove the non-cut poly's
            

            last_len = len(poly_idxs)

            dbg_print("cutting polygone")                 
            points, poly_idxs, last_line = cutting_kernel( points, 
                            values, 
                            poly_idxs,
                            intersection_counts,
                            bin_edge_offsets,
                            layer_width,
                            last_line)
            
            dbg_print(f"last_line={last_line}")
            
            if(len(poly_idxs) == last_len or last_line == layer_width-1):
                more_lines = False
            else:
                more_lines = True
                
    torch.set_default_device('cpu')
    return points.cpu().numpy(), poly_idxs.cpu().numpy()

    
def plot_polys(points, poly_idxs):
    """
    Plots the polygones defined by the points and poly_idxs using matplotlib.
    """
    import matplotlib.pyplot as plt
    lines = poly_idxs_to_lines(points,poly_idxs)
    for i,line in enumerate(lines):
        plt.plot([line[0][0].cpu(),line[1][0].cpu()],[line[0][1].cpu(),line[1][1].cpu()], label=f"line {i}")
    plt.legend()
    plt.show()


def poly_idxs_to_lines(points,poly_idxs):
    """
    Converts poly_idxs to a list of lines defined by pairs of points.
    """
    lines = []
    for poly in poly_idxs:
        start = _get_start(poly)
        length = _get_len(poly)
        for i in range(length):
            p1 = points[start + i]
            p2 = points[start + (i+1)%length]
            lines.append((p1,p2))
    return lines


def poly_idxs_to_polys(points,poly_idxs):
    """
    Converts poly_idxs to a list of polygones defined by lists of points. More useful for further processing.
    Than the kernel internal structure from poly_idxs.
    """
    polys = []
    for poly in poly_idxs:
        start = _get_start(poly)
        length = _get_len(poly)
        polys.append([])
        for i in range(length):
            polys[-1].append(points[start + i])
    return polys


@jit('float32[:](float32[:,:], int32[:])')
def get_volumes(points, poly_idxs):
    """
    Calculates the volumes of the polygones defined by points and poly_idxs.
    """
    volumes = -np.ones(len(poly_idxs), dtype=np.float32)
    for i in range(len(poly_idxs)):
        start = poly_idxs[i] >> 5
        length = (poly_idxs[i] & 0b11111) + 3
        volume = 0
        mean = np.zeros(2,dtype=np.float32)
        for j in range(length):
            mean += points[start + j]/length
        for j in range(length):
            p1 = points[start + j]
            p2 = points[start + (j+1)%length]
            p3 = mean
            v1 = p1 - p2
            v2 = p3 - p1
            width = np.linalg.norm(v1)
            v1 = v1 / width
            v_orth = v2 - np.dot(v2,v1) * v1
            h = np.linalg.norm(v_orth)
            volume += h * width / 2

        volumes[i] = volume

    return volumes


@jit('float32(float32[:,:], int32[:], float32[:,:], float32)')
def density_around_samples(points, poly_idxs, samples, kernel_scale):
    """
    Calculates a density score based on the distance of the polygones to the samples.
    """
    total_density = 0
    for i in range(len(poly_idxs)):
        start = poly_idxs[i] >> 5
        length = (poly_idxs[i] & 0b11111) + 3

        mean_point = np.zeros(2,dtype=np.float32)   
        for j in range(length):
            mean_point += points[start + j] / length

        min_dist = np.inf
        for j in range(len(samples)):
            dist = np.linalg.norm(mean_point - samples[j])
            if dist < min_dist:
                min_dist = dist
        
        total_density += pow(2.718, -min_dist*(1/kernel_scale))        

    return total_density
    
        

@jit('int32(int32[:], int32)')
def used_points_count(poly_idxs, length):
    """
    The kernel copies points to make memory contiguous. Thus some points might lose all references during kernel execution.
    This function calculates how many points are still used by the polygones defined in poly_idxs
    """
    used_mask = np.zeros(length, dtype=np.int32)
    for i in range(len(poly_idxs)):
        start = poly_idxs[i] >> 5
        length = (poly_idxs[i] & 0b11111) + 3
        for j in range(length):
            used_mask[start + j] = 1

    return used_mask.sum()
    

@jit('int32[:](int32[:], int32)')
def used_points_mask(poly_idxs, length):
    """
    Same as used_points_count but returns a mask of used points instead of the count. This masks the points array returned by
    generate_polys to only include the points that are still used by polygones.
    """
    used_mask = np.zeros(length, dtype=np.int32)
    for i in range(len(poly_idxs)):
        start = poly_idxs[i] >> 5
        length = (poly_idxs[i] & 0b11111) + 3
        for j in range(length):
            used_mask[start + j] = 1

    return used_mask