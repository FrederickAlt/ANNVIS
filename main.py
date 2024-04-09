import torch
import ctypes
from math import ceil
import matplotlib.pyplot as plt
import numpy as np
import sys

BATCH_SIZE = 8
DEBUG = True
COUNTER_BLOCKSIZE = 256
CUTTER_BLOCKSIZE = 256
CUTTING_LINES_BINS = 4
POINTS_SPARE_MEMORY = 2 #multiples of worst case memory usage for points thats allocated for spare. Results in less copying

#TODO use streams and move initialization to early points

#TODO to incorp beyond accuracy visualization, thicken multiple lines

dll = ctypes.CDLL("./intersect_count.so")
c_intersect_counter = dll.calc_poly_intersection_count

def intersect_counter(poly_idxs, values, intersection_counts, layer_width):
    poly_count = len(poly_idxs)
    poly_idxs = ctypes.c_void_p(poly_idxs.data_ptr())
    values = ctypes.c_void_p(values.data_ptr())
    intersection_counts = ctypes.c_void_p(intersection_counts.data_ptr())
    c_intersect_counter(poly_idxs, values, intersection_counts, layer_width, poly_count, COUNTER_BLOCKSIZE, BATCH_SIZE)


cutting_dll = ctypes.CDLL("./poly_cutter.so")
c_cutting_kernel = cutting_dll.cut_polys

def _infer_layout(tensor):
    strides = tensor.stride()
    sorted_strides_with_dims = sorted(enumerate(strides), key=lambda x: x[1])
    sorted_dims = [dim for dim, stride in sorted_strides_with_dims]

    return sorted_dims[::-1]


# intersection count starts at first cut poly
# new_poly_offsets is always 0 in the first (0 offset for the first), then one upper bound for each poly
#
def cutting_kernel(points, values, poly_idxs, intersection_counts, bin_edge_offsets, layer_width):

    zero_offset = bin_edge_offsets[0] #the index of the first cut polygon

    dbg_print("calculating new poly offsets")
    poly_upper_bounds = torch.empty(len(intersection_counts) + 1, dtype=torch.int32) 
    poly_upper_bounds[1:] = ((intersection_counts+1)**2 + (intersection_counts+1))/2 + 1 # worst case scenario for new poly's
    poly_upper_bounds[0] = len(poly_idxs) # start the first offset after the old poly's
    new_poly_offsets = torch.cumsum(poly_upper_bounds, dim=0, dtype=torch.int32) # calculate the offset where new poly's are insterted by each thread


    dbg_print("calculating new points offsets")
    points_upper_bounds = poly_upper_bounds * 4 # each time a new poly is created, 4 points can be added
    #points_upper_bounds *= POINTS_SPARE_MEMORY # leave some spare memory to not relocate the points if there are gaps    
    points_upper_bounds[1:] += _get_len(poly_idxs[zero_offset:])+6 # add the new points to the old ones since we copy them over plus temp space
    points_upper_bounds[0] = len(points) # leave space for the existing points
    new_point_offsets = torch.cumsum(points_upper_bounds,dim=0,dtype=torch.int32) # calculate the offset where new points are inserted by each thread


    dbg_print("allocating new space")            
    new_poly_count = new_poly_offsets[-1].item() # upper bound to total new polys
    new_poly_idxs = torch.full((len(poly_idxs) + new_poly_count,), -1, dtype=torch.int32) #expand size by the upper bound
    new_poly_idxs[:len(poly_idxs)] = poly_idxs
    new_points_count = new_point_offsets[-1].item() # upper bound to total new points
    new_points = torch.full((len(points)+ new_points_count,2), torch.nan, dtype=torch.float16) #expand size by the worst case scenario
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
    h_intersection_counts = intersection_counts.cpu()
    # dim_order = _infer_layout(h_intersection_counts)
    # dbg_print("h_intersection_counts dim order: ", dim_order)
    bin_edge_offsets = bin_edge_offsets.contiguous()    
    # dim_order = _infer_layout(bin_edge_offsets)
    # dbg_print("bin_edge_offsets dim order: ", dim_order)


    dbg_print("processing following intersections:")
    dbg_print(intersection_counts)
    dbg_print("binned as follows:")
    dbg_print(bin_edge_offsets)
    d_new_points = ctypes.c_void_p(new_points.data_ptr())
    d_values = ctypes.c_void_p(values.data_ptr())
    d_new_point_offsets = ctypes.c_void_p(new_point_offsets.data_ptr())
    d_new_poly_idxs = ctypes.c_void_p(new_poly_idxs.data_ptr())
    d_new_poly_offsets = ctypes.c_void_p(new_poly_offsets.data_ptr())
    
    h_intersection_counts_p = ctypes.c_void_p(h_intersection_counts.data_ptr())
    d_bin_edge_offsets = ctypes.c_void_p(bin_edge_offsets.data_ptr())    
    dbg_print("begin cutting polygons")     
    c_cutting_kernel(d_new_points, d_values, d_new_point_offsets, d_new_poly_idxs, d_new_poly_offsets, h_intersection_counts_p, 
                     d_bin_edge_offsets, bin_count, layer_width, CUTTER_BLOCKSIZE, BATCH_SIZE)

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
    return points, poly_idxs
    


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

# bins poly_idx such that the intersection counts are balanced. Returns the bin_edge_idx's. Expects result to be at least the size of poly_idxs
def _balance_blocks(poly_idxs, intersection_counts):

    #copy destinations
    result = torch.empty(len(poly_idxs), dtype=torch.int32) 
    new_intersection_counts = torch.empty(len(intersection_counts), dtype=torch.int16)
    
    # values of the bins
    bin_edges = torch.linspace(0, BATCH_SIZE, CUTTING_LINES_BINS + 1, dtype=torch.int32)
    # indices of the bins
    edges_idx= torch.empty(CUTTING_LINES_BINS + 1, dtype=torch.int32)
    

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
    

def generate_polys(net, x_min, x_max, y_min, y_max):
    torch.set_grad_enabled(False) # not needed
    torch.set_default_device(device)
    
    print(f"using {device}.")

    # gpu array's
    points = torch.tensor(((x_min,y_min), (x_min,y_max), (x_max,y_max), (x_max,y_min)), dtype=torch.float16)
    poly_idxs = torch.tensor((_set_polygone(0, 4)), dtype=torch.int32).reshape(1) 
    
    # helper variables
    hidden_layer_count = len([1 for layer in net if isinstance(layer, torch.nn.Linear)]) - 1

    # generate polys
    for h in range(hidden_layer_count):
        dbg_print(f"---------------------starting with layer {h+1}----------------------")        
        more_lines = True        
        
        while more_lines:
            dbg_print("evaluating points")            
            values = net[:1 + h*2](points.to(torch.float32)).to(torch.float16)
            layer_width = values.shape[1]


            dbg_print("calculating intersections of")
            dbg_print("poly_idxs {}".format( poly_idxs))
            intersection_counts = torch.zeros(len(poly_idxs), dtype=torch.int16)
            intersect_counter(poly_idxs, values, intersection_counts, layer_width)

            if max(intersection_counts) > BATCH_SIZE:
                intersection_counts[intersection_counts>BATCH_SIZE] = BATCH_SIZE
                dbg_print(f"batchsize exceeded, truncating intersection_counts to {BATCH_SIZE}")
            else:
                more_lines = False # we are done after this

            # TODO maybe find intersections should stop after batchsize is reached
            if DEBUG:
                total_intersections = torch.sum(intersection_counts)
                dbg_print(f"total intersections: {total_intersections}")


            dbg_print("balancing blocks")
            bin_edge_offsets = _balance_blocks(poly_idxs, intersection_counts) # reorganize blocks such that threads with similar workloads are grouped together
            first_processed_poly_idx = bin_edge_offsets[0] # these are not cut, we skip them
            intersection_counts = intersection_counts[first_processed_poly_idx:] # remove the non-cut poly's
            

            dbg_print("cutting polygone")                 
            points, poly_idxs = cutting_kernel( points, 
                            values, 
                            poly_idxs,
                            intersection_counts,
                            bin_edge_offsets,
                            layer_width)     


    torch.set_grad_enabled(True)
    return points.cpu().numpy(), poly_idxs.cpu().numpy()
    

#draws the corners and edges of a polygon
def draw_polygon(points,poly,ax):
    start = _get_start(poly)
    length = _get_len(poly)
    for i in range(length):
        p1 = points[start + i]
        p2 = points[start + (i+1)%length]
        ax.plot([p1[0],p2[0]],[p1[1],p2[1]], color='black')


if __name__ == "__main__":

    try:
        if sys.argv[1] == "--silent":
            silent = True
            plt.show = lambda: None
    except:
        pass

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    for i in range(100):
        torch.manual_seed(i)
        net = torch.nn.Sequential(
            torch.nn.Linear(2, 2),
            torch.nn.ReLU(),
            torch.nn.Linear(2, 8),
            torch.nn.ReLU(),
            torch.nn.Linear(8, 1)
        ).to(device)

        w = net[0].weight
        b = net[0].bias

        with torch.no_grad():
            w[0] = torch.tensor([[1.0, 0.0]])
            w[1] = torch.tensor([[0.0, 1.0]])
            b[...] = torch.tensor([-0.5, -0.5])
        
            x = np.linspace(0, 1, 100)
            y = np.linspace(0, 1, 100)
            X, Y = np.meshgrid(x, y)
            Z = np.zeros_like(X)

            for i in range(100):
                for j in range(100):
                    Z[i, j] = (net[:2](torch.tensor([[X[i, j], Y[i, j]]], dtype=torch.float32).to(device)).cpu().numpy()>0).sum()\
                            + (net[:4](torch.tensor([[X[i, j], Y[i, j]]], dtype=torch.float32).to(device)).cpu().numpy()>0).sum()

            plt.contourf(X, Y, Z, levels=100)
            plt.show()
        
        points, poly_idxs = generate_polys(net, 0, 1, 0, 1)

        fig,ax = plt.subplots()
        for poly in poly_idxs:
            draw_polygon(points, poly, ax)
        plt.show()     
