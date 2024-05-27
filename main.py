#!/usr/bin/env python
from matplotlib import pyplot as plt
import torch
import ctypes
import numpy as np
import time
from copy import deepcopy
import matplotlib


BATCH_SIZE = 20
DEBUG = False
COUNTER_BLOCKSIZE = 256
CUTTER_BLOCKSIZE = 128
CUTTING_LINES_BINS = 12
POINTS_SPARE_MEMORY = 1 #multiples of worst case memory usage for points thats allocated for spare. Results in less copying


dll = ctypes.CDLL("./intersect_count.so")
c_intersect_counter = dll.calc_poly_intersection_count
c_intersect_counter_vect = dll.calc_poly_intersection_count_vect

def intersect_counter(poly_idxs, points, values, intersection_counts, layer_width, lastLine):
    poly_count = len(poly_idxs)
    poly_idxs = ctypes.c_void_p(poly_idxs.data_ptr())
    values = ctypes.c_void_p(values.data_ptr())
    intersection_counts_ptr = ctypes.c_void_p(intersection_counts.data_ptr())
    points = ctypes.c_void_p(points.data_ptr())
    return c_intersect_counter_vect(poly_idxs, values, intersection_counts_ptr, layer_width, poly_count, COUNTER_BLOCKSIZE, BATCH_SIZE, lastLine)

cutting_dll = ctypes.CDLL("./poly_cutter.so")
c_cutting_kernel = cutting_dll.cut_polys


# intersection count starts at first cut poly
# new_poly_offsets is always 0 in the first (0 offset for the first), then one upper bound for each poly
#
def cutting_kernel(points, values, poly_idxs, intersection_counts, bin_edge_offsets, layer_width, last_line):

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
    t = time.time()
    last_line = c_cutting_kernel(d_new_points, d_values, d_new_point_offsets, d_new_poly_idxs, d_new_poly_offsets, 
                     zero_poly_start,process_poly_count, bin_count, layer_width, CUTTER_BLOCKSIZE, BATCH_SIZE, last_line)

    dbg_print("cutting took: ", time.time()-t)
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

# bins poly_idx such that the intersection counts are balanced. Returns the bin_edge_idx's. Expects result to be at least the size of poly_idxs
def _balance_blocks(poly_idxs, intersection_counts):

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
    torch.set_default_device(device)
    
    dbg_print(f"using {device}.")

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
            points, poly_idxs,last_line = cutting_kernel( points, 
                            values, 
                            poly_idxs,
                            intersection_counts,
                            bin_edge_offsets,
                            layer_width,
                            last_line)     
            
            dbg_print(f"last_line={last_line}")
            
            if(len(poly_idxs) == last_len):
                more_lines = False
            else:
                more_lines = True
                


    torch.set_default_device('cpu')
    return points.cpu().numpy(), poly_idxs.cpu().numpy()
    

#draws the corners and edges of a polygon
def draw_polygon(points,poly,ax):
    start = _get_start(poly)
    length = _get_len(poly)
    for i in range(length):
        p1 = points[start + i]
        p2 = points[start + (i+1)%length]
        ax.plot([p1[0],p2[0]],[p1[1],p2[1]], color='black')


def plot_polys(points, poly_idxs,ax):
    lines = []
    for poly in poly_idxs:
        start = _get_start(poly)
        length = _get_len(poly)
        for i in range(length):
            p1 = points[start + i]
            p2 = points[start + (i+1)%length]
            lines.append([p1,p2])
    lc = matplotlib.collections.LineCollection(lines, color='black')
    ax.add_collection(lc)
    ax.autoscale()
    ax.margins(0.1)
    



def tune_lr(net, epochs, optim_class):

    learningrates = np.logspace(-5, -1, 4)

    accs = []

    for lr in learningrates:
        net_copy = deepcopy(net)
        if isinstance(optim_class, torch.optim.SGD):
            optimizer = optim_class(net_copy.parameters(), lr=lr, momentum=0.9)
        else:
            optimizer = optim_class(net_copy.parameters(), lr=lr)
        for epoch in range(epochs):
            for i, (images, labels) in enumerate(train_loader):
                images = images.view(-1, 28*28).to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad()
                outputs = net_copy(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                if (i+1) % 100 == 0:
                    print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')
        
        acc = 0
        for i, (images, labels) in enumerate(test_loader):
            images = images.view(-1, 28*28).to(device)
            labels = labels.to(device)
            outputs = net_copy(images)
            acc += torch.sum(torch.argmax(outputs, dim=1) == labels).item()
        print(f"Accuracy with lr={lr}: {acc/len(test_data)}")
        accs.append(acc/len(test_data))

    best_lr = learningrates[np.argmax(accs)]
    print(f"Best lr: {best_lr}")
    return best_lr    


def plot_network(ax, x_min, x_max, y_min, y_max, net):
    X = np.linspace(x_min, x_max, 100)
    Y = np.linspace(y_min, y_max, 100)
    X, Y = np.meshgrid(X, Y)
    XY = np.stack((X,Y), axis=2).reshape(-1,2)
    XY = torch.tensor(XY, dtype=torch.float32).to(device)
    with torch.autocast(device_type="cuda"):
        Z = net(XY).cpu().detach().numpy()
    Z = np.argmax(Z, axis=1).reshape(100,100)
    ax.contourf(X, Y, Z, alpha=0.5)
    

if __name__ == "__main__":
    silent = False
    #import matplotlib.pyplot as plt
    # try:
    #     if sys.argv[1] == "--silent":
    #         silent = True
    #         plt.show = lambda: None            
    # except:
    #     pass

    # torch.manual_seed(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # net = torch.nn.Sequential(
    #     torch.nn.Linear(2, 20),        
    #     torch.nn.ReLU(),
    #     torch.nn.Linear(20, 20),        
    #     torch.nn.ReLU(),
    #     torch.nn.Linear(20, 10)
    # ).to(device)

    # points, poly_idxs = generate_polys(net, -10,10,-10,10)

    # print(len(poly_idxs))

    # with torch.no_grad():    
    #     x = np.linspace(-10, 10, 1000)
    #     y = np.linspace(-10, 10, 1000)
    #     X, Y = np.meshgrid(x, y)
    #     Z = np.zeros_like(X)

    #     input_tensor = torch.tensor(np.stack((X.ravel(), Y.ravel()), axis=1), dtype=torch.float32).to(device)

    #     # Process the input in batches through the network slices
    #     results_2 = net[:2](input_tensor).cpu().numpy() > 0
    #     results_4 = net[:4](input_tensor).cpu().numpy() > 0

    #     # Sum the true values in each row for both results (axis=1 sums across columns)
    #     sums_2 = results_2.sum(axis=1)
    #     sums_4 = results_4.sum(axis=1)

    #     # Combine the sums and reshape back to the original shape (1000, 1000)
    #     Z = (sums_2 + sums_4).reshape(1000, 1000)
        
    #     plt.contourf(X, Y, Z, levels=100, cmap='jet')
    #     plt.colorbar()

    # ax = plt.gca()
    # plot_polys(points, poly_idxs,ax=ax)

    # plt.figure()
    # with torch.no_grad():
    #     x = np.linspace(-10, 10, 1000)
    #     y = np.linspace(-10, 10, 1000)
    #     X, Y = np.meshgrid(x, y)
    #     XY = np.stack((X,Y), axis=2).reshape(-1,2)
    #     XY = torch.tensor(XY, dtype=torch.float32).to(device)
    #     Z = net(XY).sum(dim=1).cpu().detach().numpy()
    #     Z = Z.reshape(1000,1000)
    #     plt.contourf(X, Y, Z, levels=100, cmap='jet')
    #     plt.colorbar()

    # plt.show()

    from torch import nn

    class embedding_layer(torch.nn.Module):
        def __init__(self, conv, mean, directions):
            super().__init__()
            self.conv = conv
            self.mean = mean
            self.directions = directions                    

        def forward(self, x):
            out_shape = (x.shape[0],1, *self.mean.shape)
            embedded_vect = x.view(x.shape[0],-1)@self.directions.view(2,-1) 
            return self.conv(embedded_vect.view(out_shape )+ self.mean.unsqueeze(0))




    state = torch.load("conv.model")
    mean = state["mean"].to(torch.float32)
    directions = state["directions"].to(torch.float32)
    
    net = nn.Sequential(
    embedding_layer(
    nn.Conv2d(1, 4, kernel_size=3, stride=2, padding=1),
    mean,
    directions
    ),
    nn.ReLU(),
    nn.Conv2d(4, 4*2, kernel_size=3, stride=2, padding=1),
    nn.ReLU(),
    nn.Flatten(),
    nn.Linear(8*7*7, 10),
    nn.Softmax(dim=1)
    ).to(device)

    del state['mean']
    del state['directions']

    net.load_state_dict(state)
    net.float()
    points, poly_idxs = generate_polys(net, -3,3,-3,3)

    print(len(poly_idxs))

    with torch.no_grad():    
        x = np.linspace(-3, 3, 500)
        y = np.linspace(-3, 3, 500)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)

        input_tensor = torch.tensor(np.stack((X.ravel(), Y.ravel()), axis=1), dtype=torch.float32).to(device)

        # Process the input in batches through the network slices
        results_2 = net[:2](input_tensor).cpu().numpy() > 0
        results_4 = net[:4](input_tensor).cpu().numpy() > 0

        # Sum the true values in each row for both results (axis=1 sums across columns)
        sums_2 = results_2.reshape(results_2.shape[0], -1).sum(axis=1)
        sums_4 = results_4.reshape(results_4.shape[0], -1).sum(axis=1)

        # Combine the sums and reshape back to the original shape (1000, 1000)
        Z = (sums_2 + sums_4).reshape(500, 500)
        
        plt.contourf(X, Y, Z, levels=100, cmap='jet')
        plt.colorbar()

    ax = plt.gca()
    plot_polys(points, poly_idxs,ax=ax)

    plt.figure()
    points, poly_idxs = generate_polys(net, -10,10,-10,10)

    print(len(poly_idxs))

    with torch.no_grad():    
        x = np.linspace(-10, 10, 500)
        y = np.linspace(-10, 10, 500)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)

        input_tensor = torch.tensor(np.stack((X.ravel(), Y.ravel()), axis=1), dtype=torch.float32).to(device)

        # Process the input in batches through the network slices
        results_2 = net[:2](input_tensor).cpu().numpy() > 0
        results_4 = net[:4](input_tensor).cpu().numpy() > 0

        # Sum the true values in each row for both results (axis=1 sums across columns)
        sums_2 = results_2.reshape(results_2.shape[0], -1).sum(axis=1)
        sums_4 = results_4.reshape(results_4.shape[0], -1).sum(axis=1)

        # Combine the sums and reshape back to the original shape (1000, 1000)
        Z = (sums_2 + sums_4).reshape(500, 500)
        
        plt.contourf(X, Y, Z, levels=100, cmap='jet')

    ax = plt.gca()
    plot_polys(points, poly_idxs,ax=ax)
    plt.show()    
