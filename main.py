import torch
import cupy as cp
import numpy as np
from numba import cuda


DEBUG = 1


def dbg_print(msg):
    if DEBUG:
        print(msg)

# single block 
@cuda.autojit
def cut_polygones(points_gpu, poly_idxs, edge_layer_correspondence, values_gpu, idxs_to_remove):
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    bx = cuda.blockIdx.x
    by = cuda.blockIdx.y
    bw = cuda.blockDim.x
    bh = cuda.blockDim.y
    pass
    

def generate_polys(net, x_min, x_max, y_min, y_max):

    # try to use cuda
    device = "cpu"
    if torch.cuda.is_available() and cp.cuda.is_available():
        print("CUDA is available! Training on GPU.")
        device = "cuda"
    net.to(device)
    torch.set_grad_enabled(False) # not needed


    # gpu data structures
    edge_layer_correspondence = cp.array([0,0,0,0], dtype=cp.int32) #encode to which layer the edge belongs that is begining at the point with the same index to the next point.
    poly_idxs = cp.array([0,1,2,3], dtype=cp.int32) #the global poly_idx array. It will contain the points of the polygone in circular order
    points_gpu = cp.array([[x_min,y_min], [x_min,y_max], [x_max,y_min], [x_max,y_max]], dtype=cp.float32) #global array of all points
    values_gpu = None #the evaluation of the points_gpu, updated at each layer
    idxs_to_remove = None #this will be the same size as points_gpu
    

    # helper variables
    hidden_layer_count = len([1 for layer in net if isinstance(layer, torch.nn.Linear)]) - 1

    
    # print_header
    # TODO

    
    # generate polys
    for h in range(hidden_layer_count):
        dbg_print(f"---------------------starting with layer {h}----------------------")
        dbg_print("evaluating points")
        input_tensor = torch.from_dlpack(points_gpu.toDlpack())
        values_gpu = net.partial_forwad(input_tensor, h)
        values_gpu = cp.from_dlpack(values_gpu)

        # here we can do some filtering of neurons based on weither they are all dead or all alive
        #TODO
    
        dbg_print("constructing lines")

        cut_polygones(points_gpu, poly_idxs, edge_layer_correspondence, values_gpu, idxs_to_remove)


    #     for(int row=0; row < shapes[(h-1)*2][0]; row++) {
    #         size_t initial_size = polygones.size();

    #         for(size_t i = 0; i < initial_size; i++){
    #             if(evaluates_to_zero(&polygones[i],row)){
    #                 //cut these polygones, update new intersection points value
    #                 cut_polygone(&polygones[i], row,h);
    #             }
    #         }
    #     }
    #     if(h < hidden_layers){            
    #         update_affine_linears(shapes, buffers,h);
    #     }
    # }
    torch.set_grad_enabled(True)