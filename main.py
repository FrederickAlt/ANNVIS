import torch
import numpy as np
from numba import cuda, float32


DEBUG = 1
MAX_POLY_CORNERS = 64


def dbg_print(msg):
    if DEBUG:
        print(msg)

# single block 
@cuda.autojit
def cut_polygones(points_gpu, poly_idxs, values_gpu, lines_gpu):
    tx = cuda.threadIdx.x
    bw = cuda.blockDim.x
    bx = cuda.blockIdx.x  

    poly_idx = bx * bw + tx

    cur_poly = cuda.shared.array(shape=(bw,MAX_POLY_CORNERS, 2), dtype=float32)
    
    
    #load poly's into shared memory
    for i in range(MAX_POLY_CORNERS):
        if(tx < poly_idxs[]):
            cur_poly[tx][i] = points_gpu[poly_idxs[tx]]
        cuda.syncthreads()
    



    #save poly's in shared_memory
    #write to "swap" if needed
    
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
    #TODO: edge_layer_correspondence = np.array([0,0,0,0], dtype=cp.int32) #encode to which layer the edge belongs that is begining at the point with the same index to the next point.
    points_gpu = cuda.to_device(np.array([[x_min,y_min], [x_min,y_max], [x_max,y_min], [x_max,y_max]], dtype=np.float32)) #global array of all points
    poly_idxs = np.empty([1, MAX_POLY_CORNERS + 1], dtype=np.int32) #the global poly_idx array. It will contain the points of the polygone in circular order
                                                                    #contains: poly_idxs[i] = (len
    poly_idxs[0] = [4, 0, 1, 2, 3]    # the initial polygone
    values_gpu = None #the evaluation of the points_gpu, updated at each layer
    lines_gpu = None #the lines of the affine layers, updated at each layer

    #Ending indices
    poly_idxs_end = poly_idxs.shape[0]
    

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
        values_gpu = cuda.as_cuda_array(values_gpu)
        #TODO: lines_gpu

        # here we can do some filtering of neurons based on weither they are all dead or all alive
        #TODO
    
        dbg_print("constructing lines")

        cut_polygones(points_gpu, poly_idxs, values_gpu, lines_gpu, poly_idxs_end)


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