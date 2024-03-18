import torch
import numpy as np
from numba import cuda, float32


DEBUG = 1
MAX_POLY_CORNERS = 32
BATCH_SIZE = 32
BLOCKSIZE = 128
EPSILON = 1e-4


def dbg_print(msg):
    if DEBUG:
        print(msg)


@cuda.jit(device=True)
def evaluates_to_zero(poly, poly_len, values):
    min = poly[0]
    max = poly[0]
    for i in range(1,poly_len):
        if values[poly[i]] < min:
            min = values[poly[i]]
        if values[poly[i]] > max:
            max = values[poly[i]]

    return min < -EPSILON and max > EPSILON

# strategy:
# every thread gets a polygone
# every thread populates the lines_buffer until full or finished
# based on that computes a line for a candidate neurons. Increases line buffer idx
# cuts all polygones based on the lines_buffer
# saves the new polygones in a temp buffer
# repeat for every polygone untill buffer empty
# if buffer empty, swap out the polygone buffer to global memory
# refill buffer
# load new poly
# repeat
#
# batchsize = how many lines to compute at once
@cuda.autojit
def cut_polygones(points, poly_idxs, values, poly_idxs_end, batchsize):
    tx = cuda.threadIdx.x
    bw = cuda.blockDim.x
    bx = cuda.blockIdx.x
        
    poly_idx = bx * bw + tx
    line_idx = 0
        
    poly_len = poly_idxs[poly_idx][0]
    
    
    #load poly's into shared memory
    for i in range(MAX_POLY_CORNERS):
        pass        

    #save poly's in shared_memory
    #write to "swap" if needed
    
    pass

@cuda.autojit
def compute_intersecting_lines(poly_idxs, values_gpu, lines_gpu):
    pass

def get_widest_layer(net):
    widest_layer = 0
    for layer in net:
        if isinstance(layer, torch.nn.Linear):
            widest_layer = max(widest_layer, layer.weight.shape[1])
    return widest_layer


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
    points = cuda.to_device(np.array([[x_min,y_min], [x_min,y_max], [x_max,y_min], [x_max,y_max]], dtype=np.float32)) #global array of all points
    poly_idxs = np.empty([1, MAX_POLY_CORNERS + 1], dtype=np.int32) #the global poly_idx array. It will contain the points of the polygone in circular order
                                                                    #contains: poly_idxs[i] = (len
    poly_idxs[0] = [4, 0, 1, 2, 3]    # the initial polygone
    values = None #the evaluation of the points_gpu, updated at each layer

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
        input_tensor = torch.from_dlpack(points.toDlpack())
        values_gpu = net.partial_forwad(input_tensor, h)
        values_gpu = cuda.as_cuda_array(values_gpu)      
    
        dbg_print("cutting polygone")
        cut_polygones(points, poly_idxs, values_gpu, poly_idxs_end)

        # TODO: remove old poly's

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