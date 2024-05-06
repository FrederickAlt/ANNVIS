import ctypes
from ctypes import c_double, c_int32
import numpy as np
import os
import torch
from .cuda_wrapper import generate_polys as _generate_polys_cuda, poly_idxs_to_lines as _poly_to_lines_cuda, poly_idxs_to_polys as _poly_idxs_to_polys

# Load the shared library
lib_name = 'level_finder.so'
lib_path = os.path.join(os.path.dirname(__file__), lib_name)
my_library_nopb = ctypes.CDLL(lib_path)

lib_name = 'level_finder_pb.so'
lib_path = os.path.join(os.path.dirname(__file__), lib_name)
my_library_pb = ctypes.CDLL(lib_path)

def _count_parameters(model):
    total_params = 0
    for param in model.parameters():
        # Multiply all dimensions of the parameter
        total_params += param.numel()
    return total_params


def _extract_params(net):
    """
    This function extracts the parameters for the c backend from the given network. It incorporates the statistics of the batchnorm layers into the linear layers.
    """
    params = []
    for i in range(len(net)):  # Iterate through all layers
        if not isinstance(net[i], torch.nn.Linear) and not isinstance(net[i], torch.nn.ReLU) and not isinstance(net[i], torch.nn.BatchNorm1d):
            if isinstance(net[i], torch.nn.Sequential) or isinstance(net[i], torch.nn.ModuleList):
                local_params = _extract_params(net[i])
                params.extend(local_params)
            else:
                print('\033[93m' + f"Warning: The model has a maybe unsupported structure. The child module {net[i]} may be incorrectly handled by the plotter." + '\033[0m')
        
        if isinstance(net[i], torch.nn.BatchNorm1d):
            # Ensure the current index is valid for a preceding layer and that layer is Linear
            assert i - 1 >= 0 and isinstance(net[i - 1], torch.nn.Linear), f"BatchNorm at position {i} is not preceded by a Linear layer"
            assert net[i - 1].bias is None, f"Linear layer before BatchNorm at position {i} has a bias"

            # Fetch linear and BN layers
            linear_layer = net[i - 1]
            bn_layer = net[i]
            
            w = linear_layer.weight.data            
            
            # BatchNorm parameters
            bn_mean = bn_layer.running_mean
            bn_var_sqrt = torch.sqrt(bn_layer.running_var + bn_layer.eps)
            bn_gamma = bn_layer.weight.data
            bn_beta = bn_layer.bias.data
            
            # Update the weights and biases
            w = w * (bn_gamma / bn_var_sqrt).unsqueeze(-1)
            b = (bn_beta - bn_mean / bn_var_sqrt * bn_gamma)

            # Add the updated parameters to the list
            params.append(w)
            params.append(b)
        
        if isinstance(net[i], torch.nn.Linear) and (i + 1 >= len(net) or not isinstance(net[i + 1], torch.nn.BatchNorm1d)):
            w = net[i].weight.data
            if net[i].bias is not None:
                b = net[i].bias.data
            else:
                b = torch.zeros(w.shape[0])                
            params.append(w)
            params.append(b)
    
    return params

# Compute the Polygones for the given network
def _computePolys(net, x_min=-10, x_max=10, y_min=-10, y_max=10, progress_bar=False):
    global my_library
    assert net[0].in_features == 2, f"First layer has {net[0].in_features} input features, but 2 are expected. You can use linear_space_from_samples() or generate_random_linear_space combined with project_to_2d() to project the network input to 2D."
    if _count_parameters(net) > 5000:
        print(Warning("The network has more than 5000 parameters. This may take a long time to compute."))
        if not progress_bar:
            print(Warning("You may use the progress_bar=True parameter to display the progress."))
    # Convert net parameters to ctypes
    arrays = [p.detach().contiguous().numpy().astype(np.float64) for p in _extract_params(net)]
    shapes_c = [arr.reshape(arr.shape[0], -1).ctypes.shape_as(c_int32) for arr in arrays]
    buffer_list = [arr.ctypes.data_as(ctypes.POINTER(c_double)) for arr in arrays]

    # Convert lists to C-compatible data types
    num_arrays = len(arrays)
    shapes_ptr = (ctypes.POINTER(c_int32) * num_arrays)(*shapes_c)
    buffers_ptr = (ctypes.POINTER(c_double) * num_arrays)(*buffer_list)

    my_library = my_library_pb if progress_bar else my_library_nopb
    err = my_library.generate_polys(num_arrays, shapes_ptr, buffers_ptr, c_double(x_min), c_double(x_max), c_double(y_min), c_double(y_max))

    if err:
        raise Exception("Error generating lines")


# returns the generated lines as a numpy array and the layers the line corresponds to as a numpy array
def getLines(net,x_min, x_max, y_min, y_max):
    device = next(net.parameters()).device
    if torch.cuda.is_available():
        net.to('cuda')
        points, poly_idxs =_generate_polys_cuda(net, x_min, x_max, y_min, y_max)
        lines = _poly_to_lines_cuda(points, poly_idxs)
    else:
        net.to('cpu')
        _computePolys(net, x_min, x_max, y_min, y_max)
        num_polys = my_library.getPolyCount()
        # Retrieve the line array from the C++ library
        polySizes = np.empty((num_polys), dtype=np.int32)
        my_library.populatePolySizes(polySizes.ctypes.data_as(ctypes.POINTER(c_int32)))
        polys = []
        layer_labels = []
        for i in range(num_polys):
            polys.append(np.empty((polySizes[i], 2), dtype=np.float64))
            layer_labels_buf = np.empty((polySizes[i]), dtype=np.int32)
            my_library.populatePolyArrayWithLabels(polys[-1].ctypes.data_as(ctypes.POINTER(c_double)), layer_labels_buf.ctypes.data_as(ctypes.POINTER(c_int32)), i)
            for label in layer_labels_buf:
                layer_labels.append(label)
        
        lines = []
        for poly in polys:
            # Adding line segments for each edge in the polygon
            for i in range(len(poly)):
                p1 = poly[i]
                p2 = poly[(i + 1) % len(poly)]  # Ensures the last point connects back to the first
                lines.append((p1, p2))

    net.to(device)
    return lines


def getLinesWithLabels(net, x_min, x_max, y_min, y_max):
    if torch.cuda.is_available():
        print(Warning("CUDA is available not supported yet with labeled lines."))
    _computePolys(net, x_min, x_max, y_min, y_max)
    num_polys = my_library.getPolyCount()
    # Retrieve the line array from the C++ library
    polySizes = np.empty((num_polys), dtype=np.int32)
    my_library.populatePolySizes(polySizes.ctypes.data_as(ctypes.POINTER(c_int32)))
    polys = []
    layer_labels = []
    for i in range(num_polys):
        polys.append(np.empty((polySizes[i], 2), dtype=np.float64))
        layer_labels_buf = np.empty((polySizes[i]), dtype=np.int32)
        my_library.populatePolyArrayWithLabels(polys[-1].ctypes.data_as(ctypes.POINTER(c_double)), layer_labels_buf.ctypes.data_as(ctypes.POINTER(c_int32)), i)
        for label in layer_labels_buf:
            layer_labels.append(label)
        
    lines = []
    for poly in polys:
        # Adding line segments for each edge in the polygon
        for i in range(len(poly)):
            p1 = poly[i]
            p2 = poly[(i + 1) % len(poly)]  # Ensures the last point connects back to the first
            lines.append((p1, p2))
    return lines,layer_labels


def getPolys(net, x_min=-10, x_max=10, y_min=-10, y_max=10):
    device = next(net.parameters()).device
    if torch.cuda.is_available():
        net.to('cuda')
        points, poly_idxs =_generate_polys_cuda(net, x_min, x_max, y_min, y_max)
        polys = _poly_idxs_to_polys(points, poly_idxs)
    else:
        net.to('cpu')
        _computePolys(net, x_min, x_max, y_min, y_max)
        num_polys = my_library.getPolyCount()
        # Retrieve the line array from the C++ library
        polySizes = np.empty((num_polys), dtype=np.int32)
        my_library.populatePolySizes(polySizes.ctypes.data_as(ctypes.POINTER(c_int32)))
        polys = []
        for i in range(num_polys):
            polys.append(np.empty((polySizes[i], 2), dtype=np.float64))
            my_library.populatePolyArray(polys[-1].ctypes.data_as(ctypes.POINTER(c_double)), i)
            polys[-1] = polys[-1].tolist()
    net.to(device)
    return polys