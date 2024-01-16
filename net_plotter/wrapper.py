import ctypes
from ctypes import c_double, c_int32
import numpy as np
import os
import torch

# Load the shared library
lib_name = 'test.cpython-311-x86_64-linux-gnu.so'
lib_path = os.path.join(os.path.dirname(__file__), lib_name)
my_library = ctypes.CDLL(lib_path)

# Compute the Polygones for the given network
def _computePolys(net, x_min=-10, x_max=10, y_min=-10, y_max=10):
    for l in net.children():
        if not isinstance(l, torch.nn.Linear) and not isinstance(l, torch.nn.ReLU):
            if isinstance(l, torch.nn.Sequential):
                for l2 in l.children():
                    if not isinstance(l2, torch.nn.Linear) and not isinstance(l2, torch.nn.ReLU):
                        print('\033[93m' + f"Warning: The model has a maybe unsupported structure. The child module {l2} may be incorrectly handled by the plotter." + '\033[0m')
            else:
                print('\033[93m' + f"Warning: The model has a maybe unsupported structure. The child module {l} may be incorrectly handled by the plotter." + '\033[0m')
    # Convert net parameters to ctypes
    arrays = [p.detach().contiguous().numpy().astype(np.float64) for p in net.parameters()]
    shapes_c = [arr.reshape(arr.shape[0], -1).ctypes.shape_as(c_int32) for arr in arrays]
    buffer_list = [arr.ctypes.data_as(ctypes.POINTER(c_double)) for arr in arrays]

    # Convert lists to C-compatible data types
    num_arrays = len(arrays)
    shapes_ptr = (ctypes.POINTER(c_int32) * num_arrays)(*shapes_c)
    buffers_ptr = (ctypes.POINTER(c_double) * num_arrays)(*buffer_list)

    # Call the C++ function        
    err = not my_library.generate_polys(num_arrays, shapes_ptr, buffers_ptr, c_double(x_min), c_double(x_max), c_double(y_min), c_double(y_max))

    if err:
        raise Exception("Error generating lines")

# returns the generated lines as a numpy array and the layers the line corresponds to as a numpy array
def getLines(net, call_computePolys = True):
    if call_computePolys:
        _computePolys(net)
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

def getPolys(net, call_computePolys = True):
    if call_computePolys:
        _computePolys(net)
    num_polys = my_library.getPolyCount()
    # Retrieve the line array from the C++ library
    polySizes = np.empty((num_polys), dtype=np.int32)
    my_library.populatePolySizes(polySizes.ctypes.data_as(ctypes.POINTER(c_int32)))
    polys = []
    for i in range(num_polys):
        polys.append(np.empty((polySizes[i], 2), dtype=np.float64))
        my_library.populatePolyArray(polys[-1].ctypes.data_as(ctypes.POINTER(c_double)), i)
    return polys
    