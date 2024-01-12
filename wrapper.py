import ctypes
from ctypes import c_double, c_int32
import numpy as np

# Load the shared library
my_library = ctypes.CDLL('./test.cpython-311-x86_64-linux-gnu.so')

def generateLines(net):
    # Convert net parameters to ctypes
    arrays = [p.detach().contiguous().numpy().astype(np.float64) for p in net.parameters()]
    shapes_c = [arr.reshape(arr.shape[0], -1).ctypes.shape_as(c_int32) for arr in arrays]
    buffer_list = [arr.ctypes.data_as(ctypes.POINTER(c_double)) for arr in arrays]

    # Convert lists to C-compatible data types
    num_arrays = len(arrays)
    shapes_ptr = (ctypes.POINTER(c_int32) * num_arrays)(*shapes_c)
    buffers_ptr = (ctypes.POINTER(c_double) * num_arrays)(*buffer_list)

    # Call the C++ function
        
    num_lines = my_library.generate_lines(num_arrays, shapes_ptr, buffers_ptr, c_double(-10), c_double(10), c_double(-10), c_double(10))


    if num_lines < 0:
        raise Exception("Error generating lines")

    # Retrieve the line array from the C++ library
    lineArray = np.empty((num_lines, 2, 2), dtype=np.float64)
    layers = np.empty((num_lines), dtype=np.int32)
    #my_library.populateLineArray(arr.ctypes.data_as(ctypes.POINTER(c_double)))
    my_library.populateLineArrayWithLayers(lineArray.ctypes.data_as(ctypes.POINTER(c_double)), layers.ctypes.data_as(ctypes.POINTER(c_int32)))

    return lineArray.astype(np.float32),layers