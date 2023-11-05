import ctypes
from ctypes import c_float, c_int32
import numpy as np
from neuralNet import Net
from matplotlib import pyplot as plt

net = Net(3,3)

# Load the shared library (replace 'my_c_library' with your actual library name)
my_library = ctypes.CDLL('./test.cpython-311-x86_64-linux-gnu.so')

# Create a list of sample 3D NumPy arrays and their shapes
arrays = [p.detach().contiguous().numpy() for p in net.parameters()]

# Convert the shapes to a flat list
shapes_c = [arr.reshape(arr.shape[0],-1).ctypes.shape_as(c_int32) for arr in arrays]

# Convert the array data to pointers
buffer_list = [arr.ctypes.data_as(ctypes.POINTER(c_float)) for arr in arrays]

# Convert the lists to C-compatible data types
num_arrays = len(arrays)
shapes_ptr = (ctypes.POINTER(c_int32) * num_arrays)(*shapes_c)
buffers_ptr = (ctypes.POINTER(c_float) * num_arrays)(*buffer_list)

def generateLines():
    num_lines = ctypes.c_int()
    
    num_lines = my_library.generate_lines(num_arrays, shapes_ptr, buffers_ptr, c_float(-10), c_float(10), c_float(-10), c_float(10))
    if num_lines < 0:
        raise Exception("Error generating lines")
    print(f"generated {num_lines} lines.")
    arr = np.empty((num_lines, 2, 2), dtype=np.float32)
    my_library.populateLineArray(arr.ctypes.data_as(ctypes.POINTER(c_float)))
    return arr

arr = generateLines()

for line in arr:
    plt.plot(line[0,:], line[1,:])
plt.show()