

import ctypes
from ctypes import c_double, c_int32
import numpy as np
from matplotlib import pyplot as plt
from torch import nn
from matplotlib import pyplot as plt

net = nn.Sequential(
        nn.Linear(2, 80),
        nn.ReLU(),
        nn.Linear(80, 120),
        nn.ReLU(),
        nn.Linear(120, 120),
        nn.ReLU(),
        nn.Linear(120, 120),
        nn.ReLU(),
        nn.Linear(120, 2),
        nn.ReLU()
    )
class substractWrapper(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.substract = nn.Linear(2,1,bias=True)
        self.substract.weight.requires_grad=False
        self.substract.weight[0][0] = 1
        self.substract.weight[0][1] = -1
        self.substract.bias.requires_grad=False
        self.substract.bias[0] = 0

    def forward(self, x):
        return self.substract(self.net(x))

net = substractWrapper(net)

# Load the shared library (replace 'my_c_library' with your actual library name)
my_library = ctypes.CDLL('./test.cpython-311-x86_64-linux-gnu.so')

# Create a list of sample 3D NumPy arrays and their shapes
arrays = [p.detach().contiguous().numpy().astype(np.float64) for p in net.parameters()]

# Convert the layer widths
shapes_c = [next(net.children()).in_features] + [layer.out_features.astype(c_int32) for layer in net.children() if isinstance(layer, nn.Linear)]

# Convert the array data to pointers
buffer_list = [arr.ctypes.data_as(ctypes.POINTER(c_double)) for arr in arrays]

# Convert the lists to C-compatible data types
num_arrays = len(arrays)
shapes_ptr = (ctypes.POINTER(c_int32) * num_arrays)(*shapes_c)
buffers_ptr = (ctypes.POINTER(c_double) * num_arrays)(*buffer_list)

def generateLines():
    num_lines = ctypes.c_int()
    
    err = my_library.generate_polys(num_arrays, shapes_ptr, buffers_ptr, c_double(-10), c_double(10), c_double(-10), c_double(10))
    if err:
        raise Exception("Error generating lines")
    num_lines = my_library.getLineCount()
    print(f"generated {num_lines} lines.")
    arr = np.empty((num_lines, 2, 2), dtype=np.float64)
    my_library.populateLineArray(arr.ctypes.data_as(ctypes.POINTER(c_double)))
    return arr.astype(np.float32)

arr = generateLines()

# for line in arr:
#     plt.plot(line[:,0], line[:,1])
# plt.show()
