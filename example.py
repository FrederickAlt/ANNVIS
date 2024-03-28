import torch
import ctypes

# Load the shared library
lib = ctypes.CDLL('./libexample.so')

# Create a PyTorch tensor
tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)

# Ensure the tensor is contiguous
tensor_contiguous = tensor.contiguous()

# Obtain the memory address of the tensor's data
address = tensor_contiguous.data_ptr()

# Call the C function
lib.print_first_element(ctypes.c_void_p(address))
