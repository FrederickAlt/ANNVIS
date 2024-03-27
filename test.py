import numpy as np
import torch
import ctypes
from ctypes import *

# extract cuda_sum function pointer in the shared object cuda_sum.so
def get_cuda_sum():
    dll = ctypes.CDLL('./cuda_sum.so', mode=ctypes.RTLD_GLOBAL)
    func = dll.cuda_sum
    return func

# create __cuda_sum function with get_cuda_sum()
__cuda_sum = get_cuda_sum()

# convenient python wrapper for __cuda_sum
# it does all job with types convertation
# from python ones to C++ ones
def cuda_sum(a, b, c, size):
    a_p = ctypes.c_void_p(a.data_ptr())
    b_p = ctypes.c_void_p(b.data_ptr())
    c_p = ctypes.c_void_p(c.data_ptr())

    __cuda_sum(a_p, b_p, c_p, size)

# testing, sum of two arrays of ones and output head part of resulting array
if __name__ == '__main__':
    size=int(1024*1024)

    a = torch.randn(size,dtype=torch.float32).cuda()
    b = torch.randn(size,dtype=torch.float32).cuda()
    c = torch.zeros(size,dtype=torch.float32).cuda()

    cuda_sum(a, b, c, size)

    print (c[:10])

    print("correct answer:")

    c = a + b
    print (c[:10])
