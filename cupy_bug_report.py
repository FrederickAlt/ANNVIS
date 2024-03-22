import cupy as cp

print(f"running cuda version {cp.cuda.get_local_runtime_version()} and cupy version {cp.__version__}.")


try:
    a = cp.ones(2,dtype=cp.float64)
    print("summing up a cupy float64 array")
    a.sum()
    print("worked!")
except:
    print("crashed.")

try:
    a = cp.ones(2,dtype=cp.float32)
    print("summing up a cupy float32 array")
    a.sum()
    print("worked!")
except:
    print("crashed.")

try:
    a = cp.ones(2,dtype=cp.float16)
    print("summing up a cupy float16 array")
    a.sum()
    print(f"worked!")
except:
    print("crashed")

try:
    a = cp.ones(2,dtype=cp.float16)
    print("summing up a cupy float16 array")
    a.sum()
    print(f"worked!")
except:
    print("crashed")

try:
    a = cp.ones(2,dtype=cp.int64)
    print("summing up a cupy int64 array")
    a.sum()
    print("worked.")
except:
    print("crashed.")

try:
    a = cp.ones(2,dtype=cp.int32)
    print("summing up a cupy int32 array")
    a.sum()
    print("worked.")
except:
    print("crashed.")

try:
    a = cp.ones(2,dtype=cp.int16)
    print("summing up a cupy int16 array")
    a.sum()
    print(f"worked!")
except:
    print("crashed")