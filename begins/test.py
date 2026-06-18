import ctypes
import torch
torch.cuda.init()
cudart = ctypes.CDLL('/usr/local/cuda/lib64/libcudart.so')
size = 512 * 1024 * 1024
ptr = ctypes.c_void_p()
cudart.cudaMallocManaged(ctypes.byref(ptr), size, 1)
arr = (ctypes.c_float * (size // 4)).from_address(ptr.value)
for i in range(0, len(arr), 256*1024):
    arr[i] = float(i)
cudart.cudaFree(ptr)
print("done")
