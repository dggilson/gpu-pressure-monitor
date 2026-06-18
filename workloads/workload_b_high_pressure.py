import ctypes
import torch
import time

print("=== WORKLOAD B: High Memory Pressure ===")
torch.cuda.init()

cudart = ctypes.CDLL('/usr/local/cuda/lib64/libcudart.so')

# Allocate unified memory - accessible by both CPU and GPU
size = 512 * 1024 * 1024
ptr = ctypes.c_void_p()
result = cudart.cudaMallocManaged(ctypes.byref(ptr), size, 1)
print(f"Allocated 512MB unified memory: {'success' if result==0 else 'failed'}")

# Repeatedly access from CPU forcing migrations
print("Starting CPU-GPU thrashing - watch monitor...")
arr = (ctypes.c_float * (size // 4)).from_address(ptr.value)

for iteration in range(5):
    # CPU access - forces pages to migrate CPU side
    print(f"Iteration {iteration+1}: CPU access...")
    for i in range(0, len(arr), 64*1024):
        arr[i] = float(i)
    time.sleep(0.5)

cudart.cudaFree(ptr)
print("Done")

#This workload spends most time waiting for CPU touching pages, lower power utilzaiton than A