import torch
import ctypes

#FORCES UNIFED MEMORY PAGE MIGRATIONS TO TEST NVIDIA_FAULTS IN PROBE CAPTURES

#ctypes lets python call c Fucntions directly, torch is PyTorch librayr 
# GPU access

#initlizaes the CUDA context. Creates connection between process and the GPU.
torch.cuda.init() 
# Force unified memory allocation (triggers nvidia_fault)
print("Allocating with unified memory...")

#Using cudaMallocManged via ctypes directly
#avoids Pytorhc's memory managment(cahching allocator) to ennsure we see faults
cudart = ctypes.CDLL('libcudart.so')

size = 2 * 1024 * 1024 * 1024  # 2GB
ptr = ctypes.c_void_p()

#allocates 512 MB of unified memory. The '1' flag means cudaMemAttachGlobal which allows the memory to be accessed by all threads and devices.
# Key for triggers nvida_mmap events in probe captures.
result = cudart.cudaMallocManaged(ctypes.byref(ptr), size, 1)
print(f"cudaMallocManged result: {result}, (0 = success)")

# Access from CPU side. Forces GPU pages to migratem triggering faults
print("Accessing unified memory from CPU...")
arr = (ctypes.c_float * (size // 4)).from_address(ptr.value)
#Loop delieberately accesses every 4MB to trigger page faults as the GPU pages migrate back to CPU on access. This should cause nvidia_fault events to appear in the probe captures.
for i in range(0, len(arr), 1024 * 1024):
    arr[i] = float(i)  # Access every 4MB to trigger page faults
print("CPU acesses done, faults should be visible in probe")

# Access from GPU side. Triggers more faults as pages migrate back to GPU
print("Laucnhing GPU kernel to trigger faults...")
import subprocess
subprocess.run(['python3', '-c', '''
    import torch, cytpes
    print("GPU touching unified memory...")'''])

cudart.cudaFree(ptr)
print("done")