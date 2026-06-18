import torch
import time

print("=== WORKLOAD B FIXED: Memory Pressure During GPU Compute ===")

# Simulate a model that barely fits in VRAM
# Force repeated CPU-GPU transfers DURING computation
x = torch.randn(256*1024*1024, dtype=torch.float32)

print("Starting pressured compute loop...")
start = time.time()
total_power = 0

for i in range(20):
    # Move to GPU - H->D transfer every iteration (unnecessary)
    gpu_x = x.cuda()

    # Do compute on GPU
    result = (gpu_x * 2.0 + 1.0).sum()
    torch.cuda.synchronize()

    # Pull back to CPU - D->H transfer every iteration (unnecessary)
    x = gpu_x.cpu()

    print(f"Iteration {i+1}/20 done")

elapsed = time.time() - start
print(f"Total time: {elapsed:.2f}s")
print("Done - check power and mmap counts")