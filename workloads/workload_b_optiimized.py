import torch
import time

print("=== WORKLOAD B OPTIMIZED: Same Work, No Pressure ===")

# Keep everything on GPU - no unnecessary transfers
x = torch.randn(256*1024*1024, dtype=torch.float32).cuda()

print("Starting clean compute loop...")
start = time.time()

for i in range(20):
    # Compute stays entirely on GPU
    x = (x * 2.0 + 1.0)
    torch.cuda.synchronize()
    print(f"Iteration {i+1}/20 done")

elapsed = time.time() - start
print(f"Total time: {elapsed:.2f}s")
print("Done - check power and mmap counts")