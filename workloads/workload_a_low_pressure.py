import torch
import time

print("=== WORKLOAD A: Low Memory Pressure ===")
print(f"Free VRAM before: {torch.cuda.mem_get_info()[0]/1024**3:.2f} GB")

# Allocate directly in VRAM - no unified memory, no page faults
x = torch.zeros(256*1024*1024, dtype=torch.float32).cuda()
print(f"Allocated 1GB directly in VRAM")
print(f"Free VRAM after: {torch.cuda.mem_get_info()[0]/1024**3:.2f} GB")

# Do compute entirely on GPU - no CPU-GPU transfers
print("Running GPU compute...")
for i in range(100):
    x = x * 2.0 + 1.0
    torch.cuda.synchronize()

print(f"Done - all compute stayed on GPU")
print(f"Free VRAM after compute: {torch.cuda.mem_get_info()[0]/1024**3:.2f} GB")