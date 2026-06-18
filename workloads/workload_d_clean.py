import torch
import time

print("=== LOW PRESSURE: Everything stays on GPU ===")
# This simulates a scenario where the workload is well-optimized to keep data on the GPU, minimizing memory pressure and avoiding unnecessary power state changes.
print(f"WORKLOAD_START: {time.strftime('%Y/%m/%d %H:%M:%S')}")
torch.cuda.empty_cache()

#Data is allocated directly in VRAM through torch,cuda(). Every iteration, the computation happens entirely on the GPU. There are no CPU-GPU transfers.
x = torch.randn(512*1024*1024, dtype=torch.float32).cuda()

start = time.time()

for i in range(50):
    # All compute stays on GPU - never touches PCIe
    x = (x * 2.0 + 1.0)
    torch.cuda.synchronize()
    
    elapsed = time.time() - start
    print(f"Iter {i+1}/50 | {elapsed:.1f}s elapsed")

print(f"Total: {time.time()-start:.2f}s")
del x
torch.cuda.empty_cache()
print(f"WORKLOAD_END: {time.strftime('%Y/%m/%d %H:%M:%S')}")