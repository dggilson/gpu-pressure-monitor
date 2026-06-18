import torch
import time

print("=== HIGH PRESSURE: Repeated large transfers ===")
# This simulates a scenario where the workload is doing large CPU-GPU transfers repeatedly, causing high memory pressure and likely triggering GPU power state changes.

#Data is allocated on CPU RAM every single iteration, then transferred to GPU VRAM. Each iteration forces a full 2GV over PCIe, then a scalar result is pulled back to CPU. This pattern is designed to create maxiumum memory pressure and power state changes on the GPU.

# Clear PyTorch cache to prevent reuse
print(f"WORKLOAD_START: {time.strftime('%Y/%m/%d %H:%M:%S')}")
torch.cuda.empty_cache()

start = time.time()

for i in range(50):
    # Force fresh allocation each time by clearing cache
    torch.cuda.empty_cache()
    
    # 2GB worth of transfers
    x = torch.randn(512*1024*1024, dtype=torch.float32)  # alocate on CPU
    gpu_x = x.cuda()                    # H->D 2GB
    result = (gpu_x * 2.0).sum().item() # D->H scalar pull
    del gpu_x                           # force deallocation
    torch.cuda.empty_cache()            # clear cache
    x = torch.randn(512*1024*1024, dtype=torch.float32)  # reallocate CPU
    
    elapsed = time.time() - start
    print(f"Iter {i+1}/50 | {elapsed:.1f}s elapsed")

print(f"Total: {time.time()-start:.2f}s")
print(f"WORKLOAD_END: {time.strftime('%Y/%m/%d %H:%M:%S')}")