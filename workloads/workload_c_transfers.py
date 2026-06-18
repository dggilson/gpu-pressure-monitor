import torch
import time

print("=== WORKLOAD C: Repeated Unnecessary Transfers ===")

x = torch.randn(256*1024*1024, dtype=torch.float32)
print(f"Created 1GB tensor on CPU")

print("Starting unnecessary H<->D transfers - watch monitor...")
for i in range(20):
    # Unnecessary round trip - move to GPU, back to CPU, back to GPU
    gpu_x = x.cuda()                    # H->D transfer
    result = gpu_x.sum().item()         # D->H transfer (pulls scalar back)
    x = gpu_x.cpu()                     # D->H transfer
    print(f"Transfer {i+1}/20 | sum={result:.2f}")
    time.sleep(0.2)

print("Done")