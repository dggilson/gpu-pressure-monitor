import torch

#check if GPU is available
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Free VRAM: {torch.cuda.mem_get_info()[0]/1024**3:.2f} GB")
print(f"Total VRAM: {torch.cuda.mem_get_info()[1]/1024**3:.2f} GB")

#Allocate a large tensor to cause page faults
print("\nAllocating 2GB tensor on GPU...")
x = torch.zeros(512*1024*1024, dtype=torch.float32).cuda()
print("Tensor allocated 2GB on GPU")
print(f"Free VRAM after allocation: {torch.cuda.mem_get_info()[0] / 1024**3:.2f} GB")

#Force migration back to CPU (causes more faults)
print("\nMigrating tensor back to CPU...")
y = x.cpu()
print("Tensor migrated back to CPU - check fault monitor")

#move back to GPU
print("Moving back to GPU...")
z = y.cuda()
print("Tensor moved back to GPU, faults should be normal again")