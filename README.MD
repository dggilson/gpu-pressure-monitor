## Tool

![image of tool running](/gpupressuremonitor.png)

## Justifcation for tool 
1. Memory pressure causes real, measurable energy waste. Workloads that inefficiently use memory increase both costs and carbon footprint at scale.

2. Existing tools do not diagnose it. Simulated workloads "workload_d_clean" and "workload_d_pressure" both show same average power in nvidia-smi. TokenPowerBench would show different total energy without an explanation.

3. Tool surfaces the cause directly through nvidia_mmap and nvidia_ioctl events. The tracking of these signals enable developers to categorize workloads as high pressure or low pressure. This grants them the ability to know what exactly what is wrong and help them fix it (some suggestions listed below).

## Use for Developers
Signal 1: High nvidia_mmap count
Means: driver is repeatedly mapping memory regions into the GPU address space. On driver 595, this signifies that unified memory is being accessed in a patteren that forces repeated remapping.

Potential fixes:
- Use cudaMalloc()'s direct VRAM allocation without remapping instead of cudaMallocManged()'s on demand mapping of unified memory for GPU and CPU.

- If they must use unified memory, prefecth it using cudaMemPreFetchAsync() and cudaStreamSynchronize().

Signal 2: High nvidia_ioctl count
Means: Your process is making hundred of calls into the GPU driver per second. Each ioctl is an expensive context switch into kernel space.

Potential fixes:
- Utilize batch operations instead of repeated driver calls.
- use Cuda streams to overlap transfers with compute.

Signal 3: Low GPU utilzation alognside high power
Potential fixes:
- Keep data entirely on GPU.
- pinning memory to lock pages in RAM
  - Transfers become asynchronous: CPU queues the DMA transfer and moves on immediately, while the GPU receives data in the background.

## Considerations
nvidia_vma_release count: noticed a pattern of vma releases matching mmaps. Wondering if anything can come of this.


