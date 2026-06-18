## Test 1 - Transfer Pressure vs Clean GPU compute
Details: identical computation, different memory access patterns
Date: June 2026
GPU: RTX 2070 - 8gb VRAM
Driver: 595-open
OS: Ubuntu 22.04

Workload: 50 iterations, 512MB tensor

Low Pressure (/workloads/workload_d_clean.py):
- Duration: 5 seconds
- nvidia_mmap count: 29
- nvidia_ioctl count: 362
- Peak power: 160.00 W
- Avg GPU utilization: 31.2%
- Peak memory used: 6,663 MiB
- Avg Power: 61.85 W
- Total Energy: 309.24 J

High Pressure (/workloads/workload_d_pressure.py):
- Duration: 250 seconds
- nvida_mmap count: 29
- nvidia_ioctl count: 657
- Peak power: 76.54 W
- Avg GPU utilization: 6.6%
- Peak memory used: 2,568 MiB
- Total energy 15,198.16 J

*Total energy calculated as Total Energy = Avg Power x Duration*

### Findings
Both workloads drew approximately the same average power (~61W). High pressure workload ran about 50x longer at that power draw, consuming 49x more total energy for identical output.

Gpu utilization dropped from 31.2% to 6.6% under memory pressure and the GPU was idle 93% of the time yet drawing full idle power.

This tool surfaces the nvidia_mmap and ioctl activity that explains the 49x energy gap.
