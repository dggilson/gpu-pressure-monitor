nvidia_mmap:
- nvidia_mmap events are generatd when the driver migrates a page and maps it into a new address space.

- udaMalloc allocates memory directly in VRAM, stays there until freed
- cudaMallocManaged creates unfied memory. When called, CUDA driver allocates memory that is accessible by GPU and CPU in a single shared addr space.

- ioctl tracking tells us when userspace program sends commands and datat to a kernel driver. 
- nvidia_unlocked_icotl is the NVIDIA kernl driver's implementation of the ioctl handler. Every time CUDA app needs to talk to GPU driver it goes through this function
  - Through tracking, we cna get a raw count of how much work a process is demaning fromt he driver

Nvidia_fault was changed in newer versions. Fault handlign moved into UVM module. Hence why the switch to nvidia_mmap.

**finding**: On nvida_driver 595 open, unified memory page fault events are not alerted through the use of nivida_fault kprobe. Instead, page migrations are observable throuh nvida_mmap. Thus, any developer trying to monitor GPU page faults on a mondern NVIDA system using nvidia_fault as the main fault signal will get 0 reuslts on 595 or later.

example: https://eunomia.dev/tutorials/xpu/gpu-kernel-driver/ - says use nvidia_fault

https://medium.com/@yunwei356/ebpf-tutorial-by-example-monitoring-gpu-driver-activity-with-kernel-tracepoints-db3d8bb01d4e - again

## Resources: 
https://eunomia.dev/tutorials/xpu/gpu-kernel-driver/
