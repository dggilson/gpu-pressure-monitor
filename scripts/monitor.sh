#!/bin/bash
sudo bpftrace -e '
kprobe:nvidia_mmap {
  @mmaps[comm, pid] = count();
}
kprobe:nvidia_unlocked_ioctl {
  @ioctls[comm, pid] = count();
}
kprobe:nvidia_vma_release {
  @releases[comm, pid] = count();
}'

