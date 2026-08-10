CC      = clang-18
CFLAGS  = -O2 -Wall \
          -I. \
          -I/usr/lib64/../include \
          -I/usr/lib/llvm-18/include \
          -I/usr/local/cuda/include \
          -I./include \
          -I./src

LDFLAGS = -L/usr/lib64 \
          -lbpf -lelf -lz -lpthread \
          -L/usr/local/cuda/lib64 \
          -lnvidia-ml \
          -lncurses

BPF_CC    = clang-18
BPF_FLAGS = -O2 -target bpf \
            -D__TARGET_ARCH_x86 \
            -g \
            -I/usr/lib/llvm-18/include \
            -I./include \
            -I./src

SRCS = src/main.c \
       src/nvml_sampler.c \
       src/dashboard.c \
       src/hardware_info.c \
       src/kv_cache_tracker.c \
       src/ttft_tracker.c

all: probes.skel.h gpu-monitor

probes.bpf.o: src/probes.bpf.c src/vmlinux.h
	$(BPF_CC) $(BPF_FLAGS) -c src/probes.bpf.c -o probes.bpf.o

probes.skel.h: probes.bpf.o
	bpftool gen skeleton probes.bpf.o > probes.skel.h

gpu-monitor: $(SRCS) probes.skel.h
	$(CC) $(CFLAGS) $(SRCS) $(LDFLAGS) -o gpu-monitor

src/vmlinux.h:
	bpftool btf dump file /sys/kernel/btf/vmlinux format c > src/vmlinux.h

clean:
	rm -f probes.bpf.o probes.skel.h gpu-monitor src/vmlinux.h

.PHONY: all clean