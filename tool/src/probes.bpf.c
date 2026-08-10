#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include <bpf/bpf_core_read.h>

char LICENSE[] SEC("license") = "GPL";

/* per-PID kernel metrics struct stored directly in kernel */
struct pid_metrics {
    u64  mmap_count;
    u64  ioctl_count;
    u64  vma_release_count;
    u64  alloc_count;
    u64  alloc_bytes;
    u64  h2d_bytes;
    u64  d2h_bytes;
    u64  d2d_bytes;
    u64  swap_time_ns;
    u64  h2d_latency_ns;
    u64  d2h_latency_ns;
    u64  h2d_transfer_count;
    u64  d2h_transfer_count;
    char comm[16];
};

/* main per-PID map — kernel aggregates here directly */
struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, 64);
    __type(key, u32);
    __type(value, struct pid_metrics);
} pid_map SEC(".maps");

/* timing maps for duration calculation */
struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, 1024);
    __type(key, u32);
    __type(value, u64);
} mmap_start SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, 1024);
    __type(key, u32);
    __type(value, u64);
} memcpy_start SEC(".maps");

/* helper: get or create a pid_metrics entry 
- finds an exisiting entry in pid_map
- creates a new one if it does not exist yet*/
static __always_inline struct pid_metrics *get_or_create(u32 pid,
                                                          const char *comm)
{
    struct pid_metrics *m = bpf_map_lookup_elem(&pid_map, &pid);
    if (m) return m;

    struct pid_metrics zero = {};
    bpf_get_current_comm(zero.comm, sizeof(zero.comm));
    bpf_map_update_elem(&pid_map, &pid, &zero, BPF_NOEXIST);
    return bpf_map_lookup_elem(&pid_map, &pid);
}

/* kprobe: nvidia_mmap entry */
SEC("kprobe/nvidia_mmap")
int probe_nvidia_mmap(struct pt_regs *ctx)
{
    u32 pid = bpf_get_current_pid_tgid() >> 32;
    u64 ts  = bpf_ktime_get_ns();
    bpf_map_update_elem(&mmap_start, &pid, &ts, BPF_ANY);

    struct pid_metrics *m = get_or_create(pid, NULL);
    if (m) m->mmap_count++;
    return 0;
}

/* kretprobe: nvidia_mmap exit — capture swap duration */
SEC("kretprobe/nvidia_mmap")
int probe_nvidia_mmap_ret(struct pt_regs *ctx)
{
    u32  pid   = bpf_get_current_pid_tgid() >> 32;
    u64 *start = bpf_map_lookup_elem(&mmap_start, &pid);
    if (!start) return 0;

    u64 duration = bpf_ktime_get_ns() - *start;
    bpf_map_delete_elem(&mmap_start, &pid);

    struct pid_metrics *m = bpf_map_lookup_elem(&pid_map, &pid);
    if (m) m->swap_time_ns += duration;
    return 0;
}

/* kprobe: nvidia_unlocked_ioctl */
SEC("kprobe/nvidia_unlocked_ioctl")
int probe_nvidia_ioctl(struct pt_regs *ctx)
{
    u32 pid = bpf_get_current_pid_tgid() >> 32;
    struct pid_metrics *m = get_or_create(pid, NULL);
    if (m) m->ioctl_count++;
    return 0;
}

/* kprobe: nvidia_vma_release */
SEC("kprobe/nvidia_vma_release")
int probe_nvidia_vma_release(struct pt_regs *ctx)
{
    u32 pid = bpf_get_current_pid_tgid() >> 32;
    struct pid_metrics *m = get_or_create(pid, NULL);
    if (m) m->vma_release_count++;
    return 0;
}

/* uprobe: cuMemAlloc_v2 */
SEC("uprobe//usr/lib/x86_64-linux-gnu/libcuda.so:cuMemAlloc_v2")
int probe_cuda_malloc(struct pt_regs *ctx)
{
    u32 pid  = bpf_get_current_pid_tgid() >> 32;
    u64 size = PT_REGS_PARM2(ctx);
    struct pid_metrics *m = get_or_create(pid, NULL);
    if (m) {
        m->alloc_count++;
        m->alloc_bytes += size;
    }
    return 0;
}

/* uprobe: cuMemcpyHtoD_v2 entry */
SEC("uprobe//usr/lib/x86_64-linux-gnu/libcuda.so:cuMemcpyHtoD_v2")
int probe_h2d_entry(struct pt_regs *ctx)
{
    u32 pid  = bpf_get_current_pid_tgid() >> 32;
    u64 size = PT_REGS_PARM3(ctx);
    u64 ts   = bpf_ktime_get_ns();
    bpf_map_update_elem(&memcpy_start, &pid, &ts, BPF_ANY);

    struct pid_metrics *m = get_or_create(pid, NULL);
    if (m) m->h2d_bytes += size;
    return 0;
}

/* uretprobe: cuMemcpyHtoD_v2 exit */
SEC("uretprobe//usr/lib/x86_64-linux-gnu/libcuda.so:cuMemcpyHtoD_v2")
int probe_h2d_exit(struct pt_regs *ctx)
{
    u32  pid   = bpf_get_current_pid_tgid() >> 32;
    u64 *start = bpf_map_lookup_elem(&memcpy_start, &pid);
    if (!start) return 0;

    u64 duration = bpf_ktime_get_ns() - *start;
    bpf_map_delete_elem(&memcpy_start, &pid);

    struct pid_metrics *m = bpf_map_lookup_elem(&pid_map, &pid);
    if (m) {
        m->h2d_latency_ns += duration;
        m->h2d_transfer_count++;
    }
    return 0;
}

/* uprobe: cuMemcpyDtoH_v2 entry */
SEC("uprobe//usr/lib/x86_64-linux-gnu/libcuda.so:cuMemcpyDtoH_v2")
int probe_d2h_entry(struct pt_regs *ctx)
{
    u32 pid  = bpf_get_current_pid_tgid() >> 32;
    u64 size = PT_REGS_PARM3(ctx);
    u64 ts   = bpf_ktime_get_ns();
    bpf_map_update_elem(&memcpy_start, &pid, &ts, BPF_ANY);

    struct pid_metrics *m = get_or_create(pid, NULL);
    if (m) m->d2h_bytes += size;
    return 0;
}

/* uretprobe: cuMemcpyDtoH_v2 exit */
SEC("uretprobe//usr/lib/x86_64-linux-gnu/libcuda.so:cuMemcpyDtoH_v2")
int probe_d2h_exit(struct pt_regs *ctx)
{
    u32  pid   = bpf_get_current_pid_tgid() >> 32;
    u64 *start = bpf_map_lookup_elem(&memcpy_start, &pid);
    if (!start) return 0;

    u64 duration = bpf_ktime_get_ns() - *start;
    bpf_map_delete_elem(&memcpy_start, &pid);

    struct pid_metrics *m = bpf_map_lookup_elem(&pid_map, &pid);
    if (m) {
        m->d2h_latency_ns += duration;
        m->d2h_transfer_count++;
    }
    return 0;
}