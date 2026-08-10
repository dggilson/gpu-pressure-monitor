#include <stdio.h>
#include <stdlib.h>
#include <signal.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
#include <string.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include <ncurses.h>
#include <nvml.h>
#include "probes.skel.h"
#include "../include/metrics.h"

global_metrics_t g_metrics     = {0};
pthread_mutex_t  g_metrics_lock = PTHREAD_MUTEX_INITIALIZER;
static volatile int running     = 1;

/* forward declarations */
void  dashboard_render(void);
void  nvml_sampler_init(void);
void *nvml_sampler_thread(void *arg);
void  collect_hardware_info(void);
void  kv_cache_update(process_metrics_t *proc,
                      uint64_t alloc_size,
                      uint64_t timestamp_ns, int on_gpu);
void  ttft_on_d2h_transfer(process_metrics_t *proc,
                            uint64_t size_bytes,
                            uint64_t timestamp_ns);

void handle_sigint(int sig) { running = 0; }

/* kernel-side metrics struct must match probes.bpf.c exactly */
struct pid_metrics {
    uint64_t mmap_count;
    uint64_t ioctl_count;
    uint64_t vma_release_count;
    uint64_t alloc_count;
    uint64_t alloc_bytes;
    uint64_t h2d_bytes;
    uint64_t d2h_bytes;
    uint64_t d2d_bytes;
    uint64_t swap_time_ns;
    uint64_t h2d_latency_ns;
    uint64_t d2h_latency_ns;
    uint64_t h2d_transfer_count;
    uint64_t d2h_transfer_count;
    char     comm[16];
};

/* find or create a userspace process slot */
static process_metrics_t *get_or_create_proc(uint32_t pid, const char *comm)
{
    for (int i = 0; i < g_metrics.count; i++)
        if (g_metrics.procs[i].pid == pid)
            return &g_metrics.procs[i];

    if (g_metrics.count >= MAX_PROCESSES) return NULL;

    process_metrics_t *p = &g_metrics.procs[g_metrics.count++];
    memset(p, 0, sizeof(*p));
    p->pid        = pid;
    p->active     = 1;
    p->first_seen = time(NULL);
    memcpy(p->comm, comm, 16);
    return p;
}

/* poll BPF hash map and update userspace metrics */
static void poll_maps(int pid_map_fd)
{
    uint32_t pid = 0;
    uint32_t next_pid;
    struct pid_metrics km;

    static uint64_t saved_mmap[MAX_PROCESSES]  = {0};
    static uint64_t saved_ioctl[MAX_PROCESSES] = {0};
    static uint32_t saved_pids[MAX_PROCESSES]  = {0};
    static time_t   last_poll_time              = 0;

    time_t now     = time(NULL);
    double elapsed = last_poll_time ? (double)(now - last_poll_time) : 1.0;
    if (elapsed < 0.1) elapsed = 0.1;  /* avoid division by zero */
    last_poll_time = now;

    pthread_mutex_lock(&g_metrics_lock);

    /* reset active flag on all procs before repopulating */
    for (int i = 0; i < g_metrics.count; i++)
        g_metrics.procs[i].active = 0;

    /* iterate using NULL first key to get all entries */
    int idx = 0;
    int ret = bpf_map_get_next_key(pid_map_fd, NULL, &next_pid);
    while (ret == 0 && idx < MAX_PROCESSES) {

        if (bpf_map_lookup_elem(pid_map_fd, &next_pid, &km) == 0) {

            process_metrics_t *p = get_or_create_proc(next_pid, km.comm);
            if (p) {
                p->active    = 1;
                p->last_seen = time(NULL);

                /* find saved index for this pid */
                int sidx = -1;
                for (int j = 0; j < MAX_PROCESSES; j++) {
                    if (saved_pids[j] == next_pid) { sidx = j; break; }
                }
                if (sidx == -1) {
                    sidx = idx;
                    saved_pids[sidx] = next_pid;
                }

                /* per-second rates */
                p->mmap_per_sec  = (double)(km.mmap_count  - saved_mmap[sidx])  / elapsed;
                p->ioctl_per_sec = (double)(km.ioctl_count - saved_ioctl[sidx]) / elapsed;
                saved_mmap[sidx]  = km.mmap_count;
                saved_ioctl[sidx] = km.ioctl_count;

                /* raw counters */
                p->mmap_count          = km.mmap_count;
                p->ioctl_count         = km.ioctl_count;
                p->vma_release_count   = km.vma_release_count;
                p->alloc_count         = km.alloc_count;
                p->gpu_bytes_allocated = km.alloc_bytes;
                p->swap_time_ns_total  = km.swap_time_ns;

                /* transfers */
                p->transfers.h2d_bytes_total = km.h2d_bytes;
                p->transfers.d2h_bytes_total = km.d2h_bytes;
                p->transfers.d2d_bytes_total = km.d2d_bytes;
                p->transfers.transfer_count  =
                    km.h2d_transfer_count + km.d2h_transfer_count;

                if (km.h2d_transfer_count > 0) {
                    p->transfers.avg_h2d_latency_ms =
                        (km.h2d_latency_ns / 1e6) / km.h2d_transfer_count;
                    p->transfers.h2d_mbs =
                        (km.h2d_bytes / (1024.0*1024.0)) /
                        ((km.h2d_latency_ns / 1e9) + 1e-9);
                }
                if (km.d2h_transfer_count > 0) {
                    p->transfers.avg_d2h_latency_ms =
                        (km.d2h_latency_ns / 1e6) / km.d2h_transfer_count;
                    p->transfers.d2h_mbs =
                        (km.d2h_bytes / (1024.0*1024.0)) /
                        ((km.d2h_latency_ns / 1e9) + 1e-9);
                }

                /* PCIe utilization */
                //converts maximum PCIe to MB/s
                float max_bw_mbs = g_metrics.hardware.pcie_max_bw_gbs * 1024.0f;
                if (max_bw_mbs > 0) {
                    // adds h->d and d->h transfers together into one number
                    float combined = p->transfers.h2d_mbs + p->transfers.d2h_mbs;
                    p->transfers.pcie_util_pct =
                        (combined / max_bw_mbs) * 100.0f;
                    if (p->transfers.pcie_util_pct > 100.0f)
                        p->transfers.pcie_util_pct = 100.0f;
                }

                /* pressure score 
                - heavy bias towards mmap_per_sec since each call is a page fault stall (GPU idle)
                - ioctls can be high just due to kernel launces or sync calls
                - mmap_count make sures that if processes expereince historical pressure, this remains visible in the score.
                - time the GPU spent stalled on page migrations
                */
                int score = 0;
                score += (int)(p->mmap_per_sec  * 2.5);
                score += (int)(p->ioctl_per_sec * 0.08);
                score += (int)(p->mmap_count    * 1.5);
                score += (int)(p->swap_time_ns_total / 1e6 * 0.5);
                if (score > 100) score = 100;
                p->pressure_score = score;

                /* KV cache 
                - 
                */
                // if either is 0, nothing to analyze
                if (km.alloc_count > 0 && km.alloc_bytes > 0) {
                    //avg size of all allocations made by this proc - best that can be done since per alloc tackign is not available
                    uint64_t avg_alloc = km.alloc_bytes / km.alloc_count;
                    if (avg_alloc > 256 * 1024)
                        kv_cache_update(p, avg_alloc,
                            (uint64_t)time(NULL) * 1000000000ULL, 1);
}
            }
            idx++;
        }

        pid = next_pid;
        ret = bpf_map_get_next_key(pid_map_fd, &pid, &next_pid);
    }

    pthread_mutex_unlock(&g_metrics_lock);
}

/* map polling thread — replaces ring buffer poll loop */
static void *map_poll_thread(void *arg)
{
    int pid_map_fd = *(int *)arg;
    while (running) {
        poll_maps(pid_map_fd);
        usleep(250000);  /* poll every 250ms */
    }
    return NULL;
}

/* dashboard refresh thread */
static void *dashboard_thread(void *arg)
{
    /* initialize ncurses */
    initscr();
    cbreak();
    noecho();
    curs_set(0);
    start_color();
    init_pair(1, COLOR_RED,    COLOR_BLACK);
    init_pair(2, COLOR_YELLOW, COLOR_BLACK);
    init_pair(3, COLOR_GREEN,  COLOR_BLACK);
    init_pair(4, COLOR_CYAN,   COLOR_BLACK);

    while (running) {
        pthread_mutex_lock(&g_metrics_lock);
        global_metrics_t m = g_metrics;
        pthread_mutex_unlock(&g_metrics_lock);

        clear();
        int row = 0;

        /* header */
        attron(COLOR_PAIR(4) | A_BOLD);
        mvprintw(row++, 0, "  GPU Memory Pressure Monitor");
        attroff(COLOR_PAIR(4) | A_BOLD);
        mvprintw(row++, 0, "  GPU: %-30s CPU: %s",
                 m.hardware.gpu_name, m.hardware.cpu_name);
        mvprintw(row++, 0, "  VRAM: %lu MB  %s  Driver: %s",
                 m.hardware.vram_total_mb,
                 m.hardware.pcie_link_str,
                 m.hardware.driver_version);
        row++;

        /* system metrics */
        mvprintw(row++, 0, "  Power: %.1fW   GPU: %d%%   Mem: %d%%   VRAM: %lu/%lu MB",
                 m.power_watts, m.gpu_util_pct, m.mem_util_pct,
                 m.vram_used_mb, m.vram_total_mb);
        mvprintw(row++, 0, "  PCIe H->D: %.0f MB/s   D->H: %.0f MB/s",
                 m.pcie_rx_mbs, m.pcie_tx_mbs);
        mvprintw(row++, 0,
            "  ----------------------------------------------------------------");

        /* column headers */
        attron(A_BOLD);
        mvprintw(row++, 0, "  %-16s %6s %8s %8s %8s %8s %6s",
                 "PROCESS", "PID", "MMAP", "IOCTL",
                 "H->D", "D->H", "SCORE");
        attroff(A_BOLD);

        /* per-process rows */
        for (int i = 0; i < m.count && row < LINES - 2; i++) {
            process_metrics_t *p = &m.procs[i];
            if (!p->active) continue;

            int color = p->pressure_score >= 70 ? 1 :
                        p->pressure_score >= 30 ? 2 : 3;
            attron(COLOR_PAIR(color));
            mvprintw(row++, 0,
                "  %-16s %6u %8lu %8lu %8.1f %8.1f %6d",
                p->comm,
                p->pid,
                p->mmap_count,
                p->ioctl_count,
                p->transfers.h2d_mbs,
                p->transfers.d2h_mbs,
                p->pressure_score);
            attroff(COLOR_PAIR(color));

            /* detail row */
            mvprintw(row++, 0,
                "    KV: %.2fMB  swap: %.1fms  mmap/s: %.1f  ioctl/s: %.1f",
                p->kv_cache.size_bytes / (1024.0*1024.0),
                p->swap_time_ns_total / 1e6,
                p->mmap_per_sec,
                p->ioctl_per_sec);
        }

        if (m.count == 0)
            mvprintw(row++, 0, "  waiting for CUDA processes...");

        mvprintw(LINES-1, 0, "  Ctrl+C to exit");
        refresh();
        sleep(1);
    }

    endwin();
    return NULL;
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0); //disables buffering

    /* clear screen once at startup */
    printf("\033[2J\033[H");
    fflush(stdout);

    signal(SIGINT,  handle_sigint);
    signal(SIGTERM, handle_sigint);

    /* initialize hardware info and NVML once */
    nvmlInit();
    collect_hardware_info();

    /* load and attach BPF programs */
    struct probes_bpf *skel = probes_bpf__open_and_load();
    if (!skel) { fprintf(stderr, "failed to load BPF\n"); return 1; }

    if (probes_bpf__attach(skel)) {
        fprintf(stderr, "failed to attach probes\n");
        probes_bpf__destroy(skel);
        return 1;
    }

    /* get the pid_map file descriptor */
    int pid_map_fd = bpf_map__fd(skel->maps.pid_map);
    if (pid_map_fd < 0) {
        fprintf(stderr, "failed to get pid_map fd\n");
        return 1;
    }

    /* start threads */
    nvml_sampler_init();
    pthread_t nvml_tid, map_tid, dash_tid;
    pthread_create(&nvml_tid, NULL, nvml_sampler_thread, NULL);
    pthread_create(&map_tid,  NULL, map_poll_thread, &pid_map_fd);
    pthread_create(&dash_tid, NULL, dashboard_thread, NULL);

    printf("gpu-monitor: attached — watching for CUDA processes...\n");
    sleep(1);  /* let dashboard thread start */

    /* main loop — just wait for signal */
    while (running) sleep(1);

    /* cleanup */
    probes_bpf__destroy(skel);
    printf("\ngpu-monitor: detached cleanly\n");
    return 0;
}