#include <stdio.h>
#include <string.h>
#include <pthread.h>
#include "../include/metrics.h"

extern global_metrics_t g_metrics;
extern pthread_mutex_t  g_metrics_lock;

#define CLEAR   "\033[2J\033[H"
#define BOLD    "\033[1m"
#define RESET   "\033[0m"
#define RED     "\033[31m"
#define YELLOW  "\033[33m"
#define GREEN   "\033[32m"
#define CYAN    "\033[36m"
#define DIM     "\033[2m"
#define BLUE    "\033[34m"

static void vram_bar(uint64_t used, uint64_t total) {
    int pct    = total ? (int)(100.0 * used / total) : 0;
    int filled = pct / 5;
    const char *color = pct > 85 ? RED : pct > 60 ? YELLOW : GREEN;
    printf("%s[", color);
    for (int i = 0; i < 20; i++)
        printf(i < filled ? "█" : "░");
    printf("]" RESET " %lu/%lu MB (%d%%)", used, total, pct);
}

static void pcie_bar(float actual, float max_gbs) {
    float util = max_gbs > 0 ? (actual / 1024.0f) / max_gbs * 100.0f : 0;
    int filled = (int)(util / 5);
    if (filled > 20) filled = 20;
    printf("[");
    for (int i = 0; i < 20; i++)
        printf(i < filled ? "▪" : "·");
    printf("] %.0f MB/s (%.1f%%)", actual, util);
}

static const char *pressure_label(int score) {
    if (score >= 70) return RED    "● HIGH " RESET;
    if (score >= 30) return YELLOW "● MED  " RESET;
    return                  GREEN  "● LOW  " RESET;
}

static const char *location_str(int loc) {
    switch (loc) {
        case 0: return GREEN "GPU VRAM" RESET;
        case 1: return RED   "CPU RAM " RESET;
        case 2: return YELLOW"MIXED   " RESET;
        default: return DIM  "unknown " RESET;
    }
}

/*ORIGINAL VERSION: was having too many errors while running that could not resolve, leaving it here in case I want to revert back to this version. Currently, using ncurses. THIS CODE IS NOT USED*/

void dashboard_render(void) {
    pthread_mutex_lock(&g_metrics_lock);
    global_metrics_t m = g_metrics;
    pthread_mutex_unlock(&g_metrics_lock);

    // // printf(CLEAR);
    // printf("\033[H\033[J");   /* move to top, clear to end */
    // fflush(stdout);

    printf("\033[H");

    /* HARDWARE INFO PANEL                                     */
    printf(BOLD CYAN "  ┌─ Hardware ─────────────────────────────────────────────────────────┐\n" RESET);
    printf(BOLD CYAN "  │" RESET " GPU: %-30s  CPU: %-25s " BOLD CYAN "│\n" RESET,
           m.hardware.gpu_name, m.hardware.cpu_name);
    printf(BOLD CYAN "  │" RESET " VRAM: %lu MB  Link: %-20s  CUDA: %d.%d  Driver: %-10s " BOLD CYAN "│\n" RESET,
           m.hardware.vram_total_mb,
           m.hardware.pcie_link_str,
           m.hardware.cuda_compute_major,
           m.hardware.cuda_compute_minor,
           m.hardware.driver_version);
    printf(BOLD CYAN "  └────────────────────────────────────────────────────────────────────┘\n" RESET);

    /* SYSTEM METRICS PANEL                                    */
    printf(BOLD "  Power" RESET "  %5.1f W    "
           BOLD "GPU util" RESET "  %3d%%    "
           BOLD "Mem util" RESET "  %3d%%\n",
           m.power_watts, m.gpu_util_pct, m.mem_util_pct);

    printf("  " BOLD "VRAM  " RESET);
    vram_bar(m.vram_used_mb, m.vram_total_mb);
    printf("\n");

    printf("  " BOLD "PCIe  " RESET "H→D ");
    pcie_bar(m.pcie_rx_mbs, m.hardware.pcie_max_bw_gbs);
    printf("\n");

    printf("  " BOLD "      " RESET "D→H ");
    pcie_bar(m.pcie_tx_mbs, m.hardware.pcie_max_bw_gbs);
    printf("\n");

    printf("  ─────────────────────────────────────────────────────────────────────\n");

    /* PER-PROCESS TABLE                                       */
    for (int i = 0; i < m.count; i++) {
        process_metrics_t *p = &m.procs[i];
        if (!p->active) continue;

        /* process header */
        printf(BOLD "  ┌─ %s" RESET " [PID %u]  %s\n",
               p->comm, p->pid, pressure_label(p->pressure_score));

        /* model info if detected */
        if (p->model.detected) {
            printf("  │  " BOLD "Model  " RESET "%-30s  "
                   BOLD "Params" RESET " %.1fB  "
                   BOLD "Dtype" RESET " %s\n",
                   p->model.model_name,
                   (float)p->model.param_count / 1e9,
                   p->model.dtype);
            printf("  │  " BOLD "Layers" RESET " %d  "
                   BOLD "KV heads" RESET " %d  "
                   BOLD "Head dim" RESET " %d  "
                   BOLD "Context" RESET " %d tokens\n",
                   p->model.num_layers,
                   p->model.num_kv_heads,
                   p->model.head_dim,
                   p->model.context_window);
        }

        /* KV cache */
        printf("  │  " BOLD "KV Cache" RESET
               "  size: %.2f MB  "
               "peak: %.2f MB  "
               "location: %s  "
               "growth: %.1f KB/token\n",
               p->kv_cache.size_bytes / (1024.0*1024.0),
               p->kv_cache.peak_bytes / (1024.0*1024.0),
               location_str(p->kv_cache.location),
               p->kv_cache.growth_bytes_per_token / 1024.0);

        /* latency / TTFT */
        if (p->latency.measured) {
            printf("  │  " BOLD "Latency" RESET
                   "  TTFT: %.1f ms  "
                   "decode: %.1f ms/token  "
                   "throughput: %.1f tok/s\n",
                   p->latency.ttft_ms,
                   p->latency.avg_decode_ms,
                   p->latency.tokens_per_sec);
        }

        /* memory pressure */
        printf("  │  " BOLD "Pressure" RESET
               "  mmap: %.1f/s  "
               "ioctl: %.1f/s  "
               "swap: %.1f ms  "
               "score: %d/100\n",
               p->mmap_per_sec,
               p->ioctl_per_sec,
               p->swap_time_ns_total / 1e6,
               p->pressure_score);

        /* transfer performance */
        printf("  │  " BOLD "Transfers" RESET
               "  H→D: %.1f MB/s (%.2f ms avg)  "
               "D→H: %.1f MB/s (%.2f ms avg)\n",
               p->transfers.h2d_mbs,
               p->transfers.avg_h2d_latency_ms,
               p->transfers.d2h_mbs,
               p->transfers.avg_d2h_latency_ms);

        printf("  │  " BOLD "PCIe util" RESET
                "  TX: %.0f MB/s  RX: %.0f MB/s  "
                "link util: %.1f%% of %.0f GB/s max\n",
                m.pcie_tx_mbs,           /* system-wide from NVML */
                m.pcie_rx_mbs,           /* system-wide from NVML */
                p->transfers.pcie_util_pct,
                m.hardware.pcie_max_bw_gbs);

        printf(BOLD "  └────────────────────────────────────────────────────────────────────\n" RESET);
    }

    if (m.count == 0)
        printf(DIM "  waiting for CUDA processes...\n" RESET);

    printf(DIM "  Ctrl+C to exit  ·  refresh 250ms\n" RESET);
    fflush(stdout);
}