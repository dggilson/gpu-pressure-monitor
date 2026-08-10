#pragma once
#include <stdint.h>
#include <time.h>

#define MAX_PROCESSES 64
#define HISTORY_LEN   64
#define MAX_NAME_LEN  128

/*hardware info*/
typedef struct {
  /* GPU */
  char      gpu_name[64];
  uint64_t  vram_total_mb;
  int       pcie_gen;
  int       pcie_width;
  float     pcie_max_bw_gbs;
  int       cuda_compute_major;
  int       cuda_compute_minor;
  char      driver_version[32];
  char      cuda_version[32];

  /*  CPU   */
  char      cpu_name[64];
  int       cpu_cores;
  uint64_t  system_ram_mb;

  /* PCIE link string*/
  char      pcie_link_str[64];
  
} hardware_info_t;

/* model info*/
typedef struct{
  uint64_t  size_bytes;
  uint64_t  peak_bytes;
  int       location;
  float     gpu_fraction;
  uint64_t  growth_bytes_per_token;
  uint64_t  prev_size_bytes;
  int       layer_count;
  uint64_t  per_layer_bytes;
} kv_cache_metrics_t;

/* transfer performance*/
typedef struct{
  /*instantaneous rates*/
  float h2d_mbs;
  float d2h_mbs;
  float d2d_mbs;

  /*cumulativet totals*/
  uint64_t h2d_bytes_total;
  uint64_t d2h_bytes_total;
  uint64_t d2d_bytes_total;

  /*PCIe utilization*/
  float pcie_tx_mbs;
  float pcie_rx_mbs;
  float pcie_util_pct;

  /* per-transfer timing*/
  double  avg_h2d_latency_ms;
  double  avg_d2h_latency_ms;
  double  avg_d2d_latency_ms;
  uint64_t  transfer_count;
} transfer_metrics_t;

/* TTFT tracking*/
typedef struct{
  uint64_t  prefill_start_ns;
  uint64_t  first_token_ns;
  double    ttft_ms;
  double    avg_decode_ms; 
  double    tokens_per_sec; 
  int       measured;       // 1 if we get measurement
} latency_metrics_t;

/* model info */
typedef struct {
    char     model_name[128];
    uint64_t param_count;
    int      num_layers;
    int      num_kv_heads;
    int      head_dim;
    int      hidden_size;
    int      context_window;
    char     dtype[16];
    int      detected;
} model_info_t;
 
/* per-proces metrics*/
typedef struct {
  uint32_t  pid;
  char      comm[16];
  int       active;

  /* memory pressure */
  uint64_t  mmap_count;
  uint64_t  ioctl_count;
  uint64_t  vma_release_count;
  double    mmap_per_sec;
  double    ioctl_per_sec;
  
  /* allocation tracking*/
  uint64_t  gpu_bytes_allocated;
  uint64_t  alloc_count;
  uint64_t  free_count;

  /* swap timing*/
  uint64_t  swap_time_ns_total;
  uint64_t  swap_count;
  double    swap_ms_per_sec;

  transfer_metrics_t  transfers;
  kv_cache_metrics_t  kv_cache;
  latency_metrics_t   latency;
  model_info_t        model;

  int   pressure_score;
  time_t first_seen;
  time_t last_seen;
} process_metrics_t;

/*global metrics*/
typedef struct {
  process_metrics_t procs[MAX_PROCESSES];
  int             count;
  hardware_info_t hardware;

  /*  system-wide GPU state */
  float   power_watts;
  float   pcie_tx_mbs;
  float   pcie_rx_mbs;
  uint64_t  vram_used_mb;
  uint64_t  vram_total_mb;
  int       gpu_util_pct;
  int       mem_util_pct;

  time_t    last_update;
} global_metrics_t;


