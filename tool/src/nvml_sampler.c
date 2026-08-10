#include <nvml.h>
#include <pthread.h>
#include <unistd.h>
#include "../include/metrics.h"

extern global_metrics_t g_metrics;
extern pthread_mutex_t  g_metrics_lock;

static nvmlDevice_t device;

void nvml_sampler_init(void) {
    nvmlDeviceGetHandleByIndex(0, &device);
}

void *nvml_sampler_thread(void *arg) {
    nvmlMemory_t    mem;
    nvmlUtilization_t util;
    unsigned int    power_mw;
    unsigned int    pcie_tx, pcie_rx;

    // NVML sampler loop
    while (1) {
        nvmlDeviceGetMemoryInfo(device, &mem);
        nvmlDeviceGetUtilizationRates(device, &util);
        nvmlDeviceGetPowerUsage(device, &power_mw);
        nvmlDeviceGetPcieThroughput(device,
            NVML_PCIE_UTIL_TX_BYTES, &pcie_tx);
        nvmlDeviceGetPcieThroughput(device,
            NVML_PCIE_UTIL_RX_BYTES, &pcie_rx);
        
        //locks struct for updating NVML sampling info
        pthread_mutex_lock(&g_metrics_lock);
        g_metrics.power_watts   = power_mw / 1000.0f;
        g_metrics.pcie_tx_mbs   = pcie_tx  / 1024.0f;
        g_metrics.pcie_rx_mbs   = pcie_rx  / 1024.0f;
        g_metrics.vram_used_mb  = mem.used  / (1024*1024);
        g_metrics.vram_total_mb = mem.total / (1024*1024);
        g_metrics.gpu_util_pct  = util.gpu;
        g_metrics.mem_util_pct  = util.memory;
        g_metrics.last_update   = time(NULL);
        pthread_mutex_unlock(&g_metrics_lock);

        usleep(250000);  /* sample every 250ms */
    }
    return NULL;
}