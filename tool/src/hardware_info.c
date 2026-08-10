#include <stdio.h>
#include <string.h>
#include <nvml.h>
#include "../include/metrics.h"

extern global_metrics_t g_metrics;

void collect_hardware_info(void) {
    hardware_info_t *hw = &g_metrics.hardware;
    nvmlDevice_t device;

    nvmlDeviceGetHandleByIndex(0, &device);

    /* GPU name */
    nvmlDeviceGetName(device, hw->gpu_name, sizeof(hw->gpu_name));

    /* VRAM */
    nvmlMemory_t mem;
    nvmlDeviceGetMemoryInfo(device, &mem);
    hw->vram_total_mb = mem.total / (1024*1024);

    /* PCIe link generation and width */
    unsigned int pcie_gen, pcie_width;
    nvmlDeviceGetMaxPcieLinkGeneration(device, &pcie_gen);
    nvmlDeviceGetMaxPcieLinkWidth(device, &pcie_width);
    hw->pcie_gen   = (int)pcie_gen;
    hw->pcie_width = (int)pcie_width;

    /* theoretical PCIe bandwidth */
    float lane_bw = (pcie_gen == 4) ? 2.0f :
                    (pcie_gen == 5) ? 4.0f : 1.0f; /* GB/s per lane */
    hw->pcie_max_bw_gbs = lane_bw * pcie_width;

    snprintf(hw->pcie_link_str, sizeof(hw->pcie_link_str),
             "PCIe %d.0 x%d — %.0f GB/s",
             hw->pcie_gen, hw->pcie_width, hw->pcie_max_bw_gbs);

    /* CUDA compute capability */
    nvmlDeviceGetCudaComputeCapability(device,
        &hw->cuda_compute_major,
        &hw->cuda_compute_minor);

    /* driver and CUDA version */
    nvmlSystemGetDriverVersion(hw->driver_version,
        sizeof(hw->driver_version));
    // nvmlSystemGetCudaDriverVersion_v2(hw->cuda_version,
    //     sizeof(hw->cuda_version));
    int cuda_version_int = 0;
    nvmlSystemGetCudaDriverVersion_v2(&cuda_version_int);
    snprintf(hw->cuda_version, sizeof(hw->cuda_version),
                "%d.%d",
                cuda_version_int / 1000,
                (cuda_version_int % 1000) / 10);

    /* CPU info from /proc/cpuinfo */
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "model name", 10) == 0) {
                char *colon = strchr(line, ':');
                if (colon) {
                    strncpy(hw->cpu_name,
                            colon + 2,
                            sizeof(hw->cpu_name) - 1);
                    /* remove newline */
                    hw->cpu_name[strcspn(hw->cpu_name, "\n")] = 0;
                    break;
                }
            }
        }
        fclose(f);
    }

    /* CPU core count */
    FILE *nproc = popen("nproc", "r");
    if (nproc) {
        fscanf(nproc, "%d", &hw->cpu_cores);
        pclose(nproc);
    }

    /* System RAM from /proc/meminfo */
    FILE *meminfo = fopen("/proc/meminfo", "r");
    if (meminfo) {
        char line[256];
        while (fgets(line, sizeof(line), meminfo)) {
            if (strncmp(line, "MemTotal", 8) == 0) {
                uint64_t kb;
                sscanf(line, "MemTotal: %lu kB", &kb);
                hw->system_ram_mb = kb / 1024;
                break;
            }
        }
        fclose(meminfo);
    }
}