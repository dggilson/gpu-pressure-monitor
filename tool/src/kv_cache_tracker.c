#include <stdint.h>
#include <string.h>
#include "../include/metrics.h"

/* KV cache allocations are typically large, regular-sized,
   and happen in pairs (keys + values) at decode time.
   We detect them by looking for repeated equal-sized allocations. */

#define KV_MIN_SIZE_BYTES  (256 * 1024)   /* >256KB = likely KV */
#define KV_PAIR_WINDOW_NS  (1000000ULL)   /* within 1ms = likely a pair */


extern global_metrics_t g_metrics;

void kv_cache_update(process_metrics_t *proc,
                     uint64_t alloc_size,
                     uint64_t timestamp_ns,
                     int on_gpu)
{
    kv_cache_metrics_t *kv = &proc->kv_cache;

    /* only track large allocations as potential KV cache */
    if (alloc_size < KV_MIN_SIZE_BYTES) return;

    /* update total size */
    kv->size_bytes += alloc_size;
    if (kv->size_bytes > kv->peak_bytes)
        kv->peak_bytes = kv->size_bytes;

    /* update location */
    if (on_gpu) {
        kv->gpu_fraction = 1.0f;  /* refine with CPU tracking */
        kv->location = 0;          /* GPU */
    } else {
        kv->location = 1;          /* CPU */
        kv->gpu_fraction = 0.0f;
    }

    /* estimate per-layer size — every 22-32 allocs = one layer set */
    if (proc->alloc_count > 0 && kv->layer_count > 0)
        kv->per_layer_bytes = kv->size_bytes / kv->layer_count;

    /* track growth */
    if (kv->prev_size_bytes > 0 && kv->size_bytes > kv->prev_size_bytes)
        kv->growth_bytes_per_token =
            kv->size_bytes - kv->prev_size_bytes;

    kv->prev_size_bytes = kv->size_bytes;
}

void kv_cache_on_free(process_metrics_t *proc, uint64_t free_size)
{
    kv_cache_metrics_t *kv = &proc->kv_cache;
    if (kv->size_bytes >= free_size)
        kv->size_bytes -= free_size;
    else
        kv->size_bytes = 0;
}