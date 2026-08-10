#include <stdint.h>
#include "../include/metrics.h"

/*  TTFT = time from first cudaLaunchKernel call 
    to first "cuMemcpyDtoH_v2" call that returns a token ID (1-2 bytes).
    approximate this by tracking:
   - first large kernel launch per process = prefill start
   - first small D2H transfer = first token returned */

extern global_metrics_t g_metrics;

void ttft_on_kernel_launch(process_metrics_t *proc,
                            uint64_t timestamp_ns)
{
    latency_metrics_t *lat = &proc->latency;
    if (lat->prefill_start_ns == 0) {
        lat->prefill_start_ns = timestamp_ns;
    }
}

void ttft_on_d2h_transfer(process_metrics_t *proc,
                           uint64_t size_bytes,
                           uint64_t timestamp_ns)
{
    latency_metrics_t *lat = &proc->latency;

    /* first small transfer after prefill = first token */
    if (lat->prefill_start_ns > 0 &&
        lat->first_token_ns == 0 &&
        size_bytes <= 16)   /* token ID is tiny */
    {
        lat->first_token_ns = timestamp_ns;
        lat->ttft_ms = (timestamp_ns - lat->prefill_start_ns) / 1e6;
        lat->measured = 1;
    }
}

void ttft_on_decode_step(process_metrics_t *proc,
                          uint64_t step_duration_ns)
{
    latency_metrics_t *lat = &proc->latency;
    /* running average of decode step latency */
    if (lat->avg_decode_ms == 0.0)
        lat->avg_decode_ms = step_duration_ns / 1e6;
    else
        lat->avg_decode_ms = lat->avg_decode_ms * 0.9 +
                             (step_duration_ns / 1e6) * 0.1;

    if (lat->avg_decode_ms > 0)
        lat->tokens_per_sec = 1000.0 / lat->avg_decode_ms;
}