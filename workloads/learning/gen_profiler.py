import os
import time
import threading
import psutil
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from huggingface_hub import HfApi
from pynvml import (
    nvmlInit, nvmlDeviceGetHandleByIndex,
    nvmlDeviceGetMemoryInfo, nvmlDeviceGetUtilizationRates,
    nvmlDeviceGetPowerUsage
)


# Goal
# want to see cpu and gpu utilzation between prefill and decode stage
# need to simulate GPU-> CPU memory transfers
# need to determine locaiton of objects and data (kv-cache, tensors)

#HF - update token
os.environ["HF_TOKEN"] = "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"
api = HfApi()

##############################################################################
# Setup
##############################################################################

nvmlInit()
gpu_handle = nvmlDeviceGetHandleByIndex(0)
process = psutil.Process(os.getpid())

quantization_config = BitsAndBytesConfig(
  load_in_4bit=True,
  bnb_4bit_compute_dtype=torch.float16,
)

##############################################################################
# Continuous Sampler — runs in background thread
##############################################################################

sampling = False
samples = []

def sample_continuously(interval=0.1):
    """Samples GPU/CPU utilization every 100ms in background"""
    while sampling:
        gpu_util  = nvmlDeviceGetUtilizationRates(gpu_handle).gpu
        mem_util  = nvmlDeviceGetUtilizationRates(gpu_handle).memory
        power_mw  = nvmlDeviceGetPowerUsage(gpu_handle)
        cpu_util  = psutil.cpu_percent(interval=None)
        gpu_mem   = nvmlDeviceGetMemoryInfo(gpu_handle).used / 1024**3
        cuda_alloc = torch.cuda.memory_allocated() / 1024**3

        samples.append({
            'time':      time.time(),
            'phase':     current_phase,
            'gpu_util':  gpu_util,
            'mem_util':  mem_util,
            'power_w':   power_mw / 1000,
            'cpu_util':  cpu_util,
            'gpu_mem':   gpu_mem,
            'cuda_alloc': cuda_alloc
        })
        time.sleep(interval)

current_phase = 'idle'

##############################################################################
# Memory location helper
##############################################################################

def where_is(name, tensor):
    if tensor is None:
        print(f"  {name:30s} None")
        return
    device = str(tensor.device)
    size_gb = tensor.element_size() * tensor.nelement() / 1024**3
    print(f"  {name:30s} device={device:15s} shape={str(list(tensor.shape)):25s} size={size_gb:.4f} GB")

##############################################################################
# GPU->CPU transfer tracker
##############################################################################

def timed_gpu_to_cpu(tensor, name):
    size_gb = tensor.element_size() * tensor.nelement() / 1024**3
    size_mb = size_gb * 1024
    start = time.perf_counter()
    cpu_tensor = tensor.cpu()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    bandwidth = size_mb / elapsed if elapsed > 0 else 0
    print(f"  GPU->CPU | {name:20s} | {size_mb:.2f} MB | {elapsed*1000:.3f} ms | {bandwidth:.2f} MB/s")
    return cpu_tensor

##############################################################################
# Config
##############################################################################
MODEL_NAME = "mistralai/Mistral-7B-v0.1"
# MODEL_NAME   = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
BASE_PROMPT  = """
Explain the differences between prefill and decode stages
in autoregressive large language model inference. Discuss memory usage,
computational complexity, and optimization strategies for each stage.
"""
PROMPT       = BASE_PROMPT * 15   # ~450 tokens — within context window
MAX_NEW_TOKENS = 100

##############################################################################
# Start sampler
##############################################################################

sampling = True
sampler_thread = threading.Thread(target=sample_continuously, daemon=True)
sampler_thread.start()

##############################################################################
# Load model
##############################################################################

current_phase = 'loading'
print("\n" + "="*60)
print("LOADING MODEL")
print("="*60)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    # torch_dtype=torch.float16,
    quantization_config=quantization_config,
    device_map=None
)

current_phase = 'transfer'
print("\n" + "="*60)
print("CPU -> GPU TRANSFER")
print("="*60)

transfer_start = time.perf_counter()
model = model.to('cuda')
torch.cuda.synchronize()
transfer_end = time.perf_counter()

transfer_time = transfer_end - transfer_start
model_size_gb = sum(p.element_size() * p.nelement() for p in model.parameters()) / 1024**3
print(f"  Model size:      {model_size_gb:.3f} GB")
print(f"  Transfer time:   {transfer_time:.3f} sec")
print(f"  Bandwidth:       {model_size_gb*1024/transfer_time:.1f} MB/s")

##############################################################################
# Tokenize
##############################################################################

inputs = tokenizer(
    PROMPT,
    return_tensors="pt",
    max_length=2000,
    truncation=True
)

input_length = inputs['input_ids'].shape[1]
print(f"\n  Input tokens: {input_length}")

inputs = {k: v.to('cuda') for k, v in inputs.items()}

##############################################################################
# Object locations before prefill
##############################################################################

print("\n" + "="*60)
print("OBJECT LOCATIONS — BEFORE PREFILL")
print("="*60)
where_is("input_ids", inputs['input_ids'])
where_is("attention_mask", inputs.get('attention_mask'))
first_layer = list(model.parameters())[0]
where_is("model weights (first layer)", first_layer)

##############################################################################
# PREFILL
##############################################################################

current_phase = 'prefill'
print("\n" + "="*60)
print("PREFILL PHASE")
print("="*60)

torch.cuda.reset_peak_memory_stats()
prefill_start = time.perf_counter()

with torch.no_grad():
    outputs = model(**inputs, use_cache=True)

torch.cuda.synchronize()
prefill_end = time.perf_counter()

prefill_time    = prefill_end - prefill_start
prefill_peak_gb = torch.cuda.max_memory_allocated() / 1024**3

print(f"  Time:            {prefill_time:.4f} sec")
print(f"  Peak GPU memory: {prefill_peak_gb:.3f} GB")
print(f"  Tokens/sec:      {input_length/prefill_time:.1f} tokens/sec (input processing rate)")

##############################################################################
# Object locations after prefill
##############################################################################

print("\n" + "="*60)
print("OBJECT LOCATIONS — AFTER PREFILL")
print("="*60)

past_key_values = outputs.past_key_values
next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)

where_is("next_token", next_token)
where_is("logits", outputs.logits)

# KV cache — show first layer
# Handle both old tuple format and new DynamicCache format

# Access KV cache via .layers
cache_layers = past_key_values.layers
num_layers = len(cache_layers)

kv_layer_0_k = cache_layers[0].keys
kv_layer_0_v = cache_layers[0].values

where_is("KV cache layer 0 — keys", kv_layer_0_k)
where_is("KV cache layer 0 — values", kv_layer_0_v)

total_kv_bytes = sum(
    layer.keys.element_size() * layer.keys.nelement() +
    layer.values.element_size() * layer.values.nelement()
    for layer in cache_layers
)
print(f"\n  Total KV cache size: {total_kv_bytes/1024**3:.4f} GB")
print(f"  KV cache layers:     {num_layers}")

##############################################################################
# GPU->CPU Transfer Tests
##############################################################################

current_phase = 'transfer_test'
print("\n" + "="*60)
print("GPU->CPU TRANSFER BENCHMARKS")
print("="*60)

timed_gpu_to_cpu(next_token, "next_token")
timed_gpu_to_cpu(outputs.logits, "logits (full)")
timed_gpu_to_cpu(kv_layer_0_k, "KV cache layer 0 K")

# Transfer full KV cache and time it
# Transfer full KV cache to CPU
# Transfer full KV cache GPU->CPU
print("\n  Transferring full KV cache to CPU...")
kv_transfer_start = time.perf_counter()
kv_cpu_keys   = [layer.keys.cpu() for layer in cache_layers]
kv_cpu_values = [layer.values.cpu() for layer in cache_layers]
torch.cuda.synchronize()
kv_transfer_end = time.perf_counter()
kv_transfer_time = kv_transfer_end - kv_transfer_start
print(f"  Full KV cache GPU->CPU | {total_kv_bytes/1024**2:.2f} MB | {kv_transfer_time*1000:.3f} ms | {(total_kv_bytes/1024**2)/kv_transfer_time:.2f} MB/s")

# Transfer back to GPU
print("\n  Transferring full KV cache back to GPU...")
kv_back_start = time.perf_counter()
for i, layer in enumerate(cache_layers):
    layer.keys   = kv_cpu_keys[i].cuda()
    layer.values = kv_cpu_values[i].cuda()
torch.cuda.synchronize()
kv_back_end = time.perf_counter()
print(f"  Full KV cache CPU->GPU | {total_kv_bytes/1024**2:.2f} MB | {(kv_back_end-kv_back_start)*1000:.3f} ms | {(total_kv_bytes/1024**2)/(kv_back_end-kv_back_start):.2f} MB/s")

##############################################################################
# DECODE
##############################################################################

current_phase = 'decode'
print("\n" + "="*60)
print("DECODE PHASE")
print("="*60)

decode_tokens  = []
decode_times   = []
torch.cuda.reset_peak_memory_stats()
decode_start   = time.perf_counter()

for i in range(MAX_NEW_TOKENS):
    step_start = time.perf_counter()

    with torch.no_grad():
        step_out = model(
            input_ids=next_token,
            past_key_values=past_key_values,
            use_cache=True
        )

    past_key_values = step_out.past_key_values
    next_token      = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    decode_tokens.append(next_token)

    step_end = time.perf_counter()
    decode_times.append(step_end - step_start)

torch.cuda.synchronize()
decode_end      = time.perf_counter()
decode_total    = decode_end - decode_start
decode_peak_gb  = torch.cuda.max_memory_allocated() / 1024**3

avg_step  = sum(decode_times) / len(decode_times)
tps       = MAX_NEW_TOKENS / decode_total

print(f"  Total time:        {decode_total:.4f} sec")
print(f"  Tokens/sec:        {tps:.2f}")
print(f"  Avg per token:     {avg_step*1000:.2f} ms")
print(f"  Peak GPU memory:   {decode_peak_gb:.3f} GB")

##############################################################################
# Object locations after decode
##############################################################################

print("\n" + "="*60)
print("OBJECT LOCATIONS — AFTER DECODE")
print("="*60)

generated_ids = torch.cat(decode_tokens, dim=1)
where_is("generated_ids (GPU)", generated_ids)

print("\n  Transferring generated tokens GPU->CPU...")
cpu_ids = timed_gpu_to_cpu(generated_ids, "generated_ids")
where_is("generated_ids (CPU)", cpu_ids)

decoded_text = tokenizer.decode(cpu_ids[0], skip_special_tokens=True)
print(f"\n  Generated text preview: {decoded_text[:100]}...")

##############################################################################
# Stop sampler and print phase statistics
##############################################################################

sampling = False
time.sleep(0.2)

print("\n" + "="*60)
print("PHASE STATISTICS (from continuous sampling)")
print("="*60)

phases = ['loading', 'transfer', 'prefill', 'decode']

for phase in phases:
    phase_samples = [s for s in samples if s['phase'] == phase]
    if not phase_samples:
        continue
    avg_gpu  = sum(s['gpu_util'] for s in phase_samples) / len(phase_samples)
    avg_cpu  = sum(s['cpu_util'] for s in phase_samples) / len(phase_samples)
    avg_pwr  = sum(s['power_w']  for s in phase_samples) / len(phase_samples)
    peak_gpu = max(s['gpu_util'] for s in phase_samples)
    peak_pwr = max(s['power_w']  for s in phase_samples)
    duration = len(phase_samples) * 0.1

    print(f"\n  Phase: {phase.upper()}")
    print(f"    Duration:        {duration:.1f} sec")
    print(f"    Avg GPU util:    {avg_gpu:.1f}%")
    print(f"    Peak GPU util:   {peak_gpu:.1f}%")
    print(f"    Avg CPU util:    {avg_cpu:.1f}%")
    print(f"    Avg power:       {avg_pwr:.2f} W")
    print(f"    Peak power:      {peak_pwr:.2f} W")

##############################################################################
# Summary table
##############################################################################

prefill_samples = [s for s in samples if s['phase'] == 'prefill']
decode_samples  = [s for s in samples if s['phase'] == 'decode']

print("\n" + "="*60)
print("PREFILL vs DECODE COMPARISON")
print("="*60)
print(f"  {'Metric':25s} {'Prefill':>12s} {'Decode':>12s}")
print(f"  {'-'*50}")

if prefill_samples and decode_samples:
    metrics = [
        ('Duration (sec)',
            f"{prefill_time:.3f}",
            f"{decode_total:.3f}"),
        ('Avg GPU util (%)',
            f"{sum(s['gpu_util'] for s in prefill_samples)/len(prefill_samples):.1f}",
            f"{sum(s['gpu_util'] for s in decode_samples)/len(decode_samples):.1f}"),
        ('Avg CPU util (%)',
            f"{sum(s['cpu_util'] for s in prefill_samples)/len(prefill_samples):.1f}",
            f"{sum(s['cpu_util'] for s in decode_samples)/len(decode_samples):.1f}"),
        ('Avg power (W)',
            f"{sum(s['power_w'] for s in prefill_samples)/len(prefill_samples):.2f}",
            f"{sum(s['power_w'] for s in decode_samples)/len(decode_samples):.2f}"),
        ('Peak GPU mem (GB)',
            f"{prefill_peak_gb:.3f}",
            f"{decode_peak_gb:.3f}"),
        ('Tokens/sec',
            f"{input_length/prefill_time:.1f}",
            f"{tps:.2f}"),
    ]
    for name, p_val, d_val in metrics:
        print(f"  {name:25s} {p_val:>12s} {d_val:>12s}")

print("\n" + "="*60)
print("DONE")
print("="*60)