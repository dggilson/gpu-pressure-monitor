import os
import time
import psutil
import torch
import pynvml
import transformers
from huggingface_hub import HfApi


from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from pynvml import (
    nvmlInit,
    nvmlDeviceGetHandleByIndex,
    nvmlDeviceGetMemoryInfo
)

##############################################################################
# Utility Functions
##############################################################################

nvmlInit()
gpu_handle = nvmlDeviceGetHandleByIndex(0)


def gpu_memory_gb():
    info = nvmlDeviceGetMemoryInfo(gpu_handle)
    return info.used / (1024 ** 3)


def cpu_memory_gb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 3)


def print_mem(stage):
    print(
        f"{stage:25s}"
        f" CPU={cpu_memory_gb():7.2f} GB"
        f" GPU={gpu_memory_gb():7.2f} GB"
        f" CUDA_ALLOC={torch.cuda.memory_allocated()/1024**3:7.2f} GB"
        f" CUDA_RESERVED={torch.cuda.memory_reserved()/1024**3:7.2f} GB"
    )


##############################################################################
# Configuration
##############################################################################
os.environ["HF_TOKEN"] = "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"
api = HfApi()
print(f"Logged in user: {api.whoami()['name']}")

MODEL_NAME = "meta-llama/Llama-3.1-8B"
# MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

BASE = """
Explain the differences between prefill and decode stages
in autoregressive large language model inference. Discuss memory usage,
computational complexity, and optimization strategies for each stage.
Consider how KV cache affects performance and what happens when
context length increases beyond available GPU memory..
"""

PROMPT = BASE * 50 #creating long context

MAX_NEW_TOKENS = 200

DEVICE = "cuda"

##############################################################################
# Initial Memory
##############################################################################

torch.cuda.empty_cache() # releases unused cached memory
torch.cuda.reset_peak_memory_stats()

print_mem("START")

##############################################################################
# Load Tokenizer
##############################################################################

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print_mem("TOKENIZER LOADED")

##############################################################################
# Measure Model Loading
##############################################################################

load_start = time.time()

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16, #configures n-netowkr to use 16 bit floating-point precision.
    device_map=None
    #if memory issue
    # device_map="auto",
    # load_in_4bit=True         # add this for 4-bit quantization
)

load_end = time.time()

print_mem("MODEL IN CPU")

##############################################################################
# CPU -> GPU Transfer
##############################################################################

transfer_start = time.time()

model = model.to(DEVICE)

torch.cuda.synchronize() #waits for all programs in all streams to complete.

transfer_end = time.time()

print_mem("MODEL ON GPU")

print(
    f"\nCPU->GPU Transfer Time:"
    f" {transfer_end-transfer_start:.2f} sec"
)

##############################################################################
# Tokenize
##############################################################################

inputs = tokenizer( #translates human text to numerical data that can be processed by AI models!
    PROMPT,
    return_tensors="pt"
)

print_mem("TOKENIZED")

##############################################################################
# CPU -> GPU Input Transfer
##############################################################################

input_transfer_start = time.time()

#moves input tensors from CPU memory to GPU memory
# PyTorch requires the model and its inputs to be on the same device.
inputs = { 
    k: v.to(DEVICE)
    for k, v in inputs.items()
}

torch.cuda.synchronize()

input_transfer_end = time.time()

print_mem("INPUTS ON GPU")

print(
    f"Input Transfer Time:"
    f" {input_transfer_end-input_transfer_start:.4f} sec"
)

##############################################################################
# PREFILL PHASE
##############################################################################

print("\n====================")
print("PREFILL")
print("====================")

torch.cuda.reset_peak_memory_stats()

prefill_start = time.time()

with torch.no_grad(): #dont build computation graph or store gradients

    #this is where the the embedded lookup occurs
    outputs = model(
        **inputs, #
        use_cache=True #tells model to compute and return a KV cache, for an efficient decode. 
    )

torch.cuda.synchronize()

prefill_end = time.time()

prefill_peak = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)

print_mem("AFTER PREFILL")

print(
    f"Prefill Time: {prefill_end-prefill_start:.4f} sec"
)
print(
    f"Prefill Peak GPU Memory:"
    f" {prefill_peak:.2f} GB"
)

##############################################################################
# KV CACHE
##############################################################################

#stores previously calculated KV pairs to avoid recomputation
past_key_values = outputs.past_key_values

#outputs.logits is a 3D tensor with shape [(how many sequences being processed in parallel), sequence length, (score for every possible token in the vocabulary)]
next_token = outputs.logits[:, -1, :].argmax( #specifically selects the logits at the final position (next token)
    dim=-1, #pick the highest scoring token (Greedy decoding)
    keepdim=True
)

##############################################################################
# DECODE PHASE
##############################################################################

print("\n====================")
print("DECODE")
print("====================")

decode_tokens = []

torch.cuda.reset_peak_memory_stats()

decode_start = time.time()

for _ in range(MAX_NEW_TOKENS):

    with torch.no_grad():#again turns off gradient

        #Doing a forward pass with the next token form prefill stage, using the previous kv_cache, produces logits for the next token. Returns an updated KV cache.
        outputs = model( 
            input_ids=next_token,
            past_key_values=past_key_values,
            use_cache=True
        )

    past_key_values = outputs.past_key_values

    next_token = outputs.logits[:, -1, :].argmax(
        dim=-1, #picks the index of highest scoring toekn
        keepdim=True #maintaims tensor dimension
    )

    decode_tokens.append(next_token) #adds token to output

torch.cuda.synchronize()

decode_end = time.time()

decode_peak = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)

print_mem("AFTER DECODE")

print(
    f"Decode Time: {decode_end-decode_start:.4f} sec"
)

print(
    f"Decode Peak GPU Memory:"
    f" {decode_peak:.2f} GB"
)

##############################################################################
# GPU -> CPU Transfer
##############################################################################

transfer_back_start = time.time()

#Take all the token tensors that were collected, stitch them into one sequence and bring it back to the CPU
generated_ids = torch.cat(
    decode_tokens,
    dim=1
).cpu()

transfer_back_end = time.time()

print(
    f"GPU->CPU Transfer Time:"
    f" {transfer_back_end-transfer_back_start:.6f} sec"
)

##############################################################################
# Final Statistics
##############################################################################

print("\n====================")
print("SUMMARY")
print("====================")

print(
    f"Peak GPU Allocated:"
    f" {torch.cuda.max_memory_allocated()/1024**3:.2f} GB"
)

print(
    f"Peak GPU Reserved:"
    f" {torch.cuda.max_memory_reserved()/1024**3:.2f} GB"
)

print_mem("FINAL")