import os
import torch
import numpy as np
import time
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from huggingface_hub import HfApi


# Goal
# want to see cpu and gpu utilzation between prefill and decode stage
# need to simulate GPU-> CPU memory transfers
# need to determine locaiton of objects and data (kv-cache, tensors)

#HF - update token
os.environ["HF_TOKEN"] = "censored"
api = HfApi()
print(f"Logged in user: {api.whoami()['name']}")

#GPU information
print(torch.cuda.get_device_name())
print(torch.cuda.get_device_properties('cuda:0'))

# Tensor and transferring from gpu to cpu and vice-versa
# tensor = torch.Tensor([[1,2,3], [4,5,6]])
# print(tensor.device) #defaults to cpu
# tensor = tensor.to('cuda')
# print(tensor.device)
# tensor = tensor.to('cpu')
# print(tensor.device)

# Time
# current_time = time.time()
# t1 = time.strftime("%H:%M:%S", time.localtime(current_time))
# ms = int((current_time % 1)*1000)
# print(f"starting at {t1}.{ms:03d}")

# Power draw
# power = torch.cuda.power_draw()
# print(f"{power} MilliWatts")

# CONFIG
PROMPT = (
    "What are the top 5 coolest places to hike, backpack, or bikepack "
    "within 5 hours of Pittsburgh. Provide relative difficulties and pros and cons."
)

MODEL_ID  = "meta-llama/Llama-3.1-8B"
MAX_NEW_TOKENS = 100
TRANSFER_EVERY_N_STEPS = 10 #simulate KV-cache offload every N decode steps

# To reduce the size of the model to fit in GPU
USE_4BIT = True
quant_config = BitsAndBytesConfig(
  load_in_4bit=True,
  bnb_4bit_quant_type="nf4",
  bnb_4bit_compute_dtype=torch.bfloat16,
  bnb_4bit_use_double_quant=True,
)

def tensor_locations(past_key_values, label = ""):
  #prints device + memory footprint of the KV cache
  if past_key_values is None:
    print(f"[{label}] KV cache is None")
    return
  num_layers =  len(past_key_values)
  k0, v0 = past_key_values[0]
  size = sum(
    k.element_size() * k.nelement() + v.element_size() * v.nelement()
    for (k,v) in past_key_values
  )
  print(
    f"[{label}] KV cache: {num_layers} layers, key_shape {tuple(k0.shape)}, size={size/1e6:.1f}MB"
  )
  
def measure_transfer(past_key_values, direction: str):
  torch.cuda.synchronize()
  start = time.time()
  
  if direction == "to_cpu":
    moved = tuple(
      (k.to("cpu", non_blocking = False), v.to("cpu", non_blocking=False))
      for(k,v) in past_key_values
    )
  elif direction == "to_gpu":
    moved = tuple(
      (k.to("cuda", non_blocking = False), v.to("cuda", non_blocking = False))
      for (k,v) in past_key_values
    )
  else:
    raise ValueError(direction)
  
  torch.cuda.synchronize()
  elapsed = time.time() - start
  return moved, elapsed
   
def main():
  tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
  # check for padding token (ensures all input sequences are same length)
  if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
  tokenizer.padding_side = "left"
 
  # load model
  model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quant_config if USE_4BIT else None,
    torch_dtype=torch.bfloat16 if not USE_4BIT else None,
    device_map = "auto", #fills all space on gpu first, then the cpu, then the HDD.
  )
  model.eval() #testing model


  # tokenize input
  inputs = tokenizer(
    PROMPT,
    return_tensors="pt",  #formats tensors as PyTorch tensors
    padding = True,
    truncation = True,    # False -> no text cut, True->fits tokens to max_length
    #max_length param can be here, omission leads to default length defined by model
  ).to(model.device)

  stage_events = []
  
  # PREFILL
  t0 = time.time()
  with torch.no_grad():
    outputs = model(**inputs, use_cache = True)
  torch.cuda.synchronize()
  t1 = time.time()
  
  stage_events.append(("prefill", t0, t1))
  past_key_values = outputs.past_key_values
  next_token_logits = outputs.logits[:, -1, :]
  generated = inputs["input_ids"]
  tensor_locations(past_key_values, label = "after prefill")
  print(f"Prefill took{t1-t0:.4f}s for {generated.shape[-1]} prompt tokens")
  
  # DECODE  
  t0 = time.time()
  
  for step in range(MAX_NEW_TOKENS):
    next_token = torch.argmax(next_token_logits, dim=-1, keepdim = True)
    generated = torch.cat([generated, next_token], dim = -1)
    
    if next_token.item() == tokenizer.eos_token_id:
      break
    
    # Simulates a GPU->CPU->GPU offload of the KV cache
    if step > 0 and step % TRANSFER_EVERY_N_STEPS == 0:
      
      past_key_values, t_to_cpu = measure_transfer(past_key_values, "to_cpu")
      
      past_key_values, t_to_gpu = measure_transfer(past_key_values, "to_gpu")
    
    with torch.no_grad():
      step_out = model(
        input_ids = next_token,
        past_key_values = past_key_values,
        use_cache = True,
      )
    past_key_values   = step_out.past_key_values
    next_token_logits = step_out.logits[:, -1, :]
  
  torch.cuda.synchronize()
  t1 = time.time()
  stage_events.append(("decode", t0, t1))

