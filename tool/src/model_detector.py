import json
import os
import sys

# Simple python script just to gather model info for the monitor
def write_model_info(model_config, pid=None):
    """Call this from your inference script to give gpu-monitor model info"""
    if pid is None:
        pid = os.getpid()

    info = {
        "pid":            pid,
        "model_name":     getattr(model_config, "_name_or_path", "unknown"),
        "num_layers":     getattr(model_config, "num_hidden_layers", 0),
        "num_kv_heads":   getattr(model_config, "num_key_value_heads",
                          getattr(model_config, "num_attention_heads", 0)),
        "head_dim":       getattr(model_config, "head_dim",
                          getattr(model_config, "hidden_size", 0) //
                          max(getattr(model_config, "num_attention_heads", 1), 1)),
        "hidden_size":    getattr(model_config, "hidden_size", 0),
        "context_window": getattr(model_config, "max_position_embeddings", 0),
        "vocab_size":     getattr(model_config, "vocab_size", 0),
    }

    path = f"/tmp/gpu_monitor_model_{pid}.json"
    with open(path, "w") as f:
        json.dump(info, f)
    print(f"[gpu-monitor] model info written to {path}")