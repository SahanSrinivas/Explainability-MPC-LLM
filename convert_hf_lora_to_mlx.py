"""Convert an HF PEFT LoRA adapter directory to an mlx-lm-compatible adapter directory.

HF layout:
    adapter_config.json         (PEFT format)
    adapter_model.safetensors   (keys like `base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight`)

MLX-LM layout:
    adapter_config.json         (fields: fine_tune_type, num_layers, lora_parameters{rank,scale,dropout,keys})
    adapters.safetensors        (keys like `model.layers.3.self_attn.q_proj.lora_a`, no `.weight` suffix)

Usage:
    python convert_hf_lora_to_mlx.py --src models/lora_7b --dst models/lora_7b_mlx --num-layers 28
"""
import argparse
import json
import os
import re

import mlx.core as mx
from safetensors import safe_open


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", required=True, help="HF PEFT adapter dir")
    p.add_argument("--dst", required=True, help="Output mlx-lm adapter dir")
    p.add_argument("--num-layers", type=int, default=28, help="Number of transformer layers in the base")
    args = p.parse_args()

    os.makedirs(args.dst, exist_ok=True)

    # 1) read HF config, write MLX config
    with open(os.path.join(args.src, "adapter_config.json")) as f:
        hf = json.load(f)

    # mlx-lm matches on qualified names (e.g. "self_attn.q_proj"), HF PEFT uses leaf names (e.g. "q_proj")
    hf_to_qualified = {
        "q_proj": "self_attn.q_proj", "k_proj": "self_attn.k_proj",
        "v_proj": "self_attn.v_proj", "o_proj": "self_attn.o_proj",
        "gate_proj": "mlp.gate_proj", "up_proj": "mlp.up_proj", "down_proj": "mlp.down_proj",
    }
    qualified_keys = sorted({hf_to_qualified[m] for m in hf["target_modules"]})

    mlx_cfg = {
        "fine_tune_type": "lora",
        "num_layers": args.num_layers,
        "lora_parameters": {
            "rank": int(hf["r"]),
            "scale": float(hf["lora_alpha"]) / float(hf["r"]),
            "dropout": float(hf.get("lora_dropout", 0.0)),
            "keys": qualified_keys,
        },
    }
    with open(os.path.join(args.dst, "adapter_config.json"), "w") as f:
        json.dump(mlx_cfg, f, indent=2)

    # 2) read HF weights, rename, write as MLX adapters.safetensors
    weights = {}
    with safe_open(os.path.join(args.src, "adapter_model.safetensors"), framework="pt") as f:
        for hf_key in f.keys():
            # base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight
            # -> model.layers.3.self_attn.q_proj.lora_a
            new = hf_key
            new = re.sub(r"^base_model\.model\.", "", new)
            new = new.replace("lora_A.weight", "lora_a")
            new = new.replace("lora_B.weight", "lora_b")
            import torch
            t = f.get_tensor(hf_key)
            # HF stores lora_A as (r, in), lora_B as (out, r); mlx-lm expects (in, r) and (r, out) -> transpose
            t = t.t().contiguous()
            # numpy doesn't support bfloat16; cast via float32
            weights[new] = mx.array(t.to(dtype=torch.float32).cpu().numpy()).astype(mx.bfloat16)
    mx.save_safetensors(os.path.join(args.dst, "adapters.safetensors"), weights)
    print(f"converted {len(weights)} weights -> {args.dst}")
    print(f"first 3 keys: {list(weights.keys())[:3]}")


if __name__ == "__main__":
    main()
