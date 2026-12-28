"""Loads a diffusers WanTransformer3DModel one tensor at a time, for a machine with little free RAM.

from_pretrained reads whole ~5 GB shards into RAM, which fails here. This reads one tensor at a time
and sorts each into three tiers in the order the checkpoint lists them:

- gpu:  stays on the GPU.
- cpu:  stays in RAM, copied to the GPU only while its block runs.
- disk: saved to a folder, read back to the GPU only while its block runs.

Blocks with cpu or disk weights are moved on a forward pre-hook and released on a forward hook, so
only one such block is on the GPU at a time. Blocks on the GPU stay there.
"""

import json
import os

import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from diffusers import WanTransformer3DModel
from safetensors import safe_open


def load_transformer(tr_dir, offload_dir, gpu_bytes, cpu_bytes, device="cuda"):
    os.makedirs(offload_dir, exist_ok=True)
    cfg = WanTransformer3DModel.load_config(tr_dir)
    with init_empty_weights():
        model = WanTransformer3DModel.from_config(cfg)
    model.to(torch.bfloat16)

    index = json.load(open(os.path.join(tr_dir, "diffusion_pytorch_model.safetensors.index.json")))
    weight_map = index["weight_map"]
    tiers = {}
    used = {"gpu": 0, "cpu": 0}
    block_tier = {}  # module prefix -> "gpu" / "cpu" / "disk", for hooks

    # Place each tensor, in checkpoint order. Blocks are kept whole in one tier.
    for shard in sorted(set(weight_map.values())):
        with safe_open(os.path.join(tr_dir, shard), framework="pt", device="cpu") as f:
            for name in f.keys():
                if name not in weight_map:
                    continue
                t = f.get_tensor(name).to(torch.bfloat16)
                if name.startswith("blocks."):
                    key = ".".join(name.split(".")[:2])
                    if key not in block_tier:
                        size = t.numel() * 2
                        if used["gpu"] + size <= gpu_bytes:
                            block_tier[key] = "gpu"
                        elif used["cpu"] + size <= cpu_bytes:
                            block_tier[key] = "cpu"
                        else:
                            block_tier[key] = "disk"
                    tier = block_tier[key]
                else:
                    tier = "gpu"  # embeddings and the output head always stay on the GPU
                if tier == "gpu":
                    set_module_tensor_to_device(model, name, device, value=t)
                    used["gpu"] += t.numel() * 2
                elif tier == "cpu":
                    set_module_tensor_to_device(model, name, "cpu", value=t)
                    used["cpu"] += t.numel() * 2
                else:
                    torch.save(t, os.path.join(offload_dir, name + ".pt"))
                    set_module_tensor_to_device(model, name, "meta")
                    tiers.setdefault(key, []).append(name)
                del t

    # Buffers (the rotary tables) are small; they go to the GPU with the rest of the non-block weights.
    for name, buf in model.named_buffers():
        if buf.device.type != device:
            set_module_tensor_to_device(model, name, device, value=buf.to(device))

    def make_hooks(key):
        names = tiers.get(key, [])
        if block_tier.get(key) == "gpu":
            return
        module = model.get_submodule(key)

        def pre(_module, _args):
            for name in names:
                t = torch.load(os.path.join(offload_dir, name + ".pt"), map_location=device)
                set_module_tensor_to_device(model, name, device, value=t)
            if block_tier.get(key) == "cpu":
                for name, p in module.named_parameters():
                    set_module_tensor_to_device(model, key + "." + name, device, value=p.to(device))

        def post(_module, _args, _out):
            for name in names:
                set_module_tensor_to_device(model, name, "meta")
            if block_tier.get(key) == "cpu":
                for name, p in module.named_parameters():
                    set_module_tensor_to_device(model, key + "." + name, "cpu", value=p.to("cpu"))

        module.register_forward_pre_hook(pre)
        module.register_forward_hook(post)

    for key in block_tier:
        if key.startswith("blocks."):
            make_hooks(key)
    return model, {k: v for k, v in block_tier.items()}
