"""One-time conversion of the Wan2.1 checkpoints from PyTorch pickles (.pth) to safetensors.

Run once by hand, before the product is used. The product reads only the safetensors files
and never calls Python. Tensor names and dtypes are kept as they are in the source.

usage: python convert_pth.py <model dir>
"""

import sys
from pathlib import Path

import torch
from safetensors.torch import save_file


def convert(src: Path, dst: Path) -> None:
    sd = torch.load(src, map_location="cpu", mmap=True, weights_only=True)
    tensors = {k: v.contiguous() for k, v in sd.items()}
    save_file(tensors, str(dst), metadata={"format": "pt", "source": src.name})
    print(f"{src.name}: {len(tensors)} tensors -> {dst.name}")


if __name__ == "__main__":
    model = Path(sys.argv[1])
    convert(model / "models_t5_umt5-xxl-enc-bf16.pth", model / "models_t5_umt5-xxl-enc-bf16.safetensors")
    convert(model / "Wan2.1_VAE.pth", model / "Wan2.1_VAE.safetensors")
