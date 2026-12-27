"""End-to-end reference for the FLUX.2 klein 4B pipeline, used only by tests.

Runs diffusers' Flux2KleinPipeline with fixed initial noise and a fixed prompt, and saves
the noise and the decoded image. The Rust pipeline is checked against it. The pipeline runs
on the GPU with model CPU offload (bf16), since all components together do not fit in RAM.

Usage:
    python tools/refgen/pipeline_ref.py "<prompt>" <height> <width> <steps> <seed> <out.safetensors>
"""

import sys
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from safetensors.torch import save_file

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "flux2-klein-4b"


def main() -> None:
    if len(sys.argv) != 7:
        sys.exit(__doc__)
    prompt, height, width, steps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    out_path = Path(sys.argv[6])

    # Packed-latent grid: the VAE compresses 8x and the transformer packs 2x2 patches.
    gh, gw = height // 16, width // 16
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn((1, 128, gh, gw), generator=gen, dtype=torch.float32)

    pipe = Flux2KleinPipeline.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    with torch.inference_mode():
        image = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=1.0,
            latents=noise,
            output_type="pt",
        ).images
    image = image.float().contiguous()
    save_file(
        {"noise": noise.contiguous(), "image": image},
        str(out_path),
        metadata={"prompt": prompt, "steps": str(steps), "seed": str(seed),
                  "source": "diffusers Flux2KleinPipeline, bf16, GPU with model CPU offload"},
    )
    print(f"wrote {out_path}: image {tuple(image.shape)}, range [{image.min():.3f}, {image.max():.3f}]")


if __name__ == "__main__":
    main()
