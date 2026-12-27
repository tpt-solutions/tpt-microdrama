"""Reference output for the FLUX.2 VAE decoder, used only by tests.

Takes the packed transformer output from the transformer reference (a realistic
latent), applies the pipeline's own steps before decoding (unpack to a grid,
batch-norm denormalisation, unpatchify), and decodes with diffusers'
AutoencoderKLFlux2 in float32. Unlike the transformer, the VAE fits in float32
here, so the reference has no bf16 rounding. The Rust decoder is checked against
it. Test tooling only.

Usage:
    python tools/refgen/vae_ref.py <transformer_ref.safetensors> <out.safetensors>
"""

import sys
from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from safetensors.torch import load_file, save_file

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "flux2-klein-4b"


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    tref = load_file(sys.argv[1])
    out_path = Path(sys.argv[2])

    # The transformer reference output is the packed latent: (1, 256 tokens, 128 channels)
    # for a 256x256 image, so the grid is 16x16. Unpack to (1, 128, 16, 16).
    packed = tref["output"].float()
    grid = 16
    latents = packed.reshape(1, grid, grid, 128).permute(0, 3, 1, 2).contiguous()

    vae = AutoencoderKLFlux2.from_pretrained(MODEL_DIR / "vae", torch_dtype=torch.float32).eval()

    # Pipeline steps before decode: batch-norm denormalisation, then unpatchify.
    mean = vae.bn.running_mean.view(1, -1, 1, 1).float()
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1).float() + vae.config.batch_norm_eps)
    latents = latents * std + mean
    latents = Flux2KleinPipeline._unpatchify_latents(latents)  # (1, 32, 32, 32)

    with torch.inference_mode():
        image = vae.decode(latents, return_dict=False)[0].float()

    if not torch.isfinite(image).all():
        sys.exit("VAE output contains NaN or inf")

    save_file(
        {
            "latents": latents.contiguous(),
            "bn_mean": mean.reshape(-1).contiguous(),
            "bn_var": vae.bn.running_var.float().contiguous(),
            "image": image.contiguous(),
        },
        str(out_path),
        metadata={"source": "diffusers AutoencoderKLFlux2, float32, CPU"},
    )
    print(f"wrote {out_path}: latents {tuple(latents.shape)}, image {tuple(image.shape)}, "
          f"range [{image.min():.3f}, {image.max():.3f}]")


if __name__ == "__main__":
    main()
