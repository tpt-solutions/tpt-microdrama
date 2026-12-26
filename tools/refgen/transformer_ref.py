"""Reference output for one FLUX.2 klein 4B transformer forward pass, used only by tests.

Builds fixed-seed latents with the pipeline's own packing and ID helpers, runs
one transformer call exactly as the pipeline does (timestep divided by 1000,
no guidance, prompt embeddings from the text-encoder reference), and writes
inputs and output to a safetensors file. The Rust implementation is checked
against this file. Test tooling only.

Usage:
    python tools/refgen/transformer_ref.py <text_encoder_ref.safetensors> <out.safetensors>

Runs on the CPU in bf16 because the transformer (7.75 GB) plus activations
does not fit in 8 GB of VRAM alongside anything else.
"""

import sys
from pathlib import Path

import torch
from diffusers import Flux2Transformer2DModel
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from safetensors.torch import load_file, save_file

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "flux2-klein-4b"
HEIGHT = WIDTH = 256  # pixels; latents are 16x16 after the VAE's 8x compression
TIMESTEP = 500  # the pipeline passes timestep / 1000 to the transformer
SEED = 1234


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    text_ref = load_file(sys.argv[1])
    out_path = Path(sys.argv[2])
    prompt_embeds = text_ref["prompt_embeds"].to(torch.bfloat16)  # (1, 512, 7680)

    transformer = Flux2Transformer2DModel.from_pretrained(
        MODEL_DIR / "transformer", torch_dtype=torch.bfloat16
    ).eval()

    # Latent shape as the pipeline's prepare_latents computes it: 128 channels
    # at 16x16 (before packing into 256 tokens of width 128).
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    latent_shape = (1, 32 * 4, HEIGHT // 16, WIDTH // 16)
    latents = torch.randn(latent_shape, generator=gen, dtype=torch.float32)

    latent_ids = Flux2KleinPipeline._prepare_latent_ids(latents)
    packed = Flux2KleinPipeline._pack_latents(latents).to(torch.bfloat16)
    text_ids = Flux2KleinPipeline._prepare_text_ids(prompt_embeds)
    timestep = torch.tensor([TIMESTEP / 1000], dtype=torch.bfloat16)

    with torch.inference_mode():
        out = transformer(
            hidden_states=packed,
            timestep=timestep,
            guidance=None,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_ids,
            joint_attention_kwargs=None,
            return_dict=False,
        )[0]

    if not torch.isfinite(out.float()).all():
        sys.exit("transformer output contains NaN or inf")

    save_file(
        {
            "hidden_states": packed.float().contiguous(),
            "encoder_hidden_states": prompt_embeds.float().contiguous(),
            "img_ids": latent_ids.to(torch.int64).contiguous(),
            "txt_ids": text_ids.to(torch.int64).contiguous(),
            "timestep": timestep.float().contiguous(),
            "output": out.float().contiguous(),
        },
        str(out_path),
        metadata={
            "height": str(HEIGHT),
            "width": str(WIDTH),
            "timestep": str(TIMESTEP),
            "seed": str(SEED),
            "source": "diffusers Flux2Transformer2DModel, bf16 on CPU",
        },
    )
    print(f"wrote {out_path}: tokens {tuple(packed.shape)}, output {tuple(out.shape)}, "
          f"std {out.float().std():.4f}")


if __name__ == "__main__":
    main()
