"""Evaluation clips from Wan2.2 TI2V-5B through diffusers, for comparing against our Vulkan Wan2.1 pipeline.

This is an evaluation reference, not a product path: Python stays in tools/refgen, and nothing here
is shipped.

Memory: the 5B transformer (about 10 GB in bf16) is larger than the RTX 3050's 8 GB and than this
machine's free RAM, so it is loaded with accelerate: a capped share on the GPU, a capped share in
RAM, and the rest on disk. The prompt embeddings come from wan22_text_embeds.py, so the 11 GB text
encoder is never loaded here.

Usage:
    C:/Users/phill/.venvs/tpt-refgen/Scripts/python.exe tools/refgen/wan22_ti2v_ref.py \
        --model E:/tpt-models-ref/Wan2.2-TI2V-5B-Diffusers --embeds E:/tpt-models-ref/clips/embeds.pt \
        --out E:/tpt-models-ref/clips --width 704 --height 1280 --frames 33 --steps 30 --seed 1
"""

import argparse
import os

import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

from wan22_loader import load_transformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--embeds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=704)
    ap.add_argument("--height", type=int, default=1280)
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--only", type=int, default=0, help="render only prompt N (1-based); 0 means all")
    ap.add_argument("--gpu-gib", type=float, default=3.5)
    ap.add_argument("--cpu-gib", type=float, default=1.5)
    ap.add_argument("--offload-dir", default="E:/tpt-models-ref/offload")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.offload_dir, exist_ok=True)

    embeds = torch.load(args.embeds)
    tr_dir = os.path.join(args.model, "transformer")
    transformer, tiers = load_transformer(
        tr_dir,
        offload_dir=os.path.join(args.offload_dir, "transformer"),
        gpu_bytes=int(args.gpu_gib * 2**30),
        cpu_bytes=int(args.cpu_gib * 2**30),
    )
    print("block tiers:", {t: sum(1 for v in tiers.values() if v == t) for t in ("gpu", "cpu", "disk")}, flush=True)
    vae = AutoencoderKLWan.from_pretrained(os.path.join(args.model, "vae"), dtype=torch.float32).to("cuda")

    # No text encoder: the prompt embeddings are supplied directly.
    pipe = WanPipeline.from_pretrained(
        args.model, transformer=transformer, vae=vae, text_encoder=None, tokenizer=None, dtype=torch.bfloat16
    )

    names = ["p1", "p2", "p3"] if args.only == 0 else [f"p{args.only}"]
    for name in names:
        k = int(name[1:])
        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        frames = pipe(
            prompt_embeds=embeds[name].to("cuda", torch.bfloat16),
            negative_prompt_embeds=embeds["negative"].to("cuda", torch.bfloat16),
            height=args.height,
            width=args.width,
            num_frames=args.frames,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            generator=gen,
            output_type="np",
        ).frames[0]
        path = os.path.join(args.out, f"p{k}_ti2v5b_{args.width}x{args.height}.mp4")
        export_to_video(frames, path, fps=args.fps)
        print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
