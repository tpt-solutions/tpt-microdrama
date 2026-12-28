"""Prompt embeddings for the Wan2.2 TI2V-5B reference, computed with the text encoder alone.

The umT5 encoder is 11 GB in bf16, more than this machine's free RAM, so it is loaded with
accelerate: the GPU gets a fixed share, and the CPU share is capped, with the rest spilled to a
folder on disk. The embeddings are saved, then the encoder is released before the transformer loads.

Usage:
    C:/Users/phill/.venvs/tpt-refgen/Scripts/python.exe tools/refgen/wan22_text_embeds.py \
        --model E:/tpt-models-ref/Wan2.2-TI2V-5B-Diffusers --out E:/tpt-models-ref/clips/embeds.pt
"""

import argparse
import os

import torch
from transformers import AutoTokenizer, UMT5EncoderModel

PROMPTS = [
    "A man in a grey suit argues with a woman at a kitchen table, warm morning light.",
    "A young woman opens a letter in a dim bedroom, her hands trembling.",
    "Two friends laugh on a sunny beach while a dog runs past them.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-gib", type=float, default=4.0)
    ap.add_argument("--cpu-gib", type=float, default=3.0)
    ap.add_argument("--offload-dir", default="E:/tpt-models-ref/offload")
    args = ap.parse_args()
    os.makedirs(args.offload_dir, exist_ok=True)

    te_dir = os.path.join(args.model, "text_encoder")
    tok = AutoTokenizer.from_pretrained(os.path.join(args.model, "tokenizer"))
    encoder = UMT5EncoderModel.from_pretrained(
        te_dir,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: f"{args.gpu_gib}GiB", "cpu": f"{args.cpu_gib}GiB"},
        offload_folder=args.offload_dir,
        low_cpu_mem_usage=True,
    )
    encoder.eval()

    out = {}
    with torch.no_grad():
        for name, text in [("negative", ""), *[(f"p{k}", p) for k, p in enumerate(PROMPTS, start=1)]]:
            ids = tok(
                [text],
                padding="max_length",
                max_length=512,
                truncation=True,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            # Only the first device of the encoder needs the inputs; accelerate moves the rest.
            first = next(encoder.parameters()).device
            hidden = encoder(ids.input_ids.to(first), ids.attention_mask.to(first)).last_hidden_state
            # Wan zeroes the padded positions, as diffusers does.
            mask = ids.attention_mask.to(hidden.device).unsqueeze(-1)
            out[name] = (hidden * mask).to(torch.bfloat16).cpu()
            print("encoded", name, tuple(out[name].shape), flush=True)

    torch.save(out, args.out)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
