"""Reference output for the FLUX.2 klein 4B text encoder, used only by tests.

Runs diffusers' own prompt encoding (Qwen3 chat template, layers 9, 18 and 27
stacked, padded to 512 tokens) on the CPU and writes the token ids, the
attention mask and the resulting prompt embeddings. The Rust side checks its
tokenizer and encoder against this file. This is test tooling, not part of
the product.

Usage:
    python tools/refgen/text_encoder_ref.py "<prompt>" <out.safetensors>

The CPU is used because the bf16 text encoder (about 8 GB) does not fit next
to anything else on an 8 GB GPU.
"""

import sys
from pathlib import Path

import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from safetensors.torch import save_file
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "flux2-klein-4b"
MAX_LEN = 512
LAYERS = (9, 18, 27)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    prompt, out_path = sys.argv[1], Path(sys.argv[2])

    tokenizer = Qwen2TokenizerFast.from_pretrained(MODEL_DIR / "tokenizer")
    text_encoder = Qwen3ForCausalLM.from_pretrained(
        MODEL_DIR / "text_encoder", torch_dtype=torch.bfloat16
    ).eval()

    # Same chat-template tokenisation the pipeline performs, so the ids can be compared.
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    enc = tokenizer(
        text, return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_LEN
    )

    with torch.inference_mode():
        embeds = Flux2KleinPipeline._get_qwen3_prompt_embeds(
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            prompt=prompt,
            device=torch.device("cpu"),
            dtype=torch.float32,
            max_sequence_length=MAX_LEN,
            hidden_states_layers=list(LAYERS),
        )

    if not torch.isfinite(embeds).all():
        sys.exit("reference embeddings contain NaN or inf")

    save_file(
        {
            "input_ids": enc["input_ids"].to(torch.int64).contiguous(),
            "attention_mask": enc["attention_mask"].to(torch.int64).contiguous(),
            "prompt_embeds": embeds.contiguous(),
        },
        str(out_path),
        metadata={
            "prompt": prompt,
            "layers": ",".join(str(k) for k in LAYERS),
            "max_length": str(MAX_LEN),
            "source": "diffusers Flux2KleinPipeline._get_qwen3_prompt_embeds",
        },
    )
    real = int(enc["attention_mask"].sum())
    print(f"wrote {out_path}: embeds {tuple(embeds.shape)}, {real} real tokens, "
          f"std {embeds.float().std():.4f}")


if __name__ == "__main__":
    main()
