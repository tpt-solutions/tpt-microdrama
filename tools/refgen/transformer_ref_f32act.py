"""Diagnostic reference for the FLUX.2 transformer, used only by tests.

The bf16 reference in transformer_ref.py rounds every activation to bf16. This
script runs the same call with the same inputs, but each module is widened to
float32 for its own call, so activations stay float32. The weights are bf16 in
the file, and float32 holds them exactly, so the only change is the rounding of
activations. The Rust forward pass keeps activations in float32, so it should be
closer to this output than to the bf16 one.

The full model in float32 does not fit in this machine's free RAM, so modules
are converted one at a time. Test tooling only.

Usage:
    python tools/refgen/transformer_ref_f32act.py <transformer_ref.safetensors> <out.safetensors>
"""

import sys
from pathlib import Path

import torch
from diffusers import Flux2Transformer2DModel
from safetensors.torch import load_file, save_file

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "flux2-klein-4b"


def cast(obj, dtype):
    if torch.is_tensor(obj):
        return obj.to(dtype) if obj.is_floating_point() else obj
    if isinstance(obj, (tuple, list)):
        return type(obj)(cast(o, dtype) for o in obj)
    if isinstance(obj, dict):
        return {k: cast(v, dtype) for k, v in obj.items()}
    return obj


def wrap_in_float32(module):
    """Runs `module` in float32 for one call, then returns it to bfloat16."""

    def pre(mod, args, kwargs):
        mod.float()
        return cast(args, torch.float32), cast(kwargs, torch.float32)

    def post(mod, args, kwargs, output):
        mod.to(torch.bfloat16)
        return cast(output, torch.float32)

    module.register_forward_pre_hook(pre, with_kwargs=True)
    module.register_forward_hook(post, with_kwargs=True)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ref = load_file(sys.argv[1])
    out_path = Path(sys.argv[2])

    transformer = Flux2Transformer2DModel.from_pretrained(
        MODEL_DIR / "transformer", torch_dtype=torch.bfloat16
    ).eval()

    for block in list(transformer.transformer_blocks) + list(transformer.single_transformer_blocks):
        wrap_in_float32(block)
    for name in [
        "time_guidance_embed",
        "double_stream_modulation_img",
        "double_stream_modulation_txt",
        "single_stream_modulation",
        "x_embedder",
        "context_embedder",
        "norm_out",
        "proj_out",
    ]:
        wrap_in_float32(getattr(transformer, name))

    with torch.inference_mode():
        out = transformer(
            hidden_states=ref["hidden_states"].float(),
            timestep=ref["timestep"].float(),
            guidance=None,
            encoder_hidden_states=ref["encoder_hidden_states"].float(),
            txt_ids=ref["txt_ids"],
            img_ids=ref["img_ids"],
            joint_attention_kwargs=None,
            return_dict=False,
        )[0].float()

    bf16_out = ref["output"].float()
    rel = ((out - bf16_out).pow(2).sum() / bf16_out.pow(2).sum()).sqrt().item()
    print(f"float32-activation output vs bf16 reference: relative RMS {rel:.5f}")

    save_file({"output": out.contiguous()}, str(out_path))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
