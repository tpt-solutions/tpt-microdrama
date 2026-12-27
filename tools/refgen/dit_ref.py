"""PyTorch reference for the Wan2.1 T2V 1.3B diffusion transformer, float32, for test comparisons.

Mirrors Wan's native forward pass (wan/modules/model.py, t2v): sinusoidal time embedding,
text embedding (GELU tanh), 30 blocks of adaLN self-attention with RMS q/k norms over the full
width, 3D rotary embedding over (frames, height, width) with 22/21/21 complex channels, cross
attention to all 512 text keys (no mask: Wan pads the context with zero rows), gated GELU-free
FFN, and the adaLN head. Weights are rounded to bf16 first, as Wan runs in bf16, so the
comparison isolates the arithmetic.

usage: python dit_ref.py <model dir> <t5 refs .safetensors> <out.safetensors> <F> <H> <W> <t>
Writes the latent and the predicted noise, [16, F, H, W] each.
"""

import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

DIM, HEADS, HD, FFN, LAYERS, EPS = 1536, 12, 128, 8960, 30, 1e-6
C_IN = 16


def bf16_round(t):
    return t.to(torch.bfloat16).float()


def load_weights(path):
    return {k: bf16_round(v) for k, v in load_file(path).items()}


def sinusoid(t):
    half = 128
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float64) / half)
    arg = float(t) * freqs
    return torch.cat([torch.cos(arg), torch.sin(arg)]).float()[None]


def layer_norm(x, w=None, b=None):
    y = torch.nn.functional.layer_norm(x, (x.shape[-1],), eps=EPS)
    if w is not None:
        y = y * w + b
    return y


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope_tables(F, H, W):
    """cos/sin for each token (f, h, w), complex channels 22 (frames) + 21 (height) + 21 (width)."""
    def axis(dim, n):
        inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
        return torch.outer(torch.arange(n, dtype=torch.float64), inv)  # [n, dim/2]
    ang_f = axis(44, F)
    ang_h = axis(42, H)
    ang_w = axis(42, W)
    grid = []
    for f in range(F):
        for h in range(H):
            for w in range(W):
                grid.append(torch.cat([ang_f[f], ang_h[h], ang_w[w]]))
    ang = torch.stack(grid)  # [L, 64]
    cos = torch.repeat_interleave(torch.cos(ang), 2, dim=-1).float()
    sin = torch.repeat_interleave(torch.sin(ang), 2, dim=-1).float()
    return cos, sin


def apply_rope(x, cos, sin):
    # x: [L, heads, hd]; pairs (x[2j], x[2j+1]) rotated by the complex angle.
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    c = cos[:, None, 0::2]
    s = sin[:, None, 0::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x1 * c + x0 * s
    return out


def attention(q, k, v):
    # q: [Lq, heads, hd], k/v: [Lk, heads, hd]; scale 1/sqrt(hd).
    scores = torch.einsum("ihc,jhc->hij", q, k) / math.sqrt(HD)
    p = torch.softmax(scores, dim=-1)
    return torch.einsum("hij,jhc->ihc", p, v).reshape(q.shape[0], DIM)


def patchify(x):
    # x: [16, F, H, W] -> tokens [L, 64] with feature index c * 4 + i * 2 + j (Conv3d weight order).
    C, F, H, W = x.shape
    t = x.reshape(C, F, H // 2, 2, W // 2, 2).permute(1, 2, 4, 0, 3, 5)  # f, h', w', c, i, j
    return t.reshape(F * (H // 2) * (W // 2), C * 4)


def unpatchify(tok, F, H, W):
    # tokens [L, 64] with feature index (i * 2 + j) * 16 + c -> [16, F, H, W].
    t = tok.reshape(F, H // 2, W // 2, 2, 2, C_IN).permute(5, 0, 1, 3, 2, 4)  # c, f, h', i, w', j
    return t.reshape(C_IN, F, H, W)


def forward(w, x, t, ctx):
    F, H, W = x.shape[1:]
    tok = patchify(x) @ w["patch_embedding.weight"].reshape(DIM, -1).T + w["patch_embedding.bias"]
    # Time embedding.
    e = sinusoid(t) @ w["time_embedding.0.weight"].T + w["time_embedding.0.bias"]
    e = torch.nn.functional.silu(e) @ w["time_embedding.2.weight"].T + w["time_embedding.2.bias"]
    e0 = (torch.nn.functional.silu(e) @ w["time_projection.1.weight"].T + w["time_projection.1.bias"]).reshape(6, DIM)
    # Text embedding (padded rows are zeros in ctx, and stay so through the linear layers' input).
    c = ctx @ w["text_embedding.0.weight"].T + w["text_embedding.0.bias"]
    c = torch.nn.functional.gelu(c, approximate="tanh") @ w["text_embedding.2.weight"].T + w["text_embedding.2.bias"]
    cos, sin = rope_tables(F, H // 2, W // 2)
    L = tok.shape[0]
    x = tok
    for b in range(LAYERS):
        p = f"blocks.{b}."
        mod = w[p + "modulation"][0] + e0  # [6, DIM]
        sh1, sc1, g1, sh2, sc2, g2 = mod
        y = layer_norm(x) * (1 + sc1) + sh1
        q = rms(y @ w[p + "self_attn.q.weight"].T + w[p + "self_attn.q.bias"], w[p + "self_attn.norm_q.weight"])
        k = rms(y @ w[p + "self_attn.k.weight"].T + w[p + "self_attn.k.bias"], w[p + "self_attn.norm_k.weight"])
        v = y @ w[p + "self_attn.v.weight"].T + w[p + "self_attn.v.bias"]
        q = apply_rope(q.reshape(L, HEADS, HD), cos, sin)
        k = apply_rope(k.reshape(L, HEADS, HD), cos, sin)
        a = attention(q, k, v.reshape(L, HEADS, HD)) @ w[p + "self_attn.o.weight"].T + w[p + "self_attn.o.bias"]
        x = x + a * g1
        # Cross attention to the 512 text keys, no mask.
        y = layer_norm(x, w[p + "norm3.weight"], w[p + "norm3.bias"])
        q = rms(y @ w[p + "cross_attn.q.weight"].T + w[p + "cross_attn.q.bias"], w[p + "cross_attn.norm_q.weight"])
        k = rms(c @ w[p + "cross_attn.k.weight"].T + w[p + "cross_attn.k.bias"], w[p + "cross_attn.norm_k.weight"])
        v = c @ w[p + "cross_attn.v.weight"].T + w[p + "cross_attn.v.bias"]
        a = attention(q.reshape(L, HEADS, HD), k.reshape(-1, HEADS, HD), v.reshape(-1, HEADS, HD))
        x = x + a @ w[p + "cross_attn.o.weight"].T + w[p + "cross_attn.o.bias"]
        # Feed-forward.
        y = layer_norm(x) * (1 + sc2) + sh2
        f = torch.nn.functional.gelu(y @ w[p + "ffn.0.weight"].T + w[p + "ffn.0.bias"], approximate="tanh")
        f = f @ w[p + "ffn.2.weight"].T + w[p + "ffn.2.bias"]
        x = x + f * g2
    # Head.
    hm = w["head.modulation"][0] + e
    sh, sc = hm[0], hm[1]
    y = layer_norm(x) * (1 + sc) + sh
    out = y @ w["head.head.weight"].T + w["head.head.bias"]
    return unpatchify(out, F, H, W)


if __name__ == "__main__":
    model, refs, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    F, H, W, t = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
    w = load_weights(model / "diffusion_pytorch_model.safetensors")
    gen = torch.Generator().manual_seed(7)
    x = bf16_round(torch.randn(C_IN, F, H, W, generator=gen))
    ctx_all = load_file(refs)["prompt0"]  # [512, 4096], zero rows past the prompt
    with torch.no_grad():
        pred = forward(w, x, t, ctx_all)
    save_file({"latent": x.contiguous(), "pred": pred.contiguous(), "context": ctx_all.contiguous()}, str(out))
    print("pred", tuple(pred.shape), "mean abs", pred.abs().mean().item())
