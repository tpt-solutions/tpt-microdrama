"""PyTorch reference for the Wan2.1 umT5-XXL text encoder, float32, for test comparisons only.

Mirrors Wan's T5 encoder: RMS layer norms (no mean, no bias), bias-free q/k/v/o projections
with no 1/sqrt(d) scale, a per-block bidirectional relative position bias, gated-GELU (tanh)
feed-forward, padded keys masked, and output rows past the prompt length set to zero.

usage: python t5_ref.py <model dir> <out.safetensors> <prompt> [<prompt> ...]
Writes the hidden states [len(prompts), 512, 4096] and the token counts.
"""

import math
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

TEXT_LEN = 512
DIM = 4096
HEADS = 64
HEAD_DIM = 64
BUCKETS = 32
MAX_DIST = 128
EPS = 1e-6


def rms_norm(x, w):
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + EPS)) * w


def gelu_tanh(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))


def relative_buckets(lq, lk):
    rel = torch.arange(lk)[None, :] - torch.arange(lq)[:, None]  # key minus query
    n = BUCKETS // 2
    ret = (rel > 0).long() * n
    rel = rel.abs()
    max_exact = n // 2
    small = rel < max_exact
    large = max_exact + (torch.log(rel.float().clamp(min=1) / max_exact) / math.log(MAX_DIST / max_exact) * (n - max_exact)).long()
    large = large.clamp(max=n - 1)
    return ret + torch.where(small, rel, large)


def encode(sd, ids, valid):
    """ids: [TEXT_LEN] token ids (padded), valid: number of real tokens."""
    x = sd["token_embedding.weight"][ids].float()[None]  # [1, L, D]
    buckets = relative_buckets(TEXT_LEN, TEXT_LEN)
    mask = torch.zeros(TEXT_LEN, dtype=torch.float32)
    mask[valid:] = float("-inf")
    layer = 0
    while f"blocks.{layer}.attn.q.weight" in sd:
        p = f"blocks.{layer}."
        h = rms_norm(x, sd[p + "norm1.weight"].float())
        q = (h @ sd[p + "attn.q.weight"].float().T).view(1, TEXT_LEN, HEADS, HEAD_DIM)
        k = (h @ sd[p + "attn.k.weight"].float().T).view(1, TEXT_LEN, HEADS, HEAD_DIM)
        v = (h @ sd[p + "attn.v.weight"].float().T).view(1, TEXT_LEN, HEADS, HEAD_DIM)
        scores = torch.einsum("binc,bjnc->bnij", q, k)
        bias = sd[p + "pos_embedding.embedding.weight"].float()[buckets]  # [L, L, HEADS]
        scores = scores + bias.permute(2, 0, 1)[None] + mask[None, None, None, :]
        attn = torch.softmax(scores, dim=-1)
        out = torch.einsum("bnij,bjnc->binc", attn, v).reshape(1, TEXT_LEN, DIM)
        x = x + out @ sd[p + "attn.o.weight"].float().T
        h = rms_norm(x, sd[p + "norm2.weight"].float())
        g = gelu_tanh(h @ sd[p + "ffn.gate.0.weight"].float().T)
        u = h @ sd[p + "ffn.fc1.weight"].float().T
        x = x + (g * u) @ sd[p + "ffn.fc2.weight"].float().T
        layer += 1
    x = rms_norm(x, sd["norm.weight"].float())[0]
    x[valid:] = 0.0
    return x


def clean(text):
    return " ".join(text.split())


if __name__ == "__main__":
    model = Path(sys.argv[1])
    out = Path(sys.argv[2])
    prompts = sys.argv[3:]
    sd = load_file(model / "models_t5_umt5-xxl-enc-bf16.safetensors")
    tok = Tokenizer.from_file(str(model / "google" / "umt5-xxl" / "tokenizer.json"))
    tensors, counts = {}, []
    for i, prompt in enumerate(prompts):
        enc = tok.encode(clean(prompt))
        ids = enc.ids[:TEXT_LEN]
        valid = len(ids)
        ids = ids + [0] * (TEXT_LEN - valid)
        counts.append(valid)
        with torch.no_grad():
            tensors[f"prompt{i}"] = encode(sd, torch.tensor(ids), valid).contiguous()
        print(f"prompt {i}: {valid} tokens")
    tensors["counts"] = torch.tensor(counts, dtype=torch.int64)
    save_file(tensors, str(out))
    print("wrote", out)
