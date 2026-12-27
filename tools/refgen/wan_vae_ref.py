"""PyTorch float32 reference for the Wan2.1 VAE decoder.

Mirrors Wan's `Decoder3d` (wan/modules/vae.py) on the whole latent sequence at once. Wan
decodes one latent frame at a time with a feature cache; the full-sequence form below is
equivalent when the temporal upsampling follows the cache's rules:

  * a causal 3D conv pads two zero frames in front of the sequence;
  * in an upsample3d stage, the first frame is not doubled (it is only spatially upsampled),
    and every later frame becomes two output frames, interleaved as frame 2k + s.

Latent frames T give 1 + 4 (T - 1) video frames, and each spatial upsample doubles H and W,
so an 8x8 latent decodes to 64x64.

Usage:
    python wan_vae_ref.py <Wan2.1_VAE.safetensors> <out.safetensors> <T> <H> <W> <seed>

The output file holds `latent` (the normalised latent the transformer produces, [16,T,H,W])
and `video` ([3,F,8H,8W], clamped to [-1, 1]).
"""

import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

# latents_mean / latents_std from Wan-AI/Wan2.1-T2V-1.3B-Diffusers, vae/config.json.
LATENTS_MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
LATENTS_STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
               3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]


class Decoder:
    def __init__(self, path):
        self.w = load_file(path)

    def g(self, name):
        return self.w[name]

    @staticmethod
    def rms(x, gamma):
        # F.normalize over channels, times sqrt(C), times the per-channel gamma.
        c = x.shape[0]
        return F.normalize(x, dim=0) * (c ** 0.5) * gamma.reshape(-1, 1, 1, 1)

    @staticmethod
    def causal_conv(x, w, b, spatial_pad):
        # x is [C, T, H, W]. Two zero frames go in front in time, so frame t only sees t and earlier.
        kt = w.shape[2]
        x = F.pad(x, (spatial_pad, spatial_pad, spatial_pad, spatial_pad, kt - 1, 0))
        return F.conv3d(x[None], w, b)[0]

    def resblock(self, x, p):
        h = F.silu(self.rms(x, self.g(p + ".residual.0.gamma")))
        h = self.causal_conv(h, self.g(p + ".residual.2.weight"), self.g(p + ".residual.2.bias"), 1)
        h = F.silu(self.rms(h, self.g(p + ".residual.3.gamma")))
        h = self.causal_conv(h, self.g(p + ".residual.6.weight"), self.g(p + ".residual.6.bias"), 1)
        if p + ".shortcut.weight" in self.w:
            x = self.causal_conv(x, self.g(p + ".shortcut.weight"), self.g(p + ".shortcut.bias"), 0)
        return h + x

    def attention(self, x, p):
        # One head of width C over the H*W positions of each frame.
        c, t, h, w = x.shape
        y = self.rms(x, self.g(p + ".norm.gamma"))
        f = y.permute(1, 0, 2, 3).reshape(t, c, h, w)
        qkv = F.conv2d(f, self.g(p + ".to_qkv.weight"), self.g(p + ".to_qkv.bias"))
        n = h * w
        qkv = qkv.reshape(t, 3, c, n)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # each [t, c, n]
        scores = q.transpose(1, 2) @ k / (c ** 0.5)  # [t, n, n]
        att = torch.softmax(scores, dim=-1)
        out = v @ att.transpose(1, 2)  # [t, c, n]
        out = F.conv2d(out.reshape(t, c, h, w), self.g(p + ".proj.weight"), self.g(p + ".proj.bias"))
        return x + out.permute(1, 0, 2, 3)

    def up_spatial(self, x, p):
        f = x.permute(1, 0, 2, 3)
        f = F.interpolate(f, scale_factor=2, mode="nearest")
        f = F.conv2d(f, self.g(p + ".resample.1.weight"), self.g(p + ".resample.1.bias"), padding=1)
        return f.permute(1, 0, 2, 3)

    def up_time(self, x, p):
        # The first frame is kept as is. Each later frame becomes two, interleaved as 2k + s.
        c, t, h, w = x.shape
        if t == 1:
            return x
        rest = self.causal_conv(x[:, 1:], self.g(p + ".time_conv.weight"), self.g(p + ".time_conv.bias"), 0)
        rest = rest.reshape(2, c, t - 1, h, w).permute(1, 2, 0, 3, 4).reshape(c, 2 * (t - 1), h, w)
        return torch.cat([x[:, :1], rest], dim=1)

    @torch.no_grad()
    def decode(self, z):
        # z is the normalised latent [16, T, H, W] from the transformer.
        mean = torch.tensor(LATENTS_MEAN).reshape(-1, 1, 1, 1)
        std = torch.tensor(LATENTS_STD).reshape(-1, 1, 1, 1)
        z = z * std + mean
        x = self.causal_conv(z, self.g("conv2.weight"), self.g("conv2.bias"), 0)
        x = self.causal_conv(x, self.g("decoder.conv1.weight"), self.g("decoder.conv1.bias"), 1)
        x = self.resblock(x, "decoder.middle.0")
        x = self.attention(x, "decoder.middle.1")
        x = self.resblock(x, "decoder.middle.2")
        for i in range(15):
            p = f"decoder.upsamples.{i}"
            if i in (3, 7):
                x = self.up_time(x, p)
                x = self.up_spatial(x, p)
            elif i == 11:
                x = self.up_spatial(x, p)
            else:
                x = self.resblock(x, p)
        x = F.silu(self.rms(x, self.g("decoder.head.0.gamma")))
        x = self.causal_conv(x, self.g("decoder.head.2.weight"), self.g("decoder.head.2.bias"), 1)
        return x.clamp(-1.0, 1.0)


def main():
    path, out_path = sys.argv[1], sys.argv[2]
    t, h, w, seed = (int(v) for v in sys.argv[3:7])
    torch.manual_seed(seed)
    z = torch.randn(16, t, h, w)
    video = Decoder(path).decode(z)
    print("video", tuple(video.shape), "mean abs", float(video.abs().mean()))
    save_file({"latent": z.contiguous(), "video": video.contiguous()}, out_path)


if __name__ == "__main__":
    main()
