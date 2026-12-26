# Phase 3 spike: GPU feasibility on the RTX 3050

Scope: can WGSL on wgpu run fast enough, in f16 and f32, on the 8 GB RTX 3050 to
support a custom SD 1.5 UNet? This spike measures a GEMM, which stands in for the
convolutions and attention that dominate a UNet. It is not the model.

Code: [spike/gpu-probe](../spike/gpu-probe) (separate crate, not part of the
`tpt-microdrama` build and not covered by its license check; see below).

## Results

Machine: Windows 11, NVIDIA GeForce RTX 3050 (8 GB), driver 610.88, Vulkan
backend, wgpu 31.0.1.

| Check | Result |
|---|---|
| Adapter selected | Vulkan, RTX 3050 (discrete) |
| `SHADER_F16` | supported |
| `max_storage_buffer_binding_size` | 2047 MiB |
| `max_compute_workgroup_storage_size` | 49152 B |
| `max_compute_invocations_per_workgroup` | 1024 |
| WGSL `enable f16;` | works on wgpu 31. **Fails on wgpu 24** ("f16 enable-extension is not yet supported") |
| f32 GEMM correctness (37x45x29) | max abs error 3.0e-7 vs CPU |
| f16 GEMM correctness (37x45x29) | max abs error 2.6e-3 vs CPU (expected for f16) |
| tuned f32 GEMM correctness (128^3) | max abs error 7.2e-7 vs CPU |

Throughput, 2048 x 2048 x 2048 GEMM, averaged over 10 dispatches after warm-up:

| Kernel | ms per GEMM | TFLOP/s |
|---|---|---|
| Naive tiled, f32 (16x16 tile) | 47.1 | 0.37 |
| Naive tiled, f16 | 44.5 | 0.39 |
| Register-blocked 4x4, accumulators in an array | 125.9 | 0.14 |
| Register-blocked 4x4, scalar accumulators | 10.1 | **1.71** |

Lessons from the kernels:

- Keeping the 4x4 accumulators in a WGSL array indexed at runtime forced them
  into slow memory. Writing them as 16 named scalars gave a 12x speedup.
- The naive f16 kernel is no faster than f32. It uses scalar f16 arithmetic
  and does not pack pairs of values. A packed-f16 register-blocked kernel is the
  next thing to measure. It is not measured yet.

## What this means for the UNet (estimates, not measured)

- A tuned f32 kernel reaches about 1.7 TFLOP/s, roughly 20% of the card's
  theoretical peak. That is a reasonable starting point for convolutions written
  as implicit GEMM.
- The UNet cost per call has to be counted from the SD 1.5 config (not done). A
  rough order of magnitude is well under a TFLOP per call at 512x512. At
  1.7 TFLOP/s that is a few hundred milliseconds per call.
- The spec target is about 45 s per 2 s clip. With AnimateDiff over 16 frames,
  20 steps, and classifier-free guidance, the call count is high enough that the
  target needs either a packed-f16 kernel, fewer steps, or both. This needs a
  real measurement once the UNet exists.
- VRAM: the spec budgets the UNet at about 4 GB. IP-Adapter's image encoder is a
  large CLIP model, and it has to fit beside the UNet. Not measured.

## Blocker: the license policy versus wgpu

`cargo deny` rejects wgpu's dependency tree. The rejected crates are
Apache-2.0-only:

- `codespan-reporting`: a **hard** dependency of `naga`, wgpu's shader compiler.
  Naga cannot be built without it.
- `spirv`: pulled in by `naga`'s SPIR-V output.
- `gl_generator`, `glutin_wgl_sys`, `khronos_api`: pulled in by wgpu's GL backend
  (wgpu-hal `gles` feature), which default features include.

`hexf-parse` is CC0-1.0, which is public domain and could be allowed.

The policy in `deny.toml` bans Apache-2.0-only dependencies, so wgpu cannot ship
under it as written. Options:

1. **Allow Apache-2.0-only crates for the GPU stack.** Apache-2.0 is compatible
   with a dual MIT/Apache distribution. It needs a NOTICE file and an explicit
   exception list in `deny.toml`. This is the smallest change and keeps WGSL.
2. **Drop wgpu for raw Vulkan (`ash`, MIT/Apache dual)** and ship SPIR-V. This
   needs a shader compiler at build time, and WGSL would be replaced by GLSL or
   hand-written SPIR-V. It changes the spec.
3. **Keep the policy and build the shaders with no GPU compiler dependency.**
   Not practical.

Option 1 is what the spike assumes. The decision belongs to the project owner.

## Next steps (once the license decision is made)

1. Packed-f16 register-blocked GEMM. Measure f16 against this f32 result.
2. Implicit-GEMM 3x3 convolution, the main UNet operation. Measure on the real
   layer shapes from the SD 1.5 config.
3. Download SD 1.5 weights (about 4 GB, under CreativeML OpenRAIL-M). This needs
   explicit approval, because it is a large download and the license has use
   restrictions. Nothing has been downloaded.

## Update: option B chosen (raw Vulkan through `ash`)

The license decision is made: **option 2**, drop wgpu and use raw Vulkan through
`ash` (MIT OR Apache-2.0). Shaders are GLSL compiled ahead of time to SPIR-V with
`glslc`, and the `.comp` and `.spv` files are committed. The results below are
from `spike/vk-probe` on the RTX 3050. They supersede the wgpu numbers above.

| Kernel (2048³, 10 iterations) | ms/iter | TFLOP/s | Max error vs CPU (128³) |
|---|---|---|---|
| f32, scalar register-blocked | 7.1 to 7.4 | 2.34 to 2.41 | 7.2e-7 |
| f16, cooperative matrix, untiled | 5.2 to 5.5 | 3.13 to 3.27 | 2.4e-6 (f16-rounded inputs) |
| f16, cooperative matrix, 64x64 shared-memory tile | 2.0 | **8.47** | 2.4e-6 (f16-rounded inputs) |

The tiled kernel uses a 64x64 block in shared memory, four 32-lane subgroups, and
four 16x16 f32 accumulators per subgroup. It assumes a subgroup size of 32, which
the RTX 3050 has. The kernel is not yet on the render path.

The first two next steps above (packed-f16 GEMM and implicit-GEMM convolution)
are superseded: the tiled cooperative-matrix GEMM replaces the packed kernel, and
the convolution still needs measuring on the chosen model's layer shapes. Step 3
is blocked on choosing an open-license model (decision 2). SD 1.5 is excluded.
