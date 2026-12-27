# tpt-microdrama: TODO

Source of truth: [spec.txt](spec.txt). Tick items as they finish.

Legend: `[x]` done and checked, `[~]` partly done (the note says what is missing), `[ ]` not started.

## Product direction (updated 2026-12-28)

The product makes **microdrama videos** for YouTube and other video platforms, optimised for an 8 GB card (RTX 3050). The still-image FLUX.2 slice is one stage of that, not the product. The video stages are not built yet.

- [ ] **Choose the video model (your decision).** Candidates checked on 2026-12-28:
  - **Wan2.1 T2V 1.3B**: Apache-2.0. Third-party sources put it near 8.2 GB VRAM with the text encoder offloaded to the CPU, so it is at the edge of 8 GB and needs offloading. Native output is 480p, so a vertical 1080x1920 frame needs the upscaler below. Sources: https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B and https://replicate.com/wan-video/wan-2.1-1.3b
  - **CogVideoX-2B**: Apache-2.0 (the 5B model is under its own licence). Smaller and older; lower quality. Source: https://huggingface.co/THUDM/CogVideoX-2b
  - **LTX-Video**: licence is the LTXV Open Weights Licence, not Apache. LTX-2.5 needs 32 GB or more, and its revenue-threshold terms need checking. Not suitable for 8 GB. Source: https://huggingface.co/Lightricks/LTX-Video
- [ ] Video pipeline stages (after the model is chosen): frame generation loop, character consistency, shot and scene scripts from YAML, upscale to 1080x1920, AV1 export through `tpt-kinetix-av1`, and an end-to-end CLI.
- [ ] The VRAM figures above are from secondary sources. Measure on the RTX 3050 before relying on them.

## Wan2.1 T2V 1.3B pipeline (started 2026-12-28)

Weights: `models/wan2.1-t2v-1.3b` (git-ignored, on C:\tpt-models, 17 GB). Apache-2.0 per the model card (`LICENSE.txt`).
- Transformer: `diffusion_pytorch_model.safetensors`, 825 tensors, 1.42 B parameters, all f32 (5.7 GB). Plan: keep bf16 on the GPU (about 2.8 GB), streamed per stage as the FLUX pipeline does.
- Text encoder: `models_t5_umt5-xxl-enc-bf16.pth`, umT5-XXL encoder, 24 blocks, d_model 4096, bf16 (11.4 GB). It is a PyTorch pickle, which the Rust product cannot read directly. **Needs a one-time conversion to safetensors (Python; see the decision below).**
- VAE: `Wan2.1_VAE.pth`, 0.5 GB, also a pickle. Same conversion.
- Architecture (from `config.json` and the tensor names): dim 1536, 12 heads of 128, 30 blocks, FFN 8960, text_dim 4096, text_len 512, in_dim 16, freq_dim 256.

Phases (each verified against a reference before the next):
- [x] **Conversion (approved by you, 2026-12-28).** `tools/wan/convert_pth.py` converted both pickles to safetensors, keeping Wan's tensor names and dtypes (text encoder bf16, VAE f32). It is a one-time build step; the product reads only the safetensors files.
- [x] umT5 encoder on the GPU (`src/wan_t5.rs`, shaders `t5_attention` and `gelu_mul`), streamed per tensor. Checked against `tools/refgen/t5_ref.py`: relative RMS 0.0021 and 0.0139 on the two test prompts (threshold 0.02), padding rows exactly zero. Token ids match the Python tokenizer exactly (`src/unigram.rs`; the `tokenizers` crate is Apache-only, so the Unigram tokenizer is written here and accepts ASCII text only). **Caveat:** the reference is my own mirror of Wan's T5 layer structure, not Wan's code. An independent check against Hugging Face UMT5 could not run here: the machine has 16 GB of RAM, and the model needs more. The attention kernel recomputes the scores three times; it is simple but slow, to optimise later.
- [x] Wan DiT forward pass (`src/wan_dit.rs`). Weights converted to bf16 once and kept on the GPU (2.8 GB). Checked against `tools/refgen/dit_ref.py` on a 2 x 8 x 8 latent: relative RMS 0.00286. **Measured:** one denoising step at 368 x 640 with 81 frames (21 latent frames, 19320 tokens): 27.6 s, peak device memory 3.52 GiB; 23.8 s after skipping the exact accumulator rescale in `flash_attn` on tiles that do not raise any row maximum. Attention is most of that: about 69 TFLOP per step at about 3.4 TFLOP/s in the fused kernel, against about 42 TFLOP of linear layers. Shorter clips and smaller frames cut both quadratically or linearly, and the attention kernel is the next speed target.
- [ ] **DiT step speed (open).** Measured at 19320 tokens: attention 0.48 s per layer (4.8 TFLOP/s, 30 layers, about 14 s of the 24 s step); the linear layers take about 9 s (about 4.5 TFLOP/s). The tensor-core ceiling in a microbenchmark with no memory traffic is 17.6 TFLOP/s with f32 accumulators and 35.7 with f16 (`mma_accumulator_rate`); f16 accumulators are not safe for this model. Tried and not kept: packing K and V as f16 pairs (no change, so the kernel is not limited by that traffic); moving the per-row softmax to subgroup barriers (no change). Likely limits: the scalar softmax and its shared-memory passes per tile, and the synchronous gather before each tile in both the attention and GEMM kernels.
  - **Attention ablation (`attention_ablation`, `shaders/flash_attn_prof.comp`, per layer at 19320 tokens):** BASE 0.457 s; no K/V gather 0.404; no exp 0.452; no PV matmul 0.301; no score matmul 0.222; skeleton with all four removed 0.072. So the two tensor-core matmuls and their shared-memory staging dominate, the exponentials are about 1%, and about 0.07 s is fixed overhead.
  - **Fix kept: K tile padded to a 136-half row stride** (`KS_LD`). The column-major score loads read K at a 256-byte stride, which put all 16 columns in one shared-memory bank. Attention per layer 0.48 s → 0.37 s; one DiT step 24 s → 21 s (`phone_clip_step_timing`). Correctness: `matches_reference` (DiT) and all attention tests pass. The profiling variants still use the old layout, so their numbers are from before this fix.
  - **V tile padded to the same 136-half stride** (the PV loads had the same 256-byte stride). Attention per layer 0.37 s → 0.28 s (measured on a quiet GPU); one DiT step at phone size 21 s → 18.6 s. Matches the reference and passes the attention tests. Earlier 0.7 to 1.0 s readings came from other load on the GPU, so repeat timings before trusting one.
  - **GEMM tiles padded** (`shaders/gemm_coopmat_128.comp`, A and B rows at 72 halves instead of 64: the 128-byte stride had the same bank conflicts). One DiT step at phone size, two runs each: 18.5 s → 16.9 s with the same build otherwise. Tests pass (`gemm_coopmat_matches_cpu_linear`, DiT and VAE references, full suite).
  - Next: the 0.07 s fixed overhead in attention, and the GEMM's synchronous loads (the loads are not yet overlapped with the matmul).
- [x] Flow-match sampler (`src/wan_sample.rs`): static shift 8, sigmas `linspace(1, 1/1000, steps+1)[:-1]` shifted, terminal 0. **UniPC** (bh2, order 2, lower order on the last step, as Wan's solver), in place of Euler. Checked against diffusers' `UniPCMultistepScheduler` (flow sigmas, synthetic velocity field): 6 steps and 50 steps both match to 2e-4 (`unipc_matches_diffusers_trajectory`). The schedule matches diffusers to 1e-6. Step count and guidance checked against Wan's repo: `generate.py` defaults t2v to 50 steps (the `wan_t2v_1_3B.py` config sets neither steps, shift nor guidance). Guidance: CLI default 5.0, README recommends 6 for T2V-1.3B; we use 6. **Shift conflict:** the CLI default is 5.0, while the README's example uses 8 (and says 8 to 12 is fine); we use 8. Still open: whether shift 8 looks better than 5 on real clips.
- [x] Wan VAE decoder (`src/wan_vae.rs`). Streams one latent frame at a time, as Wan's decoder does: each causal conv and temporal upsample keeps a two-frame cache. Convolutions run as an implicit GEMM on tensor cores (`conv3d_coopmat`, vec4 gathers, weights repacked to [cout][tap][cin]); attention uses `gemm_tc` plus a row softmax. Matches `tools/refgen/wan_vae_ref.py` to relative RMS 4.2e-4 (f16 convolution inputs). **Measured:** phone clip, 21 x 80 x 46 latent to 81 x 640 x 368 video: 55 s, 0.44 GiB device memory. Tried and dropped: software pipelining of the tile loads (no gain). Remaining gap: 96- and 192-channel layers waste 25% of the 128-wide tile.
- [x] AV1 export of the frames with `tpt-kinetix-av1`, then a CLI that takes a prompt and writes an MP4. `src/wan_pipeline.rs` (generate, write_mp4) and `examples/wan_clip.rs`: `cargo run --release --example wan_clip -- "<prompt>" out.mp4 [--frames 81 --width 368 --height 640 --steps 50 --guidance 6 --seed 1]`. Smoke-tested end to end at 9 frames, 64x64, 4 steps. Known costs: umT5 streams its 11 GB of weights once per prompt (about 33 s for the two prompts). **Full phone clip measured** (81 frames, 368 x 640, 50 steps, guidance 6, seed 1, prompt about a woman in a red coat on a rain-soaked platform): 2,535 s in total, of which 48 s per step (two transformer passes) is 2,432 s, VAE decode 58.5 s, AV1 encode and MP4 write 3.3 s; peak device memory 3.70 GiB. The MP4 is AV1, 368 x 640, 16 fps, 81 frames, 302 KB, and frames 0 and 40 show the described scene with the subject moving.
- [ ] Resolution for mobile and tablet first: vertical 9:16 frames at smaller sizes (for example 368x640 for phones, 720x1280 for tablets), with the 1088x1920 still path kept for stills only. Measure the VRAM and time per clip at each size.

## Decisions (locked)

- [x] License: dual `MIT OR Apache-2.0`, copyright holder "TPT Solutions"
- [x] Dependencies: permissive only. Apache-2.0-only and MPL-2.0 are banned. Dual MIT/Apache crates are allowed.
- [x] Export codec: AV1 via `rav1e` (BSD-2-Clause), not H.264. Replaces the spec's H.264 wording.
- [x] Model weights: downloaded at runtime, never bundled. The app shows their license on first run.
- [x] **Decision 1 (option B): drop wgpu, use raw Vulkan through `ash` (MIT OR Apache-2.0).** Compute shaders are GLSL, compiled ahead of time to SPIR-V with `glslc` (Vulkan SDK). `glslc` is a build tool, not a Cargo dependency. The `.comp` and `.spv` files are committed, so `cargo build` does not need the SDK. wgpu's tree has Apache-2.0-only crates (`codespan-reporting`, `spirv`, the GL stack), so it is out.
- [x] **Decision 2: open-source model weights only.** Nothing under a restrictive license (e.g. CreativeML OpenRAIL-M, FLUX non-commercial). The model itself is still open (Phase 3).
- [x] Scope: vertical slice first, including diffusion (see Risks).
- [x] Platform: Windows first, CLI first. egui UI comes after the slice. Linux stays buildable.
- [x] Hardware: RTX 3050 (8 GB) only for v1. Other 8 GB GPU profiles come later.
- [x] `tpt-text` gets built before the typesetter. (tpt-text was updated locally; its shaping and layout are used. Its spec excludes rasterisation, so rasterisation lives in this repo.)
- [x] tpt-* crates are local at `d:\Programming\1PRODUCTION\Open Source\` and are path dependencies. All are `MIT OR Apache-2.0`.
- [x] Git: local repo only. No GitHub push.
- [x] Replace symphonia with tpt-cadence (audio) and tpt-kinetix-demux (containers). symphonia is not in the dependency tree.
- [x] Encoder: tuned rav1e through tpt-kinetix-av1 (pure Rust, no new deps). SVT-AV1 is not used. rav1e's `threading` and `asm` features are enabled in this crate (see Phase 5).
- [x] AAC: excluded entirely (licensing). No decode, no encode.
- [x] GPU AV1 encode: not available. RTX 3050 has NVDEC AV1 decode only, no NVENC AV1 encode. Encoding is CPU-only.
- [x] Output resolution: 1080x1920 (9:16 vertical), confirmed.

## Phase 0: Housekeeping

- [x] Update [spec.txt](spec.txt): license line, Apache wording, H.264 to AV1, AAC excluded, 1080x1920, weights handling
- [x] `git init` in this folder
- [x] Add `LICENSE-MIT` and `LICENSE-APACHE` (copyright "TPT Solutions")
- [x] Create `Cargo.toml` with `license = "MIT OR Apache-2.0"` and path deps to the tpt crates
- [x] Add `deny.toml` for cargo-deny. `cargo deny check licenses` passes. BSL-1.0 was added for dual "Apache-2.0 OR BSL-1.0" crates (e.g. ryu), where we take the BSL option.
- [x] Add `README.md`
- [x] Add `.gitignore` (`target/`, model weights, output MP4s)

## Phase 1: Subtitles (tpt-text prerequisite)

- [x] Check the tpt-text repo. The local copy is updated and has code (phases 0 to 3 of its TODO).
- [x] Glyph loading and rasterisation. Outline flattening and 4x4 supersampled fill live in `src/typesetter.rs`, cached per glyph. Done here because tpt-text's spec excludes rasterisation.
- [x] Karaoke-style highlight timing (`karaoke_timings`, `active_word`), tested.
- [~] Render text onto GPU textures via tpt-kinetix. **Not done.** Text is drawn on the CPU into RGBA frames. The GPU path comes with the GPU pipeline.
- [x] Unit tests.
- [x] Visual golden test (CPU): `subtitle_frame_matches_golden_hash` compares the sample subtitle frame to a stored hash, and `subtitle_block_is_horizontally_centred` checks the centre. The hash came from a frame checked by eye earlier (`output/frame15.png`). Update the constant only after checking a new frame by eye.

## Phase 2: Core skeleton

- [x] `src/lib.rs`: public API
- [x] `src/pipeline.rs`: state machine (script, generate, grade, subtitle, encode, mix, mux)
- [x] Parse `script.yaml` and character descriptions (characters are parsed and passed to the generator; no generator uses them yet)
- [x] Ping-pong buffer manager with a 6.5 GiB ceiling (`src/buffers.rs`), tested
- [x] CLI entry point: `tpt-microdrama render script.yaml` (plus `check` and `bench-encode`)

## Phase 3: Diffusion (highest risk)

**Not built.** The render command stops with a clear message unless `--placeholder` is given. Spikes are done, but no model is chosen.

Spikes: [docs/spike-phase3-gpu.md](docs/spike-phase3-gpu.md) (wgpu, superseded by option B), [spike/gpu-probe](spike/gpu-probe) (wgpu, reference only), [spike/vk-probe](spike/vk-probe) (Vulkan via `ash`, option B, committed `a13ad9a`).

- [x] Spike: WGSL on wgpu 31 works in f16 on the RTX 3050. Superseded by option B.
- [x] Spike: Vulkan f32 register-blocked GEMM, 2.41 TFLOP/s at 2048³, matches the CPU (`spike/vk-probe`).
- [x] Spike: f16 GEMM via `VK_KHR_cooperative_matrix` (tensor cores), 3.27 TFLOP/s at 2048³, matches the CPU on f16-rounded inputs. No shared-memory tiling yet.
- [x] Tune the cooperative-matrix GEMM (`shaders/gemm_coopmat_f16_tiled.comp`): 64x64 shared-memory block, four 32-lane subgroups each with four 16x16 f32 accumulators. **8.47 TFLOP/s** at 2048³, against 3.13 to 3.27 untiled and 2.34 to 2.41 scalar f32. Correct to 2.4e-6 at 128³. It assumes a subgroup size of 32, which is true on the RTX 3050. Other GPUs need a check before the Later items.
- [x] Packed-f16 register-blocked GEMM: superseded by the tiled cooperative-matrix kernel above.
- [x] Implicit-GEMM 3x3 convolution on tensor cores (`shaders/conv3x3_coopmat.comp`), used by the VAE decoder for 3x3 layers whose channel counts suit it (Cin a multiple of 16, Cout a multiple of 64); conv_out (3 channels) and the 1x1 layers keep the direct path. Full-frame VAE decode: 149 s → 14.8 s, peak unchanged at 5.07 GiB. Accuracy against diffusers: relative RMS 1.8e-4 (was 1.3e-6, f16 rounding). Full 1088x1920, 4-step render: 342 s → 152 s, same picture. Matches a CPU convolution to 4e-3 (`conv3x3_coopmat_matches_direct`).
- [x] **Decision (you, 2026-12-26): FLUX.2 klein 4B** (`black-forest-labs/FLUX.2-klein-4B`, Apache-2.0). The other candidates are not pursued. Earlier analysis:  Verify each candidate's license and its size at 8 GB on the Hugging Face model card first. Verified on the official model cards (read 2026-12-26; no downloads). FLUX.2 klein 4B (`black-forest-labs/FLUX.2-klein-4B`): Apache-2.0 for the 4B only, 4B rectified-flow transformer, root safetensors 7.75 GB, card says about 13 GB VRAM, text-encoder size not shown. Z-Image-Turbo (`Tongyi-MAI/Z-Image-Turbo`): Apache-2.0, 6B DiT, repo 32.9 GB, card says it fits 16 GB, component sizes not shown. MOSS-Image-Base (`OpenMOSS-Team/MOSS-Image-Base`): Apache-2.0, 5B, repo 27.2 GB, text encoder not named, needs trust_remote_code. HiDream-O1-Image (`HiDream-ai/HiDream-O1-Image`): MIT, 8B per card (9B per widget), shards total 35.2 GB, pixel-space, no VRAM figure. Excluded: FLUX.2 klein 9B (non-commercial license). Excluded: FLUX.2 [dev] and other FLUX non-commercial licenses, Ideogram weights (non-commercial). Qwen-Image is Apache-2.0 but too large at bf16 for 8 GB. The candidates are transformer or flow models, not UNets, so the SD-era plan does not apply.
- [x] Download the model's weights to `models/flux2-klein-4b/` (git-ignored, 16 GB). The choice of FLUX.2 klein 4B was taken as approval for this download. File sizes match the repo, and the safetensors headers were checked:
  - Transformer: 3.88B params, BF16, 7.75 GB. 5 double-stream and 20 single-stream blocks, as in its config.
  - Text encoder: Qwen3 (`Qwen3ForCausalLM`, hidden 2560, 36 layers), about 4.02B params, BF16, 8.05 GB.
  - VAE: `AutoencoderKLFlux2`, 84M params, BF16, 168 MB.
- [x] Safetensors reader (`src/safetensors.rs`): header parsed up front, tensor bytes read on demand, offsets and dtypes validated, tested on synthetic files.
- [x] FLUX.2 transformer check (`src/flux2.rs`): expected names and shapes are derived from `transformer/config.json`. The check is exact (missing, extra, wrong shape, or wrong dtype fails). It passes on the real 169-tensor file, with a test that runs only when the file is present.
- [x] Python test references (approved 2026-12-27; test tooling only, see `tools/refgen/`). Generated into `models/flux2-klein-4b/refs/` (git-ignored):
  - `text_encoder_courier.safetensors`: diffusers' own prompt encoding for "A courier arrives at a rainy station at night". Token ids, attention mask (21 real tokens, padded to 512), and prompt embeddings `(1, 512, 7680)` from layers 9, 18 and 27.
  - `transformer_256_t500.safetensors`: one transformer forward pass on fixed-seed latents (seed 1234, 256x256, 256 tokens, timestep 0.5), with inputs and output.
- [x] **Rust tokenizer** (`src/tokenizer.rs`). The `tokenizers` crate is Apache-2.0 only, so it is not used. This is our own byte-level BPE for Qwen's `tokenizer.json`, with the pre-tokeniser regex hand-coded and special tokens split out first. The chat template is built in `chat_user_prompt`. Its token ids match diffusers' for the courier prompt, exactly.
  - Limitation: non-ASCII text returns an error. The file's normaliser is NFC, which needs Unicode tables we do not ship. The pre-tokeniser's `\p{L}`, `\p{N}` and `\s` use Rust `char` classes, which are exact for ASCII only.
- [x] **Qwen3 text encoder, CPU f32 baseline** (`src/qwen3.rs`). Runs the real tokens through all 36 layers, reading bf16 weights one tensor at a time. Its hidden states at layers 9, 18 and 27, stacked, match diffusers' prompt embeddings with relative RMS error 0.0012. That is bf16-level, since the reference ran in bf16. The max absolute error is 25.8 on large residual values. The test is `#[ignore]` because it takes about 80 s; run `cargo test --release qwen3 -- --ignored`.
- [x] **Vulkan kernels for the Qwen3 forward pass** (`src/gpu.rs`, `shaders/*.comp`, compiled with `glslc` to committed `.spv`). Kernels: GEMM (`C = A W^T`, tiled 16x16), RMSNorm, RoPE, causal grouped-query attention, SiLU-gate multiply, residual add. Each matches its CPU function on random data (tests run on the RTX 3050).
- [x] **Qwen3 forward on the GPU** (`src/qwen3_gpu.rs`). Matches the diffusers reference with the same relative RMS error as the CPU baseline (0.00123). Test: `cargo test --release qwen3_gpu -- --ignored`. It takes about 15 s.
  - [x] Projection weights are uploaded as raw bf16 and widened in the GEMM shader (`shaders/gemm.comp`). The host no longer converts them. Same accuracy (0.00123), down from about 60 s to about 15 s.
  - Limits still open: dispatch is synchronous, one submit per op. Each layer's weights are uploaded every call, and nothing stays resident. The attention kernel is one thread per query.
- [x] **FLUX.2 transformer forward on the GPU** (`src/flux2_gpu.rs`, new shaders `ln_modulate`, `gated_add`, `swiglu`, `strided_copy`, `rope_table`; `attention` gained a causal flag). It mirrors diffusers' `Flux2Transformer2DModel.forward` for one call. Two references: the bf16 diffusers output, and a float32-activation run (`tools/refgen/transformer_ref_f32act.py`, which widens each module to f32 for its call, since full f32 does not fit in RAM). Against the float32-activation reference the GPU output has relative RMS 0.00001. Against the bf16 reference it is 0.0183, and diffusers' own bf16 output differs from its float32-activation run by the same 0.0183. So the gap is bf16 rounding in the reference, not an error here. Test: `cargo test --release flux2_gpu -- --ignored --nocapture` (about 60 s).
  - Limits still open: one forward is about 58 s, mostly uploading bf16 weights per op and synchronous dispatch. Speed work is the same as the Qwen3 path.
- [x] **Attention rewritten** (`shaders/bmm.comp`, `shaders/softmax_rows.comp`). Scores and P·V run as tiled batched GEMMs on the `[seq, heads, hd]` layout, with a row softmax between them (causal mask supported). One call went from 1093 ms to 18.5 ms on 768 tokens and 24 heads. Both reference checks still pass: Qwen3 0.00123, FLUX 0.00001 against the f32-activation reference.
- [x] **Model files moved to the NVMe drive (2026-12-27).** The 15 GB FLUX.2 folder is now at `C:\tpt-models\flux2-klein-4b`. `models/` in the repo is a junction to it, so `CARGO_MANIFEST_DIR/models` paths are unchanged, and git still ignores it. Before the move, reading the transformer from the D: hard drive ran at 0.15–0.35 GB/s. Afterwards the FLUX transformer pass takes 19.4 s, down from 70 s. The Qwen3 pass takes 12.4 s, and both accuracy checks are unchanged (Qwen3 0.00123; FLUX 0.00001 against the float32-activation reference).
- [x] **Tensor-core GEMM** (`shaders/gemm_coopmat.comp`). Used when the device has cooperative matrices, a 32-lane subgroup, and float16, and the shape tiles into 64x64 blocks. Otherwise the scalar bf16 kernel runs. Activations are rounded to f16. Test: `gemm_coopmat_matches_cpu_linear`, max error 3.8e-3 at magnitude 22.6. Effect on the references: FLUX vs the float32-activation run goes from 0.00001 to 0.00051 (f16 rounding). Qwen3 and the bf16 comparison are unchanged.
- [x] **Overlapped weight reads.** A reader thread reads bf16 weights ahead of use through a queue of three. Each consumer checks the name against the expected order, so drift is an error. The Qwen3 pass also no longer runs the layer whose output is never used.
- [x] **Current timings (RTX 3050, model on NVMe).** FLUX transformer pass 10.0 s, down from 70 s at the start of this session. Qwen3 text encoder pass 7.7 s, down from 12.4 s. Accuracy checks: Qwen3 0.00123; FLUX 0.00051 against the float32-activation run and 0.0183 against the bf16 run (the bf16 gap is diffusers' own rounding).
- [x] **Flow-match sampler schedule** (`src/flux2_sampler.rs`): dynamic exponential shift (`empirical_mu`), sigmas with the terminal 0, and the Euler step. Matches diffusers' `FlowMatchEulerDiscreteScheduler` to 1e-6 for 4 steps at 256 tokens and 8 steps at 1024 tokens. Wired to the transformer in `flux2_pipeline` (see the end-to-end entry below).
- [x] **FLUX.2 VAE decoder on the GPU** (`src/flux2_vae.rs`, shaders `conv_pm`, `groupnorm_pm`, `upsample_pm`). Covers post_quant_conv, conv_in, the mid block with its attention, three upsampling stages, and the output head. `latents_from_packed` does the pipeline's batch-norm denormalisation and unpatchify on the host, and matches diffusers exactly. Against diffusers' float32 decode at 256 px the relative RMS error is 1.3e-6. Reference: `tools/refgen/vae_ref.py` (test-only). Tests: `cargo test --release flux2_vae -- --ignored --nocapture`.
  - Limits: convolutions are direct (one thread per output), not im2col or implicit GEMM. That is exact but slow at full size, so it belongs with the implicit-GEMM item above. A full 1088x1920 frame decodes in one pass (149 s, see the end-to-end entry below); tiling was tried and dropped.
- [x] **Text to image, end to end** (`src/flux2_pipeline.rs`, example `examples/flux2_still.rs`, writes PNG via `src/png.rs`): prompt → chat template → Qwen3 (512 positions, padding masked) → 4 flow-match steps with the transformer → VAE decode. `cargo run --release --example flux2_still -- "<prompt>" 1080 1920 4 1234 out.png`. Rendered at 1088x1920 and cropped to 1080x1920 (the model needs multiples of 16).
  - Against diffusers' `Flux2KleinPipeline` at 256 px, 4 steps, same noise (`tools/refgen/pipeline_ref.py`): image relative RMS 0.194 on the 0..1 scale. Both images show the same scene. The test threshold (0.25) is set to this measured drift, not to a bit-level match.
  - Bugs found by checking against diffusers, now fixed:
    - The text encoder attended to padding positions. diffusers masks padding keys, so padded hidden states differed. Real-token agreement hid this, because the earlier test compared only the 21 real tokens. It now compares all 512 rows. Real rows: 0.0013. Padding rows: 0.13, against 0.15 between two diffusers runs of the same prompt (padding rows are about 40 times smaller than real rows).
    - The sampler's state and velocity are bf16 in diffusers, and so is the timestep, which is also scaled by 1000 in bf16 inside the transformer. These roundings are now reproduced.
  - Remaining drift, measured: one transformer call against diffusers' captured inputs is 0.0085 at the first step and 0.03 to 0.04 at later steps. The gap is diffusers' bf16 activations, which this f32 path does not emulate. Images differ by about 0.19. The decoder is not the cause: a 4.5% latent error moves the image by 2.5%.
  - Attention runs in query-row chunks (512 MB of scores at a time), so a 1088x1920 frame (8672 tokens) fits. Chunked and unchunked results match.
- [x] **8 GB plan: sequential loading, measured.** Each stage streams its weights from disk and frees them. The 1088x1920, 4-step render peaks at 5.07 GiB of device buffers, set by the full-frame VAE decode. Driver overhead is not included, so the margin on 8 GB is estimated (about 2.5 GB), not measured. FP8 residency is not needed for this plan.
- [x] **Tiled VAE decode: tried, not used.** Tiles with blended overlaps reproduce the full decode exactly when one tile covers the image, but seams appear with smaller tiles: 6.4% relative RMS error with an 8-pixel margin, 2.6% with 16 (64x64 latent, 16-pixel tiles). GroupNorm and the mid-block attention use statistics over the whole image, and a finite margin cannot reproduce them. The full frame fits in memory, so the full frame is decoded.
- [x] Fixed: a dispatch with more than 65535 workgroups in y silently cut the frame at about row 960 and left the rest grey. Pixels now run along x, and `Gpu::dispatch` returns an error for counts over 65535 in y or z.
- [x] **Image-token GEMM on tensor cores.** The tensor-core GEMM now handles a partial row block: rows past M are zero-filled on load and skipped on store, through a shared-memory stage. It was skipped whenever rows were not a multiple of 64, which is every full-frame call (8672 = 64×135 + 32). Tests cover 75, 128 and 200 rows. Accuracy is unchanged (transformer 0.0183 against diffusers, 0.00053 against the float32 reference). One transformer call at 8160 image + 512 text tokens: 126 s before, 67 s after, peak 1.90 GiB (`cargo test --release full_frame_call_timing -- --ignored --nocapture`).
- [x] **Fused attention on tensor cores** (`shaders/flash_attn.comp`, used for head dimension 128 when cooperative matrices are present; the scalar path stays as the fallback and the reference). One workgroup computes 64 query rows of one head, keys go through shared memory in tiles of 32, and the scores never reach global memory. Two passes over the keys (row max and sum, then P·V) keep the output accumulators fixed. Matches the scalar path to 4.4e-4 at magnitude 1, including causal and padded-key masks and lengths that are not multiples of 32 or 64. One full-length attention call: 1.51 s scalar, 0.96 s fused. A transformer call at full-frame length: 67 s → 46 s. The 1088x1920, 4-step render: 661 s → 342 s, peak 5.07 GiB, same picture. Accuracy: transformer against the float32 reference 0.00084 (was 0.00053), 256 px pipeline 0.204 (was 0.194), both f16 rounding. Benchmarks: `full_frame_attention_timing`, `full_frame_call_timing`, `full_frame_decode_timing` (all `--ignored --nocapture`).
- [x] **Attention loads vectorised.** Q, K and V are read four floats at a time (`vec4`), which cut the load instructions about 4x. One full-length call: 0.96 s → 0.46 s (scalar path 1.50 s). Accuracy unchanged: transformer against the float32 reference 0.00084, 256 px pipeline 0.204.
- [x] **Attention: one pass with an online softmax, and named accumulators.** The two-pass kernel read K and V twice and computed QK^T twice; the single pass did not change the time by itself (0.48 s). The cause was the accumulators: `acc[8]` was a cooperative-matrix array, which the compiler kept in memory (confirmed in the SPIR-V: a `Function` array of eight cooperative matrices). Named accumulators with unrolled loops took one attention call from 0.46 s to 0.24 s. Shared-memory padding and register prefetch of the K and V tiles were measured and made no difference; they are kept as they are correct. One transformer call: 24.3 s → 18.9 s. One full 1088x1920, 4-step render: 118 s → 98 s, peak 5.23 GiB. Accuracy: transformer 0.00078 against the float32 reference, pipeline 0.198.
- [x] **GEMM with 64-wide K steps and a k-contiguous B tile** (`shaders/gemm_coopmat_k64.comp`, used when K and N are multiples of 64; the 16-wide kernel stays for the rest). Measured per-shader wall time in one transformer call before the change: GEMM 14.7 s over 107 dispatches (the largest cost), attention 10.5 s over 25, everything else about 1.7 s. The first version (64-wide K only) was slower; the cause was 32-way shared-memory bank conflicts on the B store, and the k-contiguous layout removed them. The largest GEMM (8672 x 27648 x 3072) went from 0.40 s to 0.24 s. One transformer call: 32.0 s → 24.3 s. One full 1088x1920, 4-step render: 156 s → 118 s, peak 5.23 GiB. Accuracy unchanged (transformer 0.00084, pipeline 0.204).
- [x] **GEMM in 128x128 blocks** (`shaders/gemm_coopmat_128.comp`, used when N is a multiple of 128 and K of 64; the 64-wide kernel covers the rest). Eight subgroups each compute a 32x64 sub-block. The largest GEMM (8672 x 27648 x 3072) takes 0.19 s (was 0.24 s). One transformer call: 18.9 s → 16.8 s. One 1088x1920, 4-step render: 98 s → 88 s, peak 5.23 GiB. Accuracy unchanged (transformer 0.00078, pipeline 0.198). Tried and dropped: staging the activations as packed f16 once per call, which halves their re-reads; it gave no gain (the kernel is near 8 TFLOP/s, which looks like this card's practical rate for this path).
- [x] **VAE 3x3 convolution on the GEMM design.** Profiled first: the decode's 3x3 convolutions took 7.5 s over 32 dispatches, the mid-block attention (bmm path, head dimension 512) 3.1 s, the direct 1x1 and output convolutions 2.7 s. The 3x3 kernel now uses 128x128 tiles and 64-wide K steps that stay inside one kernel tap, with vec4 activation loads and paired weight loads. The weights are repacked once at load to `[cout][tap][cin]` (`flux2_vae::repack_conv3x3`), which the direct kernel also reads. Full-frame decode: 15.0 s → 10.3 s. One 1088x1920, 4-step render: 88 s → 85 s, peak 5.23 GiB. Decode accuracy 1.4e-4 relative RMS (was 1.8e-4).
- [ ] **Next (1088x1920, 4 steps, 85 s):** the VAE's remaining costs are the mid-block attention (about 3 s, head dimension 512, scalar bmm path; the fused kernel is for dimension 128) and the 1x1 and output convolutions (about 2.7 s on the direct kernel; a 1x1 convolution is a GEMM with the weights already in the GEMM layout, plus a bias add). The transformer call is about 17 s and is still the bulk of the render.
- [x] **8 GB budget.** Resolved by streaming: each stage (text encoder, transformer, VAE decoder) reads its weights from disk when it runs and frees them after, so the 7.75 GB transformer and 8.05 GB text encoder are never resident together. Measured peaks on the RTX 3050: 5.07 GiB for the full 1088x1920 render (set by the VAE decode), 1.90 GiB for one transformer call at full-frame length. FP8 weights and CPU text encoding were not needed, so no quality cost was taken.
- [ ] Forward-pass compute in Vulkan SPIR-V shaders in `src/diffusion/` (replaces the earlier WGSL UNet plan)
- [ ] Decoder for the chosen model's latents in `src/diffusion/vae.rs`
- [ ] Character-consistency method for the chosen model (replaces the IP-Adapter and AnimateDiff items). Video motion models are not researched yet.
- [ ] Quantization or layer swapping to fit the chosen model in the VRAM budget
- [ ] Benchmark on RTX 3050 8 GB: target about 45 s per 2 s clip, peak VRAM about 6.5 GB

## Phase 4: Post-production

- [~] `post_prod/colorist.rs`: LUT application. **Done on the CPU** (`src/colorist.rs`, trilinear `.cube`), not on the GPU, and tpt-colour is not used.
- [x] `post_prod/typesetter.rs`: karaoke subtitles via tpt-text layout
- [x] `post_prod/mixer.rs`: voiceover, music, and SFX with auto-ducking (SFX ducks at half the music's depth). SFX input is `clips[].sfx`.
- [x] Replace symphonia with tpt-cadence decoders: WAV, FLAC, MP3, Opus (Ogg), and Vorbis (Ogg). Format is detected from the file's bytes. AAC is rejected by name. Tested with real files at 44.1, 22.05, 48, and 32 kHz (`cargo test` and a full render).
- [x] Resampling to 48 kHz: windowed-sinc (`src/resample.rs`), tested for length, DC level, and a 1 kHz tone's frequency and amplitude.
- [x] Replace symphonia's container work: closed without tpt-kinetix-demux. The pipeline takes no video container input, and Ogg is demuxed inside the tpt-av-cadence crates. Revisit if video input is added.
- [x] Remove symphonia from the dependency tree (`cargo tree -i symphonia` finds nothing)

## Phase 5: Export

- [x] AV1 encode through tpt-kinetix-av1 with tile, thread, and speed tuning (`src/export.rs`, `EncodeTuning`)
- [x] Benchmark at 1080x1920 on this machine (numbers in the README). The 320x240 snapshot is superseded.
- [ ] Upscale the diffusion output to 1080p with a GPU upscaler (Vulkan compute, not wgpu). **Not started:** there is no diffusion output to upscale yet.
- [x] Sweep speed presets, tile counts, and thread counts on this machine. [~] Quality is not measured on real footage, so the "fastest acceptable quality" choice is not validated.
- [x] MP4 muxing with an `av01` track. **Uses `tpt-kinetix-mux` (`Mp4Writer`)**, not the `mp4` crate. The `av1C` config comes from the encoder's sequence header. Verified with ffprobe and a full decode.
- [~] Inject title, description, and tags metadata. Title and tags show in ffprobe. Description is written (`©des`) but ffprobe does not show it. See the Risks section on YouTube.
- [x] Measure export speed and record the result in the README

## Phase 6: Integration

- [x] `examples/sample/`: a two-clip sample script with dialogue, voiceover, music, and a font
- [~] End-to-end run: script to `episode_01.mp4` with metadata. **Done with placeholder frames**, which is the pipeline without diffusion. A real episode needs Phase 3.
- [x] Record output timings in the README. Output quality is not recorded yet (see Phase 5).

## Phase 7: Release hygiene

- [x] `cargo deny check licenses` passes
- [x] `THIRD_PARTY.md` lists all dependencies and their licenses (generated from `cargo deny list`)
- [~] Model-weight license notices are shown in the README and THIRD_PARTY.md. **Not shown in the app:** there are no weights yet.
- [ ] Decide whether to publish to GitHub. **Skipped:** publishing was excluded from this round by your instruction.

## Later (after the vertical slice)

- [ ] Other 8 GB GPU profiles: minimum spec, a `shaderFloat16` and cooperative-matrix startup check (Vulkan), and tests on a non-NVIDIA card
- [ ] egui native UI (tpt-appfront)
- [ ] Linux and macOS builds
- [ ] Hardware-assisted encoding paths (none exist for the RTX 3050)

## Risks and open items

- **Diffusion (Phase 3) is not built.** It is the largest risk, and nothing in this file's Phase 3 is done. The placeholder generator is for pipeline tests only and does not produce character footage.
- **Real-time export.** At speed 6 with tuning, encoding is about 0.10 s per frame at 1080x1920. That is roughly 3x slower than 30 fps. The spec's "real-time export" target is not met.
- **AAC is excluded.** Voiceover, music, and SFX must be WAV, FLAC, MP3, Opus, or Vorbis. All five are wired. AAC files are rejected with a licensing error.
- **Audio is not in the MP4.** The mix is written to a separate WAV. Putting audio in the MP4 needs a codec decision: AAC is excluded, and Opus-in-MP4 is not verified for YouTube.
- **YouTube and embedded metadata.** YouTube sets its title and description from the upload form or the API, not from MP4 metadata. The embedded tags mainly help other tools. The spec's "metadata injection for YouTube optimization" will not do what it implies. Decide whether to drop it or send metadata through the YouTube API.
- **rav1e build requirements.** The `asm` feature needs NASM on `PATH`. Builds without NASM fail. The README documents this.
- **Quality is unmeasured.** The speed presets and tile layouts were compared on a gradient. Real footage may change the choice.
- **Model choice is open.** SD 1.5 (CreativeML OpenRAIL-M) is excluded by decision 2. No replacement is chosen, and the candidate licenses and sizes are not yet verified on their model cards.
- **Shader build.** Shaders are compiled to SPIR-V with `glslc` (Vulkan SDK). Changing a `.comp` file means rebuilding its `.spv` and committing both.
- **8 GB VRAM budget.** The 6.5 GiB ceiling is enforced for buffers the pipeline allocates. It has not been measured against a real diffusion model.
