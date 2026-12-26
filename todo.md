# tpt-microdrama: TODO

Source of truth: [spec.txt](spec.txt). Tick items as they finish.

Legend: `[x]` done and checked, `[~]` partly done (the note says what is missing), `[ ]` not started.

## Decisions (locked)

- [x] License: dual `MIT OR Apache-2.0`, copyright holder "TPT Solutions"
- [x] Dependencies: permissive only. Apache-2.0-only and MPL-2.0 are banned. Dual MIT/Apache crates are allowed.
- [x] Export codec: AV1 via `rav1e` (BSD-2-Clause), not H.264. Replaces the spec's H.264 wording.
- [x] Model weights (SD 1.5, AnimateDiff, IP-Adapter): downloaded at runtime, never bundled. The app shows their license on first run.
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
- [x] Unit tests. [~] Visual golden test: not done. A sample frame was checked by eye (`output/frame15.png`, subtitle centred with the active word highlighted).

## Phase 2: Core skeleton

- [x] `src/lib.rs`: public API
- [x] `src/pipeline.rs`: state machine (script, generate, grade, subtitle, encode, mix, mux)
- [x] Parse `script.yaml` and character descriptions (characters are parsed and passed to the generator; no generator uses them yet)
- [x] Ping-pong buffer manager with a 6.5 GiB ceiling (`src/buffers.rs`), tested
- [x] CLI entry point: `tpt-microdrama render script.yaml` (plus `check` and `bench-encode`)

## Phase 3: Diffusion (highest risk)

**Not started.** The render command stops with a clear message unless `--placeholder` is given.

Spike done: [docs/spike-phase3-gpu.md](docs/spike-phase3-gpu.md), code in [spike/gpu-probe](spike/gpu-probe).

- [x] Spike: WGSL on the RTX 3050 works in f16 on wgpu 31. A tuned f32 GEMM reaches 1.7 TFLOP/s.
- [ ] **Decision needed:** wgpu brings in Apache-2.0-only crates (`codespan-reporting`, `spirv`, and the GL stack). Allow them as a named exception, or move to raw Vulkan. The spike assumes an exception. See the spike doc.
- [ ] Packed-f16 register-blocked GEMM (the f16 path is not faster yet)
- [ ] Implicit-GEMM 3x3 convolution, measured on SD 1.5 layer shapes
- [ ] Load SD 1.5 weights (safetensors), with runtime download and license prompt. Needs approval first: about 4 GB, use-restricted license.
- [ ] FP16 UNet WGSL compute shaders in `src/diffusion/unet.rs`
- [ ] VAE latent decode in `src/diffusion/vae.rs`
- [ ] AnimateDiff motion module
- [ ] IP-Adapter embedding injection into the UNet shader (character identity)
- [ ] Layer swapping to stay within 4 GB for the model
- [ ] Benchmark on RTX 3050 8 GB: target about 45 s per 2 s clip, peak VRAM about 6.5 GB

## Phase 4: Post-production

- [~] `post_prod/colorist.rs`: LUT application. **Done on the CPU** (`src/colorist.rs`, trilinear `.cube`), not on the GPU, and tpt-colour is not used.
- [x] `post_prod/typesetter.rs`: karaoke subtitles via tpt-text layout
- [~] `post_prod/mixer.rs`: voiceover and music with auto-ducking via `tpt-av-cadence-wav`. **Not done:** SFX (no SFX input exists in the script yet), and only 48 kHz WAV input (no resampler).
- [~] Replace symphonia with tpt-cadence decoders. **Only WAV is wired.** FLAC, MP3, Opus, and Vorbis are not used yet, so their crates are not in `Cargo.toml`. AAC is excluded.
- [~] Replace symphonia's container work with tpt-kinetix-demux. **Not wired:** the pipeline reads no container input yet.
- [x] Remove symphonia from the dependency tree (`cargo tree -i symphonia` finds nothing)

## Phase 5: Export

- [x] AV1 encode through tpt-kinetix-av1 with tile, thread, and speed tuning (`src/export.rs`, `EncodeTuning`)
- [x] Benchmark at 1080x1920 on this machine (numbers in the README). The 320x240 snapshot is superseded.
- [ ] Upscale SD 1.5 output to 1080p with a GPU upscaler in tpt-kinetix. **Not started:** there is no diffusion output to upscale yet.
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

- [ ] Other 8 GB GPU profiles: minimum spec, a `SHADER_F16` startup check, and tests on a non-NVIDIA card
- [ ] egui native UI (tpt-appfront)
- [ ] Linux and macOS builds
- [ ] Hardware-assisted encoding paths (none exist for the RTX 3050)

## Risks and open items

- **Diffusion (Phase 3) is not built.** It is the largest risk, and nothing in this file's Phase 3 is done. The placeholder generator is for pipeline tests only and does not produce character footage.
- **Real-time export.** At speed 6 with tuning, encoding is about 0.10 s per frame at 1080x1920. That is roughly 3x slower than 30 fps. The spec's "real-time export" target is not met.
- **AAC is excluded.** Voiceover and SFX must be WAV, FLAC, MP3, Opus, or Vorbis. Only WAV is wired so far.
- **Audio is not in the MP4.** The mix is written to a separate WAV. Putting audio in the MP4 needs a codec decision: AAC is excluded, and Opus-in-MP4 is not verified for YouTube.
- **YouTube and embedded metadata.** YouTube sets its title and description from the upload form or the API, not from MP4 metadata. The embedded tags mainly help other tools. The spec's "metadata injection for YouTube optimization" will not do what it implies. Decide whether to drop it or send metadata through the YouTube API.
- **rav1e build requirements.** The `asm` feature needs NASM on `PATH`. Builds without NASM fail. The README documents this.
- **Quality is unmeasured.** The speed presets and tile layouts were compared on a gradient. Real footage may change the choice.
- **SD 1.5 weights are CreativeML OpenRAIL-M**, which has use restrictions. The runtime-download approach keeps them out of the repo, but users must accept the terms.
- **8 GB VRAM budget.** The 6.5 GiB ceiling is enforced for buffers the pipeline allocates. It has not been measured against a real diffusion model.
