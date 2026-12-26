# tpt-microdrama: TODO

Source of truth: [spec.txt](spec.txt). Tick items as they finish.

## Decisions (locked)

- [x] License: dual `MIT OR Apache-2.0`, copyright holder "TPT Solutions"
- [x] Dependencies: permissive only. Apache-2.0-only and MPL-2.0 are banned. Dual MIT/Apache crates are allowed.
- [x] Export codec: AV1 via `rav1e` (BSD-2-Clause), not H.264. Replaces the spec's H.264 wording.
- [x] Model weights (SD 1.5, AnimateDiff, IP-Adapter): downloaded at runtime, never bundled. The app shows their license on first run.
- [x] Scope: vertical slice first, including diffusion (see Risks).
- [x] Platform: Windows first, CLI first. egui UI comes after the slice. Linux stays buildable.
- [x] Hardware: RTX 3050 (8 GB) only for v1. Other 8 GB GPU profiles come later.
- [x] `tpt-text` gets built before the typesetter.
- [x] tpt-* crates are local at `d:\Programming\1PRODUCTION\Open Source\` and are used as path dependencies. Five have code and are `MIT OR Apache-2.0`. `tpt-text` has no code yet.
- [x] Git: local repo only. No GitHub push.
- [x] Replace symphonia with tpt-cadence (audio) and tpt-kinetix-demux (containers).
- [x] Encoder speed: tuned rav1e through tpt-kinetix-av1 (pure Rust, no new deps). SVT-AV1 is not used.
- [x] AAC: excluded entirely (licensing). No decode, no encode.
- [x] GPU AV1 encode: not available. RTX 3050 has NVDEC AV1 decode only, no NVENC AV1 encode. Encoding is CPU-only.
- [x] Output resolution: 1080x1920 (9:16 vertical), confirmed.

## Phase 0: Housekeeping

- [x] Update [spec.txt](spec.txt): license line, Apache wording, H.264 to AV1, AAC excluded, 1080x1920, weights handling
- [x] `git init` in this folder
- [x] Add `LICENSE-MIT` and `LICENSE-APACHE` (copyright "TPT Solutions")
- [x] Create `Cargo.toml` with `license = "MIT OR Apache-2.0"` and path deps to the tpt crates (+ placeholder `src/lib.rs`)
- [x] Add `deny.toml` for cargo-deny: allow MIT, BSD-2/3, ISC, Zlib, Unicode, NCSA. Plain Apache-2.0 is not allowed, so Apache-only fails. `cargo deny check licenses` passes.
- [x] Add `README.md` (license section, dependency policy, model-weights note)
- [x] Add `.gitignore` (`target/`, model weights, output MP4s)

## Phase 1: tpt-text (prerequisite)

- [ ] Check the tpt-text repo: currently only `spec.txt` and `TODO.md`, no code
- [ ] Implement glyph loading and rasterisation
- [ ] Implement animated, karaoke-style highlight timing
- [ ] Render text onto GPU textures via tpt-kinetix
- [ ] Unit tests and one visual golden test

## Phase 2: Core skeleton

- [ ] `src/lib.rs`: public API
- [ ] `src/pipeline.rs`: main state machine (script, generate, post, export)
- [ ] Parse `script.yaml` and character descriptions
- [ ] Define the ping-pong buffer manager with a 6.5 GB VRAM ceiling
- [ ] CLI entry point: `tpt-microdrama render script.yaml`

## Phase 3: Diffusion (highest risk)

- [ ] Load SD 1.5 weights (safetensors), with runtime download and license prompt
- [ ] FP16 UNet WGSL compute shaders in `src/diffusion/unet.rs`
- [ ] VAE latent decode in `src/diffusion/vae.rs`
- [ ] AnimateDiff motion module
- [ ] IP-Adapter embedding injection into the UNet shader (character identity)
- [ ] Layer swapping to stay within 4 GB for the model
- [ ] Benchmark on RTX 3050 8 GB: target about 45 s per 2 s clip, peak VRAM about 6.5 GB

## Phase 4: Post-production

- [ ] `post_prod/colorist.rs`: LUT application via tpt-colour, on GPU
- [ ] `post_prod/typesetter.rs`: karaoke subtitles via tpt-text
- [ ] `post_prod/mixer.rs`: voiceover, SFX, and music layering with auto-ducking via tpt-cadence
- [ ] Replace symphonia with tpt-cadence decoders (WAV, AIFF, FLAC, MP3, Opus, Vorbis). AAC is excluded: no AAC decode or encode, because of licensing.
- [ ] Replace symphonia's container work with tpt-kinetix-demux (MP4, MKV, MPEG-TS, OGG)
- [ ] Remove symphonia from the dependency tree and confirm with `cargo tree`

## Phase 5: Export

- [ ] AV1 encode through tpt-kinetix-av1 (wraps rav1e, BSD-2-Clause), with tile, thread, and speed tuning
- [ ] Benchmark at 1080p (1080x1920 if vertical) on the target CPU, not just 320x240 (existing snapshot is 320x240 only)
- [ ] Upscale SD 1.5 output (native 512-class frames) to 1080p with a GPU upscaler in tpt-kinetix
- [ ] Sweep speed presets, tile counts, and thread counts on the target CPU; record the fastest setting that stays within acceptable quality
- [ ] MP4 muxing via tpt-media (`mp4` crate, MIT)
- [ ] Inject title, description, and tags metadata
- [ ] Measure export speed and record the result (see Risks)

## Phase 6: Integration

- [ ] `examples/`: sample script and character
- [ ] End-to-end run: script to `episode_01.mp4` with metadata
- [ ] Record output quality and timings in the README

## Phase 7: Release hygiene

- [ ] `cargo deny check licenses` passes
- [ ] `THIRD_PARTY.md` lists all dependencies and their licenses
- [ ] Model-weight license notices are shown in the app and in the README
- [ ] Decide whether to publish to GitHub (not done yet)

## Later (after the vertical slice)

- [ ] Other 8 GB GPU profiles: minimum spec, a `SHADER_F16` startup check, and tests on a non-NVIDIA card
- [ ] egui native UI (tpt-appfront)
- [ ] Linux and macOS builds
- [ ] Hardware-assisted encoding paths

## Risks and open items

- **Diffusion in the first slice** is the largest risk. It may take much longer than the rest combined. Fallback: ship the slice with pre-generated clips and move diffusion to its own milestone.
- **rav1e speed.** AV1 software encoding is usually well below real time. The spec's "real-time export" target may not be reachable. Measure in Phase 5 and update the target.
- **AAC is excluded** by decision (licensing). Voiceover and SFX inputs must be WAV, FLAC, MP3, Opus, or Vorbis. Reject AAC input with a clear error.
- **RTX 3050 has no hardware AV1 encode.** NVENC AV1 encoding needs an RTX 40-series (Ada) or newer. The spec's "hardware-assisted" export path is not available on the target card.
- **SD 1.5 weights are CreativeML OpenRAIL-M**, which has use restrictions. The runtime-download approach keeps them out of the repo, but users must accept the terms.
- **8 GB VRAM budget.** The 6.5 GB peak is a target, not yet measured.
