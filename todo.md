# tpt-microdrama: TODO

Source of truth: [spec.txt](spec.txt). Tick items as they finish.

## Decisions (locked)

- [x] License: dual `MIT OR Apache-2.0`, copyright holder "TPT Solutions"
- [x] Dependencies: permissive only. Apache-2.0-only and MPL-2.0 are banned. Dual MIT/Apache crates are allowed.
- [x] Export codec: AV1 via `rav1e` (BSD-2-Clause), not H.264. Replaces the spec's H.264 wording.
- [x] Model weights (SD 1.5, AnimateDiff, IP-Adapter): downloaded at runtime, never bundled. The app shows their license on first run.
- [x] Scope: vertical slice first, including diffusion (see Risks).
- [x] Platform: Windows first, CLI first. egui UI comes after the slice. Linux stays buildable.
- [x] `tpt-text` gets built before the typesetter.
- [x] tpt-* crates are local at `d:\Programming\1PRODUCTION\Open Source\` and are used as path dependencies. Five have code and are `MIT OR Apache-2.0`. `tpt-text` has no code yet.
- [x] Git: local repo only. No GitHub push.

## Phase 0: Housekeeping

- [ ] Update [spec.txt](spec.txt): license line, Apache wording, H.264 to AV1, weights handling, `tpt-text` prerequisite
- [x] `git init` in this folder
- [ ] Add `LICENSE-MIT` and `LICENSE-APACHE` (copyright "TPT Solutions")
- [ ] Create `Cargo.toml` with `license = "MIT OR Apache-2.0"` and path deps to the tpt crates
- [ ] Add `deny.toml` for cargo-deny: allow MIT, Apache-2.0 (only as part of a dual license), BSD-2/3, ISC, Zlib, Unicode. Fail on Apache-2.0-only and MPL-2.0.
- [ ] Add `README.md` (license section, dependency policy, model-weights note)
- [ ] Add `.gitignore` (`target/`, model weights, output MP4s)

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
- [ ] Replace symphonia (MPL-2.0) with an MIT/BSD/Apache-dual decoder, or get an approved exception

## Phase 5: Export

- [ ] AV1 encode via `rav1e` (BSD-2-Clause)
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

- [ ] egui native UI (tpt-appfront)
- [ ] Linux and macOS builds
- [ ] Hardware-assisted encoding paths

## Risks and open items

- **Diffusion in the first slice** is the largest risk. It may take much longer than the rest combined. Fallback: ship the slice with pre-generated clips and move diffusion to its own milestone.
- **rav1e speed.** AV1 software encoding is usually well below real time. The spec's "real-time export" target may not be reachable. Measure in Phase 5 and update the target.
- **symphonia is MPL-2.0**, which breaks the permissive-only rule. Phase 4 needs a replacement or a documented exception.
- **SD 1.5 weights are CreativeML OpenRAIL-M**, which has use restrictions. The runtime-download approach keeps them out of the repo, but users must accept the terms.
- **8 GB VRAM budget.** The 6.5 GB peak is a target, not yet measured.
