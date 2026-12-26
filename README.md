# tpt-microdrama

Local-first orchestration engine for generating AI-driven vertical short dramas.
It turns a YAML script into a 1080x1920 AV1 MP4 for YouTube Shorts, targeting
an RTX 3050 (8 GB VRAM).

Status: early development. The pipeline runs end to end with placeholder
frames. **The diffusion engine (Phase 3) is not built yet**, so real
character footage is not produced. See [spec.txt](spec.txt) and
[todo.md](todo.md) for the design and the checklist.

## Quick start

```text
cargo build --release
target\release\tpt-microdrama.exe check examples\sample\script.yaml
target\release\tpt-microdrama.exe render examples\sample\script.yaml --out output\sample_ep1.mp4 --placeholder
```

`render` without `--placeholder` fails with "not implemented" until the
diffusion engine exists.

Commands:

- `check <script.yaml>`: validate a script and print its length.
- `render <script.yaml> [--out FILE] [--placeholder]`: write the MP4 and a
  48 kHz mix WAV next to it.
- `bench-encode [--frames N]`: time the AV1 encoder on 1080x1920 frames.

Encoder flags for `render` and `bench-encode`: `--speed N`, `--quantizer N`,
`--threads N`, `--tile-cols N`, `--tile-rows N`.

## Build requirements

- Rust 1.82 or newer.
- **NASM** on `PATH`. rav1e's SIMD assembly (the `asm` feature) is built with
  it. On Windows, `scoop install nasm` works.
- The sibling TPT crates in the `Open Source` folder (path dependencies).

## Script format

See [examples/sample/script.yaml](examples/sample/script.yaml). Key fields:

- `fps` (1 to 60, default 30). Output is always 1080x1920.
- `clips[].duration_s` (default 2.0, at most 60).
- `clips[].dialogue[]`: subtitle lines with `start_s` and `end_s` relative to
  the clip. Words are highlighted in karaoke style as they are sung.
- `clips[].voiceover`, `clips[].music`, `clips[].sfx`: audio files in WAV,
  FLAC, MP3, Opus (in Ogg), or Vorbis (in Ogg), at any sample rate. Input is
  resampled to 48 kHz. The voiceover plays at full level, the music is ducked
  under it, and the SFX sits lower and ducks at half the music's depth. The
  format is detected from the file contents, not the extension. AAC is excluded
  entirely and is rejected by name.
- `clips[].lut`: a `.cube` 3D LUT, applied before subtitles.
- `font`: a TTF or OTF file, required when any clip has dialogue.

## Pipeline

1. Parse and validate the script.
2. For each clip, generate frames (placeholder for now), apply the LUT, draw
   subtitles with `tpt-text` layout, and encode each frame as it streams.
3. Mix voiceover, music and SFX per clip, and write the mix WAV.
4. Mux the AV1 video into an MP4 with an `av01` track and metadata.

Memory use is tracked against a 6.5 GiB ceiling (`buffers.rs`). Frames
stream through a ping-pong pair and are never all held in memory.

## Measured encode speed

Measured on the development machine (Windows 11, 20 logical cores), CPU only,
1080x1920 synthetic gradient frames. These are the numbers from this machine,
not a general claim.

| Configuration | Time per frame |
|---|---|
| Upstream default: one tile, no threading, no asm | 2.41 s |
| Threading enabled (`threading` feature) | 2.29 s, 0.59 s with 4x2 tiles |
| Threading + asm, 8x4 tiles, speed 6 (default) | 0.13 s |
| Threading + asm, 4x2 tiles, speed 10 | 0.09 s |

A full sample render (120 frames, grading, subtitles, encode) takes 12.2 s.
That is about 0.10 s per frame, roughly 3x slower than 30 fps real time. A
one-minute episode (1800 frames) is about 3 minutes to encode.

Quality was not measured on real footage. The test content is a gradient, so
the speed-versus-quality choice is not yet validated.

## Why the encoder needed two feature flags

`tpt-kinetix-av1` depends on rav1e with `default-features = false`, which
drops the `threading` and `asm` features. This crate re-enables both in its
own `Cargo.toml`. Features unify across the graph, so no change to the
tpt-kinetix repo was needed.

## License

Dual-licensed under either of:

- MIT License ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option.

Copyright TPT Solutions. Third-party licenses are listed in
[THIRD_PARTY.md](THIRD_PARTY.md).

## Dependency policy

- Every dependency must have an MIT option, or be BSD, ISC, Zlib, NCSA,
  Unicode-3.0, CDLA-Permissive-2.0, or BSL-1.0.
- Apache-2.0-only, MPL-2.0, and GPL/LGPL/AGPL dependencies are rejected.
- AAC is excluded entirely for licensing reasons.
- `cargo deny check licenses` enforces this (see [deny.toml](deny.toml)).

## Assets

- `assets/fonts/NotoSans-Regular.ttf`: SIL Open Font License 1.1
  (`assets/fonts/OFL.txt`).

## Model weights

Diffusion model weights are not bundled. They will be downloaded at runtime,
with their licenses shown before download.

Only open-license weights are used (decision 2). SD 1.5 with AnimateDiff and
IP-Adapter is not used, because its CreativeML OpenRAIL-M license has use
restrictions. The replacement model is not chosen yet, and this is not
implemented.

## Hardware notes

The RTX 3050 has no hardware AV1 encoder, so export is CPU-only.
