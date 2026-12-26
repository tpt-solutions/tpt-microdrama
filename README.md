# tpt-microdrama

Local-first orchestration engine for generating AI-driven vertical short dramas.
It turns a text script into a 1080x1920 MP4 ready for YouTube Shorts, on an
RTX 3050 (8 GB VRAM).

Status: early development. See [spec.txt](spec.txt) for the design and
[todo.md](todo.md) for the task checklist.

## License

Dual-licensed under either of:

- MIT License ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option.

Copyright TPT Solutions.

## Dependency policy

- Every dependency must be available under MIT, or under a dual
  MIT OR Apache-2.0 license (choosing MIT).
- Apache-2.0-only, MPL-2.0, and GPL/LGPL/AGPL dependencies are not allowed.
- AAC audio is excluded entirely for licensing reasons.
- `cargo deny check licenses` enforces this policy (see [deny.toml](deny.toml)).

## Model weights

Diffusion model weights (SD 1.5, AnimateDiff, IP-Adapter) are not bundled and
are not MIT/Apache. They are downloaded at runtime on first use, and their
licenses are shown before download. SD 1.5 is under CreativeML OpenRAIL-M,
which has use restrictions.

## Hardware notes

The RTX 3050 has no hardware AV1 encoder. Export is CPU-only, through tuned
rav1e via `tpt-kinetix-av1`.
