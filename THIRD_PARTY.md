# Third-party licenses

Generated from the dependency graph with `cargo deny --all-features list`. Regenerate after dependency changes.

Total: 237 crate entries.

Every dependency is MIT, Apache-2.0 (only as one option of a dual license), BSD, ISC, Zlib, NCSA, Unicode-3.0, CDLA-Permissive-2.0, or BSL-1.0. `deny.toml` enforces this. Dual-licensed crates are used under their permissive option.

A crate appears under every license option its manifest offers, so it can be listed under `Apache-2.0` even when we use it under `MIT`. Examples checked against their manifests: `r-efi` is `MIT OR Apache-2.0 OR LGPL-2.1-or-later` and `memchr` is `Unlicense OR MIT`, so both are used under MIT. An entry only counts as Apache-only if it has no permissive option, and `cargo deny` rejects that case.

The `tpt-*` path crates come from the sibling `Open Source` folders and are `MIT OR Apache-2.0`.

Model weights are not listed here. They are not bundled, and the model is not yet chosen (decision 2: open-license weights only). Its license will be shown at download time once that code exists.

Bundled assets: `assets/fonts/NotoSans-Regular.ttf` is under the SIL Open Font License 1.1 (see `assets/fonts/OFL.txt`).

## Apache-2.0 (101)

- aes 0.9.4
- aligned 0.4.3
- anyhow 1.0.105
- arbitrary 1.5.0
- arrayvec 0.7.9
- as-slice 0.2.1
- ash 0.38.0+1.3.281
- autocfg 1.5.2
- bitflags 2.13.2
- bitstream-io 4.10.0
- block-buffer 0.12.3
- bumpalo 3.20.4
- bytemuck 1.25.2
- cc 1.16.0
- cfg-if 1.0.5
- cipher 0.5.3
- cpubits 0.1.1
- cpufeatures 0.3.2
- crossbeam-deque 0.8.8
- crossbeam-epoch 0.9.21
- crossbeam-utils 0.8.23
- crypto-common 0.2.2
- ctr 0.10.1
- either 1.19.0
- equivalent 1.0.3
- find-msvc-tools 0.1.18
- getrandom 0.3.4
- getrandom 0.4.4
- hashbrown 0.17.2
- hybrid-array 0.4.16
- indexmap 2.15.0
- inout 0.2.6
- itertools 0.14.0
- itoa 1.0.19
- jobserver 0.1.36
- libc 0.2.192
- libfuzzer-sys 0.4.13
- log 0.4.35
- nasm-rs 0.3.2
- no_std_io2 0.9.4
- num-bigint 0.4.8
- num-derive 0.4.2
- num-integer 0.1.47
- num-rational 0.4.2
- num-traits 0.2.19
- paste 1.0.15
- pastey 0.1.1
- ppv-lite86 0.2.21
- proc-macro2 1.0.108
- profiling 1.0.18
- profiling-procmacros 1.0.18
- quote 1.0.47
- r-efi 5.3.0
- r-efi 7.2.0
- rand 0.9.5
- rand_chacha 0.9.0
- rand_core 0.9.5
- rayon 1.12.0
- rayon-core 1.13.0
- rustversion 1.0.23
- ryu 1.0.23
- serde 1.0.230
- serde_core 1.0.230
- serde_derive 1.0.230
- serde_json 1.0.157
- shlex 2.0.1
- smallvec 1.16.7
- stable_deref_trait 1.2.1
- syn 2.0.119
- syn 3.0.10
- thiserror 2.0.24
- thiserror-impl 2.0.24
- tpt-av-cadence-core 0.1.0
- tpt-av-cadence-flac 0.1.0
- tpt-av-cadence-mp3 0.1.0
- tpt-av-cadence-ogg 0.1.0
- tpt-av-cadence-opus 0.1.0
- tpt-av-cadence-vorbis 0.1.0
- tpt-av-cadence-wav 0.1.0
- tpt-kinetix-av1 0.3.0
- tpt-kinetix-core 0.3.0
- tpt-kinetix-mux 0.3.0
- tpt-microdrama 0.1.0
- tpt-text 0.1.0
- tpt-text-linebreak 0.1.0
- ttf-parser 0.25.1
- typenum 1.20.1
- unicode-bidi 0.3.18
- unicode-bidi-mirroring 0.4.0
- unicode-ccc 0.4.0
- unicode-ident 1.0.27
- unicode-properties 0.1.5
- unicode-script 0.5.9
- wasip2 1.0.4+wasi-0.2.12
- wasm-bindgen 0.2.131
- wasm-bindgen-macro 0.2.131
- wasm-bindgen-macro-support 0.2.131
- wasm-bindgen-shared 0.2.131
- windows-link 0.2.1
- wit-bindgen 0.57.1
- zerocopy 0.8.66

## Apache-2.0 WITH LLVM-exception (2)

- wasip2 1.0.4+wasi-0.2.12
- wit-bindgen 0.57.1

## BSD-2-Clause (4)

- av1-grain 0.2.5
- rav1e 0.8.1
- v_frame 0.3.9
- zerocopy 0.8.66

## BSL-1.0 (1)

- ryu 1.0.23

## ISC (1)

- libloading 0.8.9

## LGPL-2.1-or-later (2)

- r-efi 5.3.0
- r-efi 7.2.0

## MIT (121)

- aes 0.9.4
- aligned 0.4.3
- aligned-vec 0.6.4
- anyhow 1.0.105
- arbitrary 1.5.0
- arg_enum_proc_macro 0.3.4
- arrayvec 0.7.9
- as-slice 0.2.1
- ash 0.38.0+1.3.281
- autocfg 1.5.2
- av-scenechange 0.14.1
- bitflags 2.13.2
- bitstream-io 4.10.0
- block-buffer 0.12.3
- built 0.8.1
- bumpalo 3.20.4
- bytemuck 1.25.2
- cc 1.16.0
- cfg-if 1.0.5
- cipher 0.5.3
- core_maths 0.1.1
- cpubits 0.1.1
- cpufeatures 0.3.2
- crossbeam-deque 0.8.8
- crossbeam-epoch 0.9.21
- crossbeam-utils 0.8.23
- crypto-common 0.2.2
- ctr 0.10.1
- either 1.19.0
- equator 0.4.2
- equator-macro 0.4.2
- equivalent 1.0.3
- find-msvc-tools 0.1.18
- getrandom 0.3.4
- getrandom 0.4.4
- hashbrown 0.17.2
- hybrid-array 0.4.16
- indexmap 2.15.0
- inout 0.2.6
- interpolate_name 0.2.4
- itertools 0.14.0
- itoa 1.0.19
- jobserver 0.1.36
- libc 0.2.192
- libfuzzer-sys 0.4.13
- libm 0.2.16
- log 0.4.35
- maybe-rayon 0.1.1
- memchr 2.8.4
- nasm-rs 0.3.2
- new_debug_unreachable 1.0.6
- no_std_io2 0.9.4
- nom 8.0.0
- noop_proc_macro 0.3.0
- num-bigint 0.4.8
- num-derive 0.4.2
- num-integer 0.1.47
- num-rational 0.4.2
- num-traits 0.2.19
- paste 1.0.15
- pastey 0.1.1
- ppv-lite86 0.2.21
- proc-macro2 1.0.108
- profiling 1.0.18
- profiling-procmacros 1.0.18
- quote 1.0.47
- r-efi 5.3.0
- r-efi 7.2.0
- rand 0.9.5
- rand_chacha 0.9.0
- rand_core 0.9.5
- rayon 1.12.0
- rayon-core 1.13.0
- rustversion 1.0.23
- rustybuzz 0.20.1
- serde 1.0.230
- serde_core 1.0.230
- serde_derive 1.0.230
- serde_json 1.0.157
- serde_yaml_ng 0.10.0
- shlex 2.0.1
- simd_helpers 0.1.1
- smallvec 1.16.7
- spin 0.12.3
- stable_deref_trait 1.2.1
- syn 2.0.119
- syn 3.0.10
- thiserror 2.0.24
- thiserror-impl 2.0.24
- tpt-av-cadence-core 0.1.0
- tpt-av-cadence-flac 0.1.0
- tpt-av-cadence-mp3 0.1.0
- tpt-av-cadence-ogg 0.1.0
- tpt-av-cadence-opus 0.1.0
- tpt-av-cadence-vorbis 0.1.0
- tpt-av-cadence-wav 0.1.0
- tpt-kinetix-av1 0.3.0
- tpt-kinetix-core 0.3.0
- tpt-kinetix-mux 0.3.0
- tpt-microdrama 0.1.0
- tpt-text 0.1.0
- tpt-text-linebreak 0.1.0
- ttf-parser 0.25.1
- typenum 1.20.1
- unicode-bidi 0.3.18
- unicode-bidi-mirroring 0.4.0
- unicode-ccc 0.4.0
- unicode-ident 1.0.27
- unicode-properties 0.1.5
- unicode-script 0.5.9
- unsafe-libyaml 0.2.11
- wasip2 1.0.4+wasi-0.2.12
- wasm-bindgen 0.2.131
- wasm-bindgen-macro 0.2.131
- wasm-bindgen-macro-support 0.2.131
- wasm-bindgen-shared 0.2.131
- windows-link 0.2.1
- wit-bindgen 0.57.1
- y4m 0.8.0
- zerocopy 0.8.66
- zmij 1.0.23

## NCSA (1)

- libfuzzer-sys 0.4.13

## Unicode-3.0 (2)

- unicode-ident 1.0.27
- unicode-properties 0.1.5

## Unlicense (1)

- memchr 2.8.4

## Zlib (1)

- bytemuck 1.25.2
