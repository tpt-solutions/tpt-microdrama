//! Phase 3 spike: probe the RTX 3050 through wgpu, check f16 support, and
//! measure a tiled GEMM in WGSL (f32 and f16). GEMM stands in for the convolutions
//! that dominate a UNet; it is a throughput probe, not the model.

use std::time::Instant;
use wgpu::util::DeviceExt;

const TILE: u32 = 16;

fn wgsl(f16: bool) -> String {
    let (enable, t) = if f16 {
        ("enable f16;\n", "f16")
    } else {
        ("", "f32")
    };
    format!(
        r#"{enable}
struct Dims {{ m: u32, n: u32, k: u32, pad: u32 }}
@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> a: array<{t}>;
@group(0) @binding(2) var<storage, read> b: array<{t}>;
@group(0) @binding(3) var<storage, read_write> c: array<{t}>;
var<workgroup> ta: array<{t}, 256>;
var<workgroup> tb: array<{t}, 256>;

@compute @workgroup_size({TILE}, {TILE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {{
    let row = gid.y;
    let col = gid.x;
    var acc: {t} = {zero};
    let tiles = (dims.k + {TILE}u - 1u) / {TILE}u;
    for (var t = 0u; t < tiles; t = t + 1u) {{
        let ak = t * {TILE}u + lid.x;
        let bk = t * {TILE}u + lid.y;
        var av: {t} = {zero};
        var bv: {t} = {zero};
        if (row < dims.m && ak < dims.k) {{ av = a[row * dims.k + ak]; }}
        if (bk < dims.k && col < dims.n) {{ bv = b[bk * dims.n + col]; }}
        ta[lid.y * {TILE}u + lid.x] = av;
        tb[lid.y * {TILE}u + lid.x] = bv;
        workgroupBarrier();
        for (var i = 0u; i < {TILE}u; i = i + 1u) {{
            acc = acc + ta[lid.y * {TILE}u + i] * tb[i * {TILE}u + lid.x];
        }}
        workgroupBarrier();
    }}
    if (row < dims.m && col < dims.n) {{ c[row * dims.n + col] = acc; }}
}}
"#,
        zero = if f16 { "0.0h" } else { "0.0" },
    )
}

fn cpu_gemm(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            for j in 0..n {
                c[i * n + j] += av * b[p * n + j];
            }
        }
    }
    c
}

fn lcg_fill(n: usize, seed: &mut u32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((*seed >> 8) as f32 / (1u32 << 24) as f32) - 0.5
        })
        .collect()
}

fn f32_to_f16_bits(x: f32) -> u16 {
    // Round-to-nearest-even f32 -> f16 bit pattern (normal and subnormal range).
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Flush subnormal f16 to zero. Spike inputs lie in [-0.5, 0.5], so the
        // error is below 6e-5 and does not affect the throughput measurement.
        return sign;
    }
    let m = mant >> 13;
    let rem = mant & 0x1fff;
    let mut h = sign as u32 | ((e as u32) << 10) | m;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        h += 1;
    }
    h as u16
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // subnormal
            let mut e = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f800000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

struct Gemm {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    /// Output tile per workgroup (rows, cols).
    tile: (u32, u32),
}

fn build(device: &wgpu::Device, f16: bool) -> Gemm {
    build_src(device, &wgsl(f16), (TILE, TILE))
}

fn build_src(device: &wgpu::Device, src: &str, tile: (u32, u32)) -> Gemm {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gemm"),
        source: wgpu::ShaderSource::Wgsl(src.to_string().into()),
    });
    let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gemm-layout"),
        entries: &[
            entry(0, wgpu::BufferBindingType::Uniform),
            entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
            entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gemm"),
        layout: Some(&pl),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    Gemm {
        pipeline,
        layout,
        tile,
    }
}

/// Runs C = A * B on the GPU. `a_bytes`/`b_bytes` are already in the element format.
/// Returns (output bytes, seconds for `iters` dispatches).
fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    g: &Gemm,
    a_bytes: &[u8],
    b_bytes: &[u8],
    m: u32,
    n: u32,
    k: u32,
    elem: usize,
    iters: u32,
) -> (Vec<u8>, f64) {
    let dims = [m, n, k, 0u32];
    let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dims"),
        contents: bytemuck::cast_slice(&dims),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let abuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("a"),
        contents: a_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let bbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("b"),
        contents: b_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    // Storage bindings must be a multiple of 4 bytes (matters for f16 output).
    let out_size = ((m as u64) * (n as u64) * elem as u64).next_multiple_of(4);
    let cbuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("c"),
        size: out_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: out_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &g.layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: abuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: bbuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: cbuf.as_entire_binding() },
        ],
    });

    let groups_x = n.div_ceil(g.tile.1);
    let groups_y = m.div_ceil(g.tile.0);
    let mut elapsed = 0.0;
    let mut out = Vec::new();
    // One warm-up dispatch, then timed iterations.
    for round in 0..=iters {
        let start = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&g.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        if round == iters {
            enc.copy_buffer_to_buffer(&cbuf, 0, &readback, 0, out_size);
        }
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if round > 0 {
            elapsed += start.elapsed().as_secs_f64();
        }
    }
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    out.extend_from_slice(&slice.get_mapped_range().expect("mapped range"));
    readback.unmap();
    (out, elapsed)
}

fn main() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        println!("adapters:");
        for a in instance.enumerate_adapters(wgpu::Backends::VULKAN | wgpu::Backends::DX12).await {
            let i = a.get_info();
            println!("  {:?} {} ({:?}), driver {}", i.backend, i.name, i.device_type, i.driver_info);
        }
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .expect("no adapter");
        let info = adapter.get_info();
        let feats = adapter.features();
        let limits = adapter.limits();
        println!("\nselected: {:?} {}", info.backend, info.name);
        println!("SHADER_F16 supported: {}", feats.contains(wgpu::Features::SHADER_F16));
        println!("max_buffer_size: {} MiB", limits.max_buffer_size >> 20);
        println!("max_storage_buffer_binding_size: {} MiB", limits.max_storage_buffer_binding_size >> 20);
        println!("max_compute_workgroup_storage_size: {} B", limits.max_compute_workgroup_storage_size);
        println!("max_compute_invocations_per_workgroup: {}", limits.max_compute_invocations_per_workgroup);

        let f16_ok = feats.contains(wgpu::Features::SHADER_F16);
        let mut required = wgpu::Features::empty();
        if f16_ok {
            required |= wgpu::Features::SHADER_F16;
        }
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("spike"),
                    required_features: required,
                    required_limits: limits.clone(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    trace: wgpu::Trace::Off,
                    default_queue: Default::default(),
                },
            )
            .await
            .expect("device");

        // Correctness on a small, non-multiple-of-tile size.
        let (m, n, k) = (37usize, 29usize, 45usize);
        let mut seed = 7u32;
        let a = lcg_fill(m * k, &mut seed);
        let b = lcg_fill(k * n, &mut seed);
        let reference = cpu_gemm(&a, &b, m, n, k);

        let g32 = build(&device, false);
        let a32: Vec<u8> = bytemuck::cast_slice(&a).to_vec();
        let b32: Vec<u8> = bytemuck::cast_slice(&b).to_vec();
        let (out32, _) = run(&device, &queue, &g32, &a32, &b32, m as u32, n as u32, k as u32, 4, 0);
        let got32: &[f32] = bytemuck::cast_slice(&out32);
        let err32 = got32.iter().zip(&reference).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("\nf32 max abs error vs CPU ({m}x{k}x{n}): {err32:.2e}");

        if f16_ok {
            let g16 = build(&device, true);
            let a16: Vec<u8> = a.iter().flat_map(|&x| f32_to_f16_bits(x).to_le_bytes()).collect();
            let b16: Vec<u8> = b.iter().flat_map(|&x| f32_to_f16_bits(x).to_le_bytes()).collect();
            let (out16, _) = run(&device, &queue, &g16, &a16, &b16, m as u32, n as u32, k as u32, 2, 0);
            let got16: Vec<f32> = out16
                .chunks_exact(2)
                .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            let err16 = got16.iter().zip(&reference).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            println!("f16 max abs error vs CPU: {err16:.2e}");
        }

        // Register-blocked kernel: correctness on 128^3 (multiple of the 64x64 tile).
        let gt = build_src(&device, &tuned_scalar_wgsl(), (64, 64));
        let (tm, tn, tk) = (128usize, 128usize, 128usize);
        let ta = lcg_fill(tm * tk, &mut seed);
        let tb = lcg_fill(tk * tn, &mut seed);
        let tref = cpu_gemm(&ta, &tb, tm, tn, tk);
        let (tout, _) = run(
            &device, &queue, &gt,
            bytemuck::cast_slice(&ta), bytemuck::cast_slice(&tb),
            tm as u32, tn as u32, tk as u32, 4, 0,
        );
        let tgot: &[f32] = bytemuck::cast_slice(&tout);
        let terr = tgot.iter().zip(&tref).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("tuned f32 max abs error vs CPU (128^3): {terr:.2e}");

        // Throughput on a large square GEMM.
        let s: u32 = 2048;
        let big = (s as usize) * (s as usize);
        let flops = 2.0 * (s as f64).powi(3);
        let iters = 10;
        let a_big: Vec<f32> = lcg_fill(big, &mut seed);
        let b_big: Vec<f32> = lcg_fill(big, &mut seed);
        let (_, t32) = run(
            &device, &queue, &build(&device, false),
            bytemuck::cast_slice(&a_big), bytemuck::cast_slice(&b_big),
            s, s, s, 4, iters,
        );
        let g32_per = t32 / iters as f64;
        println!(
            "\nf32 GEMM {s}^3: {:.2} ms/iter, {:.2} TFLOP/s",
            g32_per * 1e3,
            flops / g32_per / 1e12
        );
        if f16_ok {
            let a16: Vec<u8> = a_big.iter().flat_map(|&x| f32_to_f16_bits(x).to_le_bytes()).collect();
            let b16: Vec<u8> = b_big.iter().flat_map(|&x| f32_to_f16_bits(x).to_le_bytes()).collect();
            let (_, t16) = run(&device, &queue, &build(&device, true), &a16, &b16, s, s, s, 2, iters);
            let g16_per = t16 / iters as f64;
            println!(
                "f16 GEMM {s}^3: {:.2} ms/iter, {:.2} TFLOP/s",
                g16_per * 1e3,
                flops / g16_per / 1e12
            );
        }

        // Register-blocked f32 kernel on the same 2048^3 problem.
        let gt = build_src(&device, &tuned_scalar_wgsl(), (64, 64));
        let (_, tt) = run(
            &device, &queue, &gt,
            bytemuck::cast_slice(&a_big), bytemuck::cast_slice(&b_big),
            s, s, s, 4, iters,
        );
        let tt_per = tt / iters as f64;
        println!(
            "tuned f32 GEMM {s}^3: {:.2} ms/iter, {:.2} TFLOP/s",
            tt_per * 1e3,
            flops / tt_per / 1e12
        );
    });
}

/// Register-blocked GEMM: each 16x16 workgroup computes a 64x64 output tile,
/// each thread a 4x4 block. Needs m, n multiples of 64 and k a multiple of 16.
fn tuned_wgsl() -> String {
    r#"
struct Dims { m: u32, n: u32, k: u32, pad: u32 }
@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;
var<workgroup> sa: array<f32, 1024>;
var<workgroup> sb: array<f32, 1024>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.y * 16u + lid.x;
    let row0 = wid.y * 64u;
    let col0 = wid.x * 64u;
    var acc: array<f32, 16>;
    for (var kt = 0u; kt < dims.k; kt = kt + 16u) {
        for (var q = 0u; q < 4u; q = q + 1u) {
            let idx = tid * 4u + q;
            let r = idx / 16u;
            let cc = idx % 16u;
            sa[idx] = a[(row0 + r) * dims.k + kt + cc];
        }
        for (var q = 0u; q < 4u; q = q + 1u) {
            let idx = tid * 4u + q;
            let r = idx / 64u;
            let cc = idx % 64u;
            sb[idx] = b[(kt + r) * dims.n + col0 + cc];
        }
        workgroupBarrier();
        for (var k = 0u; k < 16u; k = k + 1u) {
            var av: array<f32, 4>;
            var bv: array<f32, 4>;
            for (var i = 0u; i < 4u; i = i + 1u) {
                av[i] = sa[(lid.y * 4u + i) * 16u + k];
                bv[i] = sb[k * 64u + lid.x * 4u + i];
            }
            for (var i = 0u; i < 4u; i = i + 1u) {
                for (var j = 0u; j < 4u; j = j + 1u) {
                    acc[i * 4u + j] = acc[i * 4u + j] + av[i] * bv[j];
                }
            }
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i = i + 1u) {
        for (var j = 0u; j < 4u; j = j + 1u) {
            let r = row0 + lid.y * 4u + i;
            let cc = col0 + lid.x * 4u + j;
            c[r * dims.n + cc] = acc[i * 4u + j];
        }
    }
}
"#
    .to_string()
}

/// Same 64x64 tile and 4x4 register block, but every accumulator and operand is
/// a named scalar so the compiler keeps them in registers.
fn tuned_scalar_wgsl() -> String {
    let mut body = String::new();
    for i in 0..4 {
        for j in 0..4 {
            body.push_str(&format!("    var c{i}{j}: f32 = 0.0;\n"));
        }
    }
    let mut inner = String::new();
    for i in 0..4 {
        inner.push_str(&format!("            let a{i} = sa[(lid.y * 4u + {i}u) * 16u + k];\n"));
    }
    for j in 0..4 {
        inner.push_str(&format!("            let b{j} = sb[k * 64u + lid.x * 4u + {j}u];\n"));
    }
    for i in 0..4 {
        for j in 0..4 {
            inner.push_str(&format!("            c{i}{j} = c{i}{j} + a{i} * b{j};\n"));
        }
    }
    let mut store = String::new();
    for i in 0..4 {
        for j in 0..4 {
            store.push_str(&format!(
                "    c[(row0 + lid.y * 4u + {i}u) * dims.n + col0 + lid.x * 4u + {j}u] = c{i}{j};\n"
            ));
        }
    }
    format!(
        r#"
struct Dims {{ m: u32, n: u32, k: u32, pad: u32 }}
@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;
var<workgroup> sa: array<f32, 1024>;
var<workgroup> sb: array<f32, 1024>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {{
    let tid = lid.y * 16u + lid.x;
    let row0 = wid.y * 64u;
    let col0 = wid.x * 64u;
{body}    for (var kt = 0u; kt < dims.k; kt = kt + 16u) {{
        for (var q = 0u; q < 4u; q = q + 1u) {{
            let idx = tid * 4u + q;
            sa[idx] = a[(row0 + idx / 16u) * dims.k + kt + idx % 16u];
        }}
        for (var q = 0u; q < 4u; q = q + 1u) {{
            let idx = tid * 4u + q;
            sb[idx] = b[(kt + idx / 64u) * dims.n + col0 + idx % 64u];
        }}
        workgroupBarrier();
        for (var k = 0u; k < 16u; k = k + 1u) {{
{inner}        }}
        workgroupBarrier();
    }}
{store}}}
"#
    )
}
