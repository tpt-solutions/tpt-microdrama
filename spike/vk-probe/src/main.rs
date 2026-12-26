//! Phase 3 spike, option B: raw Vulkan through `ash`, with GLSL compute shaders
//! compiled to SPIR-V ahead of time (see shaders/*.spv).
//!
//! Measures a scalar register-blocked f32 GEMM and a tensor-core f16 GEMM
//! (VK_KHR_cooperative_matrix) on the RTX 3050, both checked against the CPU.

use std::ffi::{CStr, CString};
use std::io::Cursor;
use std::time::Instant;

use ash::{khr, vk, Device, Entry, Instance};

struct Gpu {
    device: Device,
    queue: vk::Queue,
    qfam: u32,
    mem: vk::PhysicalDeviceMemoryProperties,
    pool: vk::CommandPool,
}

fn find_memory(mem: &vk::PhysicalDeviceMemoryProperties, bits: u32, want: vk::MemoryPropertyFlags) -> u32 {
    (0..mem.memory_type_count)
        .find(|&i| {
            bits & (1 << i) != 0
                && mem.memory_types[i as usize].property_flags.contains(want)
        })
        .expect("no suitable memory type")
}

impl Gpu {
    fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, props: vk::MemoryPropertyFlags) -> (vk::Buffer, vk::DeviceMemory) {
        unsafe {
            let buf = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(usage)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .unwrap();
            let req = self.device.get_buffer_memory_requirements(buf);
            let idx = find_memory(&self.mem, req.memory_type_bits, props);
            let mem = self
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(idx),
                    None,
                )
                .unwrap();
            self.device.bind_buffer_memory(buf, mem, 0).unwrap();
            (buf, mem)
        }
    }

    /// Host-visible staging buffer for uploads and readbacks.
    fn staging(&self, size: u64) -> (vk::Buffer, vk::DeviceMemory) {
        self.buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    }

    fn write_host(&self, mem: vk::DeviceMemory, bytes: &[u8]) {
        unsafe {
            let p = self
                .device
                .map_memory(mem, 0, bytes.len() as u64, vk::MemoryMapFlags::empty())
                .unwrap() as *mut u8;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
            self.device.unmap_memory(mem);
        }
    }

    fn read_host(&self, mem: vk::DeviceMemory, len: usize) -> Vec<u8> {
        unsafe {
            let p = self
                .device
                .map_memory(mem, 0, len as u64, vk::MemoryMapFlags::empty())
                .unwrap() as *const u8;
            let out = std::slice::from_raw_parts(p, len).to_vec();
            self.device.unmap_memory(mem);
            out
        }
    }

    fn one_time(&self, record: impl FnOnce(vk::CommandBuffer)) {
        unsafe {
            let cmd = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
            record(cmd);
            self.device.end_command_buffer(cmd).unwrap();
            self.device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                    vk::Fence::null(),
                )
                .unwrap();
            self.device.queue_wait_idle(self.queue).unwrap();
            self.device.free_command_buffers(self.pool, &[cmd]);
        }
    }

    /// Uploads host bytes to a new device-local storage buffer.
    fn upload(&self, bytes: &[u8]) -> (vk::Buffer, vk::DeviceMemory) {
        let size = bytes.len() as u64;
        let (sb, sm) = self.staging(size);
        self.write_host(sm, bytes);
        let (db, dm) = self.buffer(
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );
        self.one_time(|cmd| unsafe {
            self.device
                .cmd_copy_buffer(cmd, sb, db, &[vk::BufferCopy::default().size(size)]);
        });
        unsafe {
            self.device.destroy_buffer(sb, None);
            self.device.free_memory(sm, None);
        }
        (db, dm)
    }

    fn download(&self, buf: vk::Buffer, size: u64) -> Vec<u8> {
        let (sb, sm) = self.staging(size);
        self.one_time(|cmd| unsafe {
            self.device
                .cmd_copy_buffer(cmd, buf, sb, &[vk::BufferCopy::default().size(size)]);
        });
        let out = self.read_host(sm, size as usize);
        unsafe {
            self.device.destroy_buffer(sb, None);
            self.device.free_memory(sm, None);
        }
        out
    }
}

struct Kernel {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    module: vk::ShaderModule,
}

fn load_kernel(gpu: &Gpu, spv: &[u8]) -> Kernel {
    unsafe {
        let d = &gpu.device;
        let words = ash::util::read_spv(&mut Cursor::new(spv)).expect("bad spv");
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .unwrap();
        let bindings: Vec<_> = (0..3)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .unwrap();
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(12);
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&set_layout))
                    .push_constant_ranges(std::slice::from_ref(&range)),
                None,
            )
            .unwrap();
        let name = CString::new("main").unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&name);
        let pipeline = d
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
                None,
            )
            .map_err(|(_, e)| e)
            .unwrap()[0];
        let pool = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&[vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(3)]),
                None,
            )
            .unwrap();
        Kernel {
            pipeline,
            layout,
            set_layout,
            pool,
            module,
        }
    }
}

/// C = A * B with buffers already on the device. Runs `iters` dispatches in one
/// command buffer and returns the wall-clock seconds for the whole batch.
fn dispatch(gpu: &Gpu, k: &Kernel, bufs: [vk::Buffer; 3], dims: [u32; 3], groups: [u32; 3], iters: u32) -> f64 {
    unsafe {
        let d = &gpu.device;
        let set = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(k.pool)
                    .set_layouts(std::slice::from_ref(&k.set_layout)),
            )
            .unwrap()[0];
        let infos: Vec<_> = bufs
            .iter()
            .map(|&b| vk::DescriptorBufferInfo::default().buffer(b).offset(0).range(vk::WHOLE_SIZE))
            .collect();
        let writes: Vec<_> = (0..3)
            .map(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&infos[i]))
            })
            .collect();
        d.update_descriptor_sets(&writes, &[]);
        let pc: Vec<u8> = dims.iter().flat_map(|v| v.to_le_bytes()).collect();

        let record = |cmd: vk::CommandBuffer| {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, k.layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, k.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            for _ in 0..iters {
                d.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
            }
        };
        // Warm-up, then the timed batch.
        let time_once = |n: u32| {
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(gpu.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
            let _ = n;
            record(cmd);
            d.end_command_buffer(cmd).unwrap();
            let start = Instant::now();
            d.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], vk::Fence::null())
                .unwrap();
            d.queue_wait_idle(gpu.queue).unwrap();
            let t = start.elapsed().as_secs_f64();
            d.free_command_buffers(gpu.pool, &[cmd]);
            t
        };
        let _warm = time_once(1);
        let secs = time_once(iters);
        d.free_descriptor_sets(k.pool, &[set]).unwrap();
        secs
    }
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

/// f32 -> f16 bits, round to nearest even. Subnormal f16 flushed to zero.
fn f32_to_f16_bits(x: f32) -> u16 {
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
        return sign;
    }
    let m = mant >> 13;
    let rem = mant & 0x1fff;
    let mut h = ((e as u32) << 10) | m;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        h += 1;
    }
    sign as u32 as u16 | h as u16
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        sign
    } else if exp == 0x1f {
        sign | 0x7f800000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn main() {
    unsafe {
        let entry = Entry::load().expect("Vulkan loader not found");
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let instance: Instance = entry
            .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
            .unwrap();

        let pds = instance.enumerate_physical_devices().unwrap();
        let pd = *pds
            .iter()
            .find(|&&pd| {
                let p = instance.get_physical_device_properties(pd);
                let name = CStr::from_ptr(p.device_name.as_ptr()).to_string_lossy().to_string();
                name.contains("NVIDIA") && p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
            })
            .expect("no NVIDIA discrete GPU");
        let props = instance.get_physical_device_properties(pd);
        let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().to_string();
        println!("device: {name}");
        println!("api {}.{}.{}", vk::api_version_major(props.api_version), vk::api_version_minor(props.api_version), vk::api_version_patch(props.api_version));

        // Feature probe.
        let mut vk11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        {
            let mut f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut vk11)
                .push_next(&mut vk12)
                .push_next(&mut coop);
            instance.get_physical_device_features2(pd, &mut f2);
        }
        println!("shaderFloat16: {}", vk12.shader_float16);
        println!("storageBuffer16BitAccess: {}", vk11.storage_buffer16_bit_access);
        println!("vulkanMemoryModel: {}", vk12.vulkan_memory_model);
        println!("cooperativeMatrix: {}", coop.cooperative_matrix);

        // Cooperative matrix shapes.
        let coop_ext = khr::cooperative_matrix::Instance::new(&entry, &instance);
        let shapes = coop_ext.get_physical_device_cooperative_matrix_properties(pd).unwrap_or_default();
        println!("cooperative matrix shapes ({}):", shapes.len());
        for s in &shapes {
            println!(
                "  {}x{}x{}  A {:?} B {:?} C {:?} result {:?} scope {:?}",
                s.m_size, s.n_size, s.k_size, s.a_type, s.b_type, s.c_type, s.result_type, s.scope
            );
        }

        let qf = instance
            .get_physical_device_queue_family_properties(pd)
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .unwrap() as u32;
        let mem = instance.get_physical_device_memory_properties(pd);

        let exts = [khr::cooperative_matrix::NAME.as_ptr()];
        let mut vk11_on = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut vk12_on = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(true)
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true);
        let mut coop_on = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut f2_on = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut vk11_on)
            .push_next(&mut vk12_on)
            .push_next(&mut coop_on);
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&[1.0])];
        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&exts)
            .push_next(&mut f2_on);
        let device = instance.create_device(pd, &dev_info, None).expect("device create failed");
        let queue = device.get_device_queue(qf, 0);
        let pool = device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qf)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let gpu = Gpu { device, queue, qfam: qf, mem, pool };
        let _ = gpu.qfam;

        let f32k = load_kernel(&gpu, include_bytes!("../shaders/gemm_f32.spv"));
        let f16k = load_kernel(&gpu, include_bytes!("../shaders/gemm_coopmat_f16.spv"));
        let f16t = load_kernel(&gpu, include_bytes!("../shaders/gemm_coopmat_f16_tiled.spv"));

        // Correctness, f32 scalar kernel on 128^3 and coopmat f16 on 128^3.
        let n = 128usize;
        let mut seed = 11u32;
        let a = lcg_fill(n * n, &mut seed);
        let b = lcg_fill(n * n, &mut seed);
        let reference = cpu_gemm(&a, &b, n, n, n);

        let a_b: Vec<u8> = a.iter().flat_map(|x| x.to_le_bytes()).collect();
        let b_b: Vec<u8> = b.iter().flat_map(|x| x.to_le_bytes()).collect();
        let out_size = (n * n * 4) as u64;
        let (ab, _am) = gpu.upload(&a_b);
        let (bb, _bm) = gpu.upload(&b_b);
        let (cb, _cm) = gpu.buffer(out_size, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC, vk::MemoryPropertyFlags::DEVICE_LOCAL);
        dispatch(&gpu, &f32k, [ab, bb, cb], [n as u32, n as u32, n as u32], [(n / 64) as u32, (n / 64) as u32, 1], 1);
        let got: Vec<f32> = gpu
            .download(cb, out_size)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let err = got.iter().zip(&reference).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("\nf32 scalar GEMM max abs error vs CPU (128^3): {err:.2e}");

        let a16: Vec<u8> = a.iter().flat_map(|&x| f32_to_f16_bits(x).to_le_bytes()).collect();
        let b16: Vec<u8> = b.iter().flat_map(|&x| f32_to_f16_bits(x).to_le_bytes()).collect();
        let (ab16, _) = gpu.upload(&a16);
        let (bb16, _) = gpu.upload(&b16);
        dispatch(&gpu, &f16k, [ab16, bb16, cb], [n as u32, n as u32, n as u32], [(n / 16) as u32, (n / 16) as u32, 1], 1);
        let got16: Vec<f32> = gpu
            .download(cb, out_size)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // The reference uses the f16-rounded inputs, so only accumulation error remains.
        let a_r: Vec<f32> = a.iter().map(|&x| f16_bits_to_f32(f32_to_f16_bits(x))).collect();
        let b_r: Vec<f32> = b.iter().map(|&x| f16_bits_to_f32(f32_to_f16_bits(x))).collect();
        let ref16 = cpu_gemm(&a_r, &b_r, n, n, n);
        let err16 = got16.iter().zip(&ref16).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("coopmat f16 GEMM max abs error vs CPU on f16-rounded inputs (128^3): {err16:.2e}");

        // Tiled kernel: 64x64 blocks, so n must be a multiple of 64.
        dispatch(&gpu, &f16t, [ab16, bb16, cb], [n as u32, n as u32, n as u32], [(n / 64) as u32, (n / 64) as u32, 1], 1);
        let got_t: Vec<f32> = gpu
            .download(cb, out_size)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let err_t = got_t.iter().zip(&ref16).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("tiled coopmat f16 GEMM max abs error vs CPU (128^3): {err_t:.2e}");

        // Throughput, 2048^3.
        let s = 2048usize;
        let flops = 2.0 * (s as f64).powi(3);
        let iters = 10u32;
        let big_a = lcg_fill(s * s, &mut seed);
        let big_b = lcg_fill(s * s, &mut seed);
        let cbig = gpu.buffer(
            (s * s * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );
        let (fa, _) = gpu.upload(&big_a.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        let (fb, _) = gpu.upload(&big_b.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        let t32 = dispatch(&gpu, &f32k, [fa, fb, cbig.0], [s as u32, s as u32, s as u32], [(s / 64) as u32, (s / 64) as u32, 1], iters) / iters as f64;
        println!("\nf32 scalar GEMM {s}^3: {:.2} ms/iter, {:.2} TFLOP/s", t32 * 1e3, flops / t32 / 1e12);

        let (ha, _) = gpu.upload(&big_a.iter().flat_map(|&x| f32_to_f16_bits(x).to_le_bytes()).collect::<Vec<u8>>());
        let (hb, _) = gpu.upload(&big_b.iter().flat_map(|&x| f32_to_f16_bits(x).to_le_bytes()).collect::<Vec<u8>>());
        let t16 = dispatch(&gpu, &f16k, [ha, hb, cbig.0], [s as u32, s as u32, s as u32], [(s / 16) as u32, (s / 16) as u32, 1], iters) / iters as f64;
        println!("coopmat f16 GEMM {s}^3: {:.2} ms/iter, {:.2} TFLOP/s", t16 * 1e3, flops / t16 / 1e12);

        let tt = dispatch(&gpu, &f16t, [ha, hb, cbig.0], [s as u32, s as u32, s as u32], [(s / 64) as u32, (s / 64) as u32, 1], iters) / iters as f64;
        println!("tiled coopmat f16 GEMM {s}^3: {:.2} ms/iter, {:.2} TFLOP/s", tt * 1e3, flops / tt / 1e12);

        gpu.device.device_wait_idle().unwrap();
    }
}
