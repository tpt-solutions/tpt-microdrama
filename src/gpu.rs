//! Vulkan compute runtime, through `ash` (MIT OR Apache-2.0).
//!
//! Shaders are GLSL in `shaders/`, compiled ahead of time to SPIR-V with
//! `glslc` and committed as `.spv`, so building this crate does not need the
//! Vulkan SDK. Dispatch is synchronous: each call submits, waits, and returns.
//! That is simple and correct; batching comes later if profiling asks for it.
//!
//! All `unsafe` Vulkan calls live in this module.

use std::ffi::{CStr, CString};
use std::io::Cursor;

use ash::{khr, vk, Device, Entry, Instance};

use crate::error::{Error, Result};

/// The compiled kernels, embedded at build time.
const GEMM: &[u8] = include_bytes!("../shaders/gemm.spv");
const GEMM_COOPMAT: &[u8] = include_bytes!("../shaders/gemm_coopmat.spv");
const GEMM_COOPMAT_K64: &[u8] = include_bytes!("../shaders/gemm_coopmat_k64.spv");
const GEMM_COOPMAT_128: &[u8] = include_bytes!("../shaders/gemm_coopmat_128.spv");
const CONV3X3_COOPMAT: &[u8] = include_bytes!("../shaders/conv3x3_coopmat.spv");
const RMSNORM: &[u8] = include_bytes!("../shaders/rmsnorm.spv");
const ROPE: &[u8] = include_bytes!("../shaders/rope.spv");
const BMM: &[u8] = include_bytes!("../shaders/bmm.spv");
const SOFTMAX_ROWS: &[u8] = include_bytes!("../shaders/softmax_rows.spv");
const FLASH_ATTN: &[u8] = include_bytes!("../shaders/flash_attn.spv");
/// Attention score floats per chunk of query rows (1 << 27 floats = 512 MB).
const ATTN_SCORE_FLOATS: usize = 1 << 27;
const SILU_MUL: &[u8] = include_bytes!("../shaders/silu_mul.spv");
const ADD: &[u8] = include_bytes!("../shaders/add.spv");
const LN_MODULATE: &[u8] = include_bytes!("../shaders/ln_modulate.spv");
const GATED_ADD: &[u8] = include_bytes!("../shaders/gated_add.spv");
const SWIGLU: &[u8] = include_bytes!("../shaders/swiglu.spv");
const STRIDED_COPY: &[u8] = include_bytes!("../shaders/strided_copy.spv");
const ROPE_TABLE: &[u8] = include_bytes!("../shaders/rope_table.spv");

fn vk_err(what: &str, e: vk::Result) -> Error {
    Error::Model(format!("Vulkan: {what} failed: {e:?}"))
}

/// A device buffer.
pub struct Buf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// Size in bytes.
    pub bytes: u64,
}

/// One compute pipeline: a shader with a fixed binding count and push-constant size.
pub struct Kernel {
    module: vk::ShaderModule,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    bindings: u32,
}

/// An open Vulkan compute device.
pub struct Gpu {
    _entry: Entry,
    instance: Instance,
    device: Device,
    queue: vk::Queue,
    mem: vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    desc_pool: vk::DescriptorPool,
    /// Name of the chosen device, for logs.
    pub device_name: String,
    /// True when the tensor-core GEMM can run here (see `cooperative_matrix_supported`).
    pub coopmat: bool,
    /// Bytes held by live buffers, and the most ever held at once.
    live_bytes: std::sync::atomic::AtomicU64,
    peak_bytes: std::sync::atomic::AtomicU64,
    /// Host-visible staging buffer reused by `upload_bytes`; grows to the largest upload.
    staging: std::sync::Mutex<Option<Buf>>,
}

impl Gpu {
    /// Opens the first discrete GPU with a compute queue. Fails if Vulkan
    /// or such a GPU is missing.
    pub fn open() -> Result<Gpu> {
        unsafe {
            let entry = Entry::load().map_err(|e| Error::Model(format!("Vulkan loader: {e}")))?;
            let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
            let instance = entry
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
                .map_err(|e| vk_err("create_instance", e))?;

            let pds = instance
                .enumerate_physical_devices()
                .map_err(|e| vk_err("enumerate devices", e))?;
            let mut chosen = None;
            for pd in pds {
                let props = instance.get_physical_device_properties(pd);
                if props.device_type != vk::PhysicalDeviceType::DISCRETE_GPU {
                    continue;
                }
                let qf = instance
                    .get_physical_device_queue_family_properties(pd)
                    .iter()
                    .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE));
                if let Some(qf) = qf {
                    chosen = Some((pd, qf as u32, props));
                    break;
                }
            }
            let (pd, qf, props) = chosen.ok_or_else(|| {
                instance.destroy_instance(None);
                Error::Model("no discrete Vulkan GPU with a compute queue".into())
            })?;
            let device_name = CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();

            // Tensor-core GEMM needs a 32-lane subgroup, the cooperative-matrix
            // extension and feature, float16, and the Vulkan memory model. If any
            // is missing the scalar kernels are used.
            let coop = cooperative_matrix_supported(&instance, pd);

            let qci = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(qf)
                .queue_priorities(&[1.0])];
            let device = if coop {
                let exts = [khr::cooperative_matrix::NAME.as_ptr()];
                let mut vk12_on = vk::PhysicalDeviceVulkan12Features::default()
                    .shader_float16(true)
                    .vulkan_memory_model(true)
                    .vulkan_memory_model_device_scope(true);
                let mut coop_on = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
                let mut f2 = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut vk12_on)
                    .push_next(&mut coop_on);
                instance
                    .create_device(
                        pd,
                        &vk::DeviceCreateInfo::default()
                            .queue_create_infos(&qci)
                            .enabled_extension_names(&exts)
                            .push_next(&mut f2),
                        None,
                    )
                    .map_err(|e| vk_err("create_device", e))?
            } else {
                instance
                    .create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qci), None)
                    .map_err(|e| vk_err("create_device", e))?
            };
            let queue = device.get_device_queue(qf, 0);
            let mem = instance.get_physical_device_memory_properties(pd);
            let cmd_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(qf),
                    None,
                )
                .map_err(|e| vk_err("create_command_pool", e))?;
            let desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(64)
                        .pool_sizes(&[vk::DescriptorPoolSize::default()
                            .ty(vk::DescriptorType::STORAGE_BUFFER)
                            .descriptor_count(64 * 8)]),
                    None,
                )
                .map_err(|e| vk_err("create_descriptor_pool", e))?;

            Ok(Gpu {
                _entry: entry,
                instance,
                device,
                queue,
                mem,
                cmd_pool,
                desc_pool,
                device_name,
                coopmat: coop,
                live_bytes: Default::default(),
                peak_bytes: Default::default(),
                staging: std::sync::Mutex::new(None),
            })
        }
    }

    fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Result<u32> {
        (0..self.mem.memory_type_count)
            .find(|&i| {
                bits & (1 << i) != 0 && self.mem.memory_types[i as usize].property_flags.contains(want)
            })
            .ok_or_else(|| Error::Model("no suitable Vulkan memory type".into()))
    }

    fn alloc(&self, bytes: u64, usage: vk::BufferUsageFlags, props: vk::MemoryPropertyFlags) -> Result<Buf> {
        unsafe {
            let buffer = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(bytes.max(4))
                        .usage(usage)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .map_err(|e| vk_err("create_buffer", e))?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let index = self.memory_type(req.memory_type_bits, props)?;
            let memory = self
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(index),
                    None,
                )
                .map_err(|e| vk_err("allocate_memory", e))?;
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| vk_err("bind_buffer_memory", e))?;
            let live = self.live_bytes.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed) + bytes;
            self.peak_bytes.fetch_max(live, std::sync::atomic::Ordering::Relaxed);
            Ok(Buf { buffer, memory, bytes })
        }
    }

    /// Releases a buffer. Call once per buffer.
    pub fn free(&self, buf: Buf) {
        self.live_bytes.fetch_sub(buf.bytes, std::sync::atomic::Ordering::Relaxed);
        unsafe {
            self.device.destroy_buffer(buf.buffer, None);
            self.device.free_memory(buf.memory, None);
        }
    }

    /// Device buffer bytes live now, and the high-water mark since the device opened.
    /// Counts the buffers this crate allocates, not driver overhead.
    pub fn device_bytes(&self) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.live_bytes.load(Relaxed), self.peak_bytes.load(Relaxed))
    }

    /// Copies one buffer to another on the GPU.
    fn copy(&self, src: vk::Buffer, dst: vk::Buffer, bytes: u64) -> Result<()> {
        self.one_time(|cmd| unsafe {
            self.device
                .cmd_copy_buffer(cmd, src, dst, &[vk::BufferCopy::default().size(bytes)]);
        })
    }

    /// Uploads f32 values to a new device-local buffer through a staging buffer.
    pub fn upload_f32(&self, values: &[f32]) -> Result<Buf> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.upload_bytes(&bytes)
    }

    /// Uploads raw bytes to a new device-local buffer through a staging buffer.
    /// The bytes are copied as they are; the kernel decides how to read them.
    pub fn upload_bytes(&self, data: &[u8]) -> Result<Buf> {
        let bytes = data.len() as u64;
        let dst = self.alloc(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        // One staging buffer serves every upload: allocating and mapping a fresh one per
        // weight cost several milliseconds each. The lock is held across the copy.
        let mut slot = self.staging.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_none_or(|s| s.bytes < bytes) {
            if let Some(old) = slot.take() {
                self.free(old);
            }
            *slot = Some(self.alloc(
                bytes,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?);
        }
        let staging = slot.as_ref().expect("staging buffer was just ensured");
        unsafe {
            let p = self
                .device
                .map_memory(staging.memory, 0, bytes, vk::MemoryMapFlags::empty())
                .map_err(|e| vk_err("map_memory", e))? as *mut u8;
            std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
            self.device.unmap_memory(staging.memory);
        }
        self.copy(staging.buffer, dst.buffer, bytes)?;
        Ok(dst)
    }

    /// Reads `count` f32 values back from a buffer.
    pub fn download_f32(&self, buf: &Buf, count: usize) -> Result<Vec<f32>> {
        let bytes = (count * 4) as u64;
        let staging = self.alloc(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        self.copy(buf.buffer, staging.buffer, bytes)?;
        let out = unsafe {
            let p = self
                .device
                .map_memory(staging.memory, 0, bytes, vk::MemoryMapFlags::empty())
                .map_err(|e| vk_err("map_memory", e))? as *const f32;
            let v = std::slice::from_raw_parts(p, count).to_vec();
            self.device.unmap_memory(staging.memory);
            v
        };
        self.free(staging);
        Ok(out)
    }

    /// Records and runs one command buffer to completion.
    fn one_time(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        unsafe {
            let cmd = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| vk_err("allocate_command_buffers", e))?[0];
            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| vk_err("begin_command_buffer", e))?;
            record(cmd);
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| vk_err("end_command_buffer", e))?;
            self.device
                .queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], vk::Fence::null())
                .map_err(|e| vk_err("queue_submit", e))?;
            self.device
                .queue_wait_idle(self.queue)
                .map_err(|e| vk_err("queue_wait_idle", e))?;
            self.device.free_command_buffers(self.cmd_pool, &[cmd]);
        }
        Ok(())
    }

    /// Builds a compute pipeline from SPIR-V bytes with `bindings` storage
    /// buffers and `push_bytes` of push constants.
    pub fn kernel(&self, spv: &[u8], bindings: u32, push_bytes: u32) -> Result<Kernel> {
        unsafe {
            let words = ash::util::read_spv(&mut Cursor::new(spv))
                .map_err(|e| Error::Model(format!("bad SPIR-V: {e}")))?;
            let module = self
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(|e| vk_err("create_shader_module", e))?;
            let layout_bindings: Vec<_> = (0..bindings)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = self
                .device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings),
                    None,
                )
                .map_err(|e| vk_err("create_descriptor_set_layout", e))?;
            let range = vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(push_bytes.max(4));
            let layout = self
                .device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&set_layout))
                        .push_constant_ranges(std::slice::from_ref(&range)),
                    None,
                )
                .map_err(|e| vk_err("create_pipeline_layout", e))?;
            let name = CString::new("main").expect("no nul");
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(&name);
            let pipeline = self
                .device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
                    None,
                )
                .map_err(|(_, e)| vk_err("create_compute_pipelines", e))?[0];
            Ok(Kernel {
                module,
                pipeline,
                layout,
                set_layout,
                bindings,
            })
        }
    }

    /// Runs `kernel` over `groups` workgroups with the given storage buffers
    /// (in binding order) and push constants, and waits for it to finish.
    pub fn dispatch(&self, kernel: &Kernel, bufs: &[&Buf], push: &[u8], groups: [u32; 3]) -> Result<()> {
        // Vulkan guarantees only 65535 workgroups in y and z. Put large counts in x instead.
        if groups[1] > 65535 || groups[2] > 65535 {
            return Err(crate::error::Error::Model(format!(
                "dispatch of {groups:?} workgroups exceeds the 65535 limit in y or z"
            )));
        }
        assert_eq!(bufs.len() as u32, kernel.bindings, "buffer count does not match the kernel");
        unsafe {
            let set = self
                .device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.desc_pool)
                        .set_layouts(std::slice::from_ref(&kernel.set_layout)),
                )
                .map_err(|e| vk_err("allocate_descriptor_sets", e))?[0];
            let infos: Vec<_> = bufs
                .iter()
                .map(|b| vk::DescriptorBufferInfo::default().buffer(b.buffer).offset(0).range(vk::WHOLE_SIZE))
                .collect();
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(info))
                })
                .collect();
            self.device.update_descriptor_sets(&writes, &[]);

            let run = self.one_time(|cmd| {
                self.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    kernel.layout,
                    0,
                    &[set],
                    &[],
                );
                if !push.is_empty() {
                    self.device
                        .cmd_push_constants(cmd, kernel.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
                }
                self.device.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
            });
            // Every dispatch waits, so resetting the pool here frees its sets
            // and it never fills up. Done even if the run failed.
            let reset = self
                .device
                .reset_descriptor_pool(self.desc_pool, vk::DescriptorPoolResetFlags::empty())
                .map_err(|e| vk_err("reset_descriptor_pool", e));
            run?;
            reset
        }
    }
}

impl Kernel {
    /// Frees the pipeline and its layouts. Call once per kernel.
    pub fn destroy(self, gpu: &Gpu) {
        unsafe {
            gpu.device.destroy_pipeline(self.pipeline, None);
            gpu.device.destroy_pipeline_layout(self.layout, None);
            gpu.device.destroy_descriptor_set_layout(self.set_layout, None);
            gpu.device.destroy_shader_module(self.module, None);
        }
    }
}

/// A rectangular place inside a row-major buffer: its row width and the
/// top-left corner of the block. Used by [`Ops::copy`].
#[derive(Clone, Copy)]
pub struct View {
    pub width: usize,
    pub row: usize,
    pub col: usize,
}

impl View {
    /// The whole buffer, row-major with `width` columns.
    pub fn at(width: usize) -> View {
        View { width, row: 0, col: 0 }
    }
}

/// The compute kernels the transformer forward passes need.
pub struct Ops {
    gemm: Kernel,
    /// Tensor-core GEMM, present only on devices that support it.
    gemm_coopmat: Option<Kernel>,
    /// Tensor-core GEMM staging 64 values of K per step; needs K and N multiples of 64.
    gemm_coopmat_k64: Option<Kernel>,
    /// Tensor-core GEMM in 128x128 blocks; needs N a multiple of 128 and K of 64.
    gemm_coopmat_128: Option<Kernel>,
    /// Implicit-GEMM 3x3 convolution on tensor cores, present only with cooperative matrices.
    conv3x3_coopmat: Option<Kernel>,
    rmsnorm: Kernel,
    rope: Kernel,
    bmm: Kernel,
    softmax_rows: Kernel,
    /// Fused tensor-core attention for head dimension 128, present only with cooperative matrices.
    flash_attn: Option<Kernel>,
    silu_mul: Kernel,
    add: Kernel,
    ln_modulate: Kernel,
    gated_add: Kernel,
    swiglu: Kernel,
    strided_copy: Kernel,
    rope_table: Kernel,
}

fn words(xs: &[u32]) -> Vec<u8> {
    xs.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Push constants for `bmm.comp`: `(M, N, K)`, then the `(batch, row, k)` strides of A,
/// `(batch, k, col)` of B, `(batch, row, col)` of C, the B batch divisor, the scale, and
/// the element offsets into A and C (used to run a chunk of query rows).
#[allow(clippy::too_many_arguments)]
fn bmm_push(
    (m, n, k): (usize, usize, usize),
    a: (usize, usize, usize),
    b: (usize, usize, usize),
    c: (usize, usize, usize),
    zdiv_b: usize,
    scale: f32,
    a_off: usize,
    c_off: usize,
) -> Vec<u8> {
    let mut push = words(&[
        m as u32, n as u32, k as u32,
        a.0 as u32, a.1 as u32, a.2 as u32,
        b.0 as u32, b.1 as u32, b.2 as u32,
        c.0 as u32, c.1 as u32, c.2 as u32,
        zdiv_b as u32,
    ]);
    push.extend_from_slice(&scale.to_le_bytes());
    push.extend_from_slice(&words(&[a_off as u32, c_off as u32]));
    push
}

fn groups_for(n: usize, local: u32) -> u32 {
    (n as u32).div_ceil(local)
}

impl Ops {
    /// Builds every kernel. Release them with [`Ops::destroy`].
    pub fn new(gpu: &Gpu) -> Result<Ops> {
        Ok(Ops {
            gemm: gpu.kernel(GEMM, 3, 12)?,
            gemm_coopmat: if gpu.coopmat { Some(gpu.kernel(GEMM_COOPMAT, 3, 12)?) } else { None },
            gemm_coopmat_k64: if gpu.coopmat { Some(gpu.kernel(GEMM_COOPMAT_K64, 3, 12)?) } else { None },
            gemm_coopmat_128: if gpu.coopmat { Some(gpu.kernel(GEMM_COOPMAT_128, 3, 12)?) } else { None },
            conv3x3_coopmat: if gpu.coopmat { Some(gpu.kernel(CONV3X3_COOPMAT, 4, 16)?) } else { None },
            rmsnorm: gpu.kernel(RMSNORM, 3, 8)?,
            rope: gpu.kernel(ROPE, 1, 16)?,
            bmm: gpu.kernel(BMM, 3, 64)?,
            softmax_rows: gpu.kernel(SOFTMAX_ROWS, 1, 20)?,
            flash_attn: if gpu.coopmat { Some(gpu.kernel(FLASH_ATTN, 4, 24)?) } else { None },
            silu_mul: gpu.kernel(SILU_MUL, 2, 4)?,
            add: gpu.kernel(ADD, 2, 4)?,
            ln_modulate: gpu.kernel(LN_MODULATE, 4, 8)?,
            gated_add: gpu.kernel(GATED_ADD, 3, 8)?,
            swiglu: gpu.kernel(SWIGLU, 2, 16)?,
            strided_copy: gpu.kernel(STRIDED_COPY, 2, 32)?,
            rope_table: gpu.kernel(ROPE_TABLE, 3, 12)?,
        })
    }

    /// Frees every kernel.
    pub fn destroy(self, gpu: &Gpu) {
        self.gemm.destroy(gpu);
        if let Some(k) = self.flash_attn {
            k.destroy(gpu);
        }
        if let Some(k) = self.gemm_coopmat {
            k.destroy(gpu);
        }
        if let Some(k) = self.gemm_coopmat_k64 {
            k.destroy(gpu);
        }
        if let Some(k) = self.gemm_coopmat_128 {
            k.destroy(gpu);
        }
        if let Some(k) = self.conv3x3_coopmat {
            k.destroy(gpu);
        }
        self.rmsnorm.destroy(gpu);
        self.rope.destroy(gpu);
        self.bmm.destroy(gpu);
        self.softmax_rows.destroy(gpu);
        self.silu_mul.destroy(gpu);
        self.add.destroy(gpu);
        self.ln_modulate.destroy(gpu);
        self.gated_add.destroy(gpu);
        self.swiglu.destroy(gpu);
        self.strided_copy.destroy(gpu);
        self.rope_table.destroy(gpu);
    }

    /// `C[rows, out] = A[rows, in] * W[out, in]^T`, where W is raw bf16 (see [`Gpu::upload_bytes`]).
    /// 3x3 convolution, stride 1 and padding 1, on pixel-major activations `x[h*w][cin]`,
    /// with weights repacked to `[cout][tap][cin]` (raw bf16, see `flux2_vae::repack_conv3x3`)
    /// and f32 `bias[cout]`. Returns `None` when the shape does not suit the tensor-core
    /// kernel (cin not a multiple of 64, cout not a multiple of 128, or no cooperative
    /// matrices), and the caller uses its own path.
    pub fn conv3x3(&self, gpu: &Gpu, x: &Buf, (h, w): (usize, usize), (cin, cout): (usize, usize), (weights, bias): (&Buf, &Buf)) -> Result<Option<Buf>> {
        let Some(k) = &self.conv3x3_coopmat else { return Ok(None) };
        if cin % 64 != 0 || cout % 128 != 0 {
            return Ok(None);
        }
        let y = gpu.alloc_f32(h * w * cout)?;
        let push = words(&[h as u32, w as u32, cin as u32, cout as u32]);
        gpu.dispatch(k, &[x, weights, bias, &y], &push, [(cout / 128) as u32, (h * w).div_ceil(128) as u32, 1])?;
        Ok(Some(y))
    }

    pub fn gemm(&self, gpu: &Gpu, a: &Buf, rows: usize, w: &Buf, out: usize, inp: usize) -> Result<Buf> {
        let c = gpu.alloc_f32(rows * out)?;
        // Tensor cores when out tiles into 64-column blocks and k is a multiple of 16. A
        // partial row block at the end is handled in the shader.
        if let Some(k) = &self.gemm_coopmat_128 {
            if out % 128 == 0 && inp % 64 == 0 {
                let push = words(&[rows as u32, out as u32, inp as u32]);
                gpu.dispatch(k, &[a, w, &c], &push, [(out / 128) as u32, rows.div_ceil(128) as u32, 1])?;
                return Ok(c);
            }
        }
        if let Some(k) = &self.gemm_coopmat_k64 {
            if out % 64 == 0 && inp % 64 == 0 {
                let push = words(&[rows as u32, out as u32, inp as u32]);
                gpu.dispatch(k, &[a, w, &c], &push, [(out / 64) as u32, rows.div_ceil(64) as u32, 1])?;
                return Ok(c);
            }
        }
        if let Some(k) = &self.gemm_coopmat {
            if out % 64 == 0 && inp % 16 == 0 {
                let push = words(&[rows as u32, out as u32, inp as u32]);
                gpu.dispatch(k, &[a, w, &c], &push, [(out / 64) as u32, rows.div_ceil(64) as u32, 1])?;
                return Ok(c);
            }
        }
        let push = words(&[rows as u32, out as u32, inp as u32]);
        gpu.dispatch(
            &self.gemm,
            &[a, w, &c],
            &push,
            [groups_for(out, 16), groups_for(rows, 16), 1],
        )?;
        Ok(c)
    }

    /// RMSNorm over `rows` rows of width `dim`, into a new buffer.
    pub fn rmsnorm(&self, gpu: &Gpu, x: &Buf, rows: usize, dim: usize, weight: &Buf, eps: f32) -> Result<Buf> {
        let y = gpu.alloc_f32(rows * dim)?;
        let mut push = (dim as u32).to_le_bytes().to_vec();
        push.extend_from_slice(&eps.to_le_bytes());
        gpu.dispatch(&self.rmsnorm, &[x, weight, &y], &push, [rows as u32, 1, 1])?;
        Ok(y)
    }

    /// Rotary embedding, in place on `v` (`[seq, heads, hd]`), with positions
    /// `0..seq` and the Qwen3 half-split convention.
    pub fn rope(&self, gpu: &Gpu, v: &Buf, seq: usize, heads: usize, hd: usize, theta: f32) -> Result<()> {
        let mut push = words(&[seq as u32, heads as u32, hd as u32]);
        push.extend_from_slice(&theta.to_le_bytes());
        let total = seq * heads * (hd / 2);
        gpu.dispatch(&self.rope, &[v], &push, [groups_for(total, 64), 1, 1])
    }

    /// Interleaved rotary embedding with per-token tables, in place on `v`
    /// (`[seq, heads, hd]`). `cos` and `sin` are `[seq, hd]`.
    pub fn rope_table(&self, gpu: &Gpu, v: &Buf, cos: &Buf, sin: &Buf, dims: (usize, usize, usize)) -> Result<()> {
        let (seq, heads, hd) = dims;
        let push = words(&[seq as u32, heads as u32, hd as u32]);
        let total = seq * heads * (hd / 2);
        gpu.dispatch(&self.rope_table, &[v, cos, sin], &push, [groups_for(total, 64), 1, 1])
    }

    /// Grouped-query attention, causal or full. `dims` is `(seq, nh, nkv, hd)`.
    /// Returns `[seq, nh, hd]`.
    pub fn attention(
        &self,
        gpu: &Gpu,
        q: &Buf,
        k: &Buf,
        v: &Buf,
        dims: (usize, usize, usize, usize),
        causal: bool,
    ) -> Result<Buf> {
        let (seq, _, _, _) = dims;
        self.attention_valid(gpu, q, k, v, dims, causal, seq)
    }

    /// [`Ops::attention`] where only the first `valid` keys are real. With `causal`, query `i`
    /// sees keys `0..min(i+1, valid)`, so padding at the end of a sequence is never attended to.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_valid(
        &self,
        gpu: &Gpu,
        q: &Buf,
        k: &Buf,
        v: &Buf,
        dims: (usize, usize, usize, usize),
        causal: bool,
        valid: usize,
    ) -> Result<Buf> {
        let (seq, nh, nkv, hd) = dims;
        // Fused kernel when it applies: head dimension 128 and a valid head grouping.
        if let Some(flash) = &self.flash_attn {
            if hd == 128 && nkv > 0 && nh % nkv == 0 && seq > 0 {
                let out = gpu.alloc_f32(seq * nh * hd)?;
                let mut push = words(&[seq as u32, nh as u32, nkv as u32, valid as u32, causal as u32]);
                push.extend_from_slice(&(1.0 / (hd as f32).sqrt()).to_le_bytes());
                gpu.dispatch(flash, &[q, k, v, &out], &push, [seq.div_ceil(64) as u32, nh as u32, 1])?;
                return Ok(out);
            }
        }
        self.attention_chunked(gpu, q, k, v, dims, causal, valid, ATTN_SCORE_FLOATS)
    }

    /// [`Ops::attention`] with the score matrix kept to `score_floats` floats per chunk of
    /// query rows. Chunks change only how much memory is live, not the result.
    #[allow(clippy::too_many_arguments)]
    fn attention_chunked(
        &self,
        gpu: &Gpu,
        q: &Buf,
        k: &Buf,
        v: &Buf,
        dims: (usize, usize, usize, usize),
        causal: bool,
        valid: usize,
        score_floats: usize,
    ) -> Result<Buf> {
        let (seq, nh, nkv, hd) = dims;
        if nkv == 0 || nh % nkv != 0 {
            return Err(crate::error::Error::Model(format!("{nh} query heads do not group over {nkv} kv heads")));
        }
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        // Query rows per chunk: the score matrix for a chunk is nh * chunk * seq floats.
        // Short sequences use one chunk.
        let chunk = (score_floats / (nh * seq).max(1)).clamp(1, seq.max(1));
        let out = gpu.alloc_f32(seq * nh * hd)?;
        let scores = gpu.alloc_f32(nh * chunk * seq)?;
        let mut i0 = 0;
        while i0 < seq {
            let qc = chunk.min(seq - i0);
            // S[h, i, j] = scale * q_i . k_j for queries i0..i0+qc, read from [seq, heads, hd].
            gpu.dispatch(
                &self.bmm,
                &[q, k, &scores],
                &bmm_push(
                    (qc, seq, hd),
                    (hd, nh * hd, 1),
                    (hd, 1, nkv * hd),
                    (qc * seq, seq, 1),
                    group,
                    scale,
                    i0 * nh * hd,
                    0,
                ),
                [groups_for(seq, 16), groups_for(qc, 16), nh as u32],
            )?;
            gpu.dispatch(
                &self.softmax_rows,
                &[&scores],
                &words(&[seq as u32, qc as u32, causal as u32, i0 as u32, valid as u32]),
                [(nh * qc) as u32, 1, 1],
            )?;
            // Out[i, h, d] = sum_j P[h, i, j] v_j,h,d, written at rows i0.. of [seq, heads, hd].
            gpu.dispatch(
                &self.bmm,
                &[&scores, v, &out],
                &bmm_push((qc, hd, seq), (qc * seq, seq, 1), (hd, nkv * hd, 1), (hd, nh * hd, 1), group, 1.0, 0, i0 * nh * hd),
                [groups_for(hd, 16), groups_for(qc, 16), nh as u32],
            )?;
            i0 += qc;
        }
        gpu.free(scores);
        Ok(out)
    }

    /// `g = silu(g) * u`, in place on `g`.
    pub fn silu_mul(&self, gpu: &Gpu, g: &Buf, u: &Buf, n: usize) -> Result<()> {
        gpu.dispatch(&self.silu_mul, &[g, u], &words(&[n as u32]), [groups_for(n, 256), 1, 1])
    }

    /// `x += y`, in place on `x`.
    pub fn add_assign(&self, gpu: &Gpu, x: &Buf, y: &Buf, n: usize) -> Result<()> {
        gpu.dispatch(&self.add, &[x, y], &words(&[n as u32]), [groups_for(n, 256), 1, 1])
    }

    /// LayerNorm without affine, then `(1 + scale) * n + shift`, one row at a time.
    /// `scale` and `shift` are `[dim]`. Returns `[rows, dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn ln_modulate(
        &self,
        gpu: &Gpu,
        x: &Buf,
        rows: usize,
        dim: usize,
        scale: &Buf,
        shift: &Buf,
        eps: f32,
    ) -> Result<Buf> {
        let y = gpu.alloc_f32(rows * dim)?;
        let mut push = (dim as u32).to_le_bytes().to_vec();
        push.extend_from_slice(&eps.to_le_bytes());
        gpu.dispatch(&self.ln_modulate, &[x, scale, shift, &y], &push, [rows as u32, 1, 1])?;
        Ok(y)
    }

    /// `x += gate * y` with a per-feature `gate` of length `dim`, in place on `x`.
    pub fn gated_add(&self, gpu: &Gpu, x: &Buf, gate: &Buf, y: &Buf, rows: usize, dim: usize) -> Result<()> {
        let n = rows * dim;
        let push = words(&[n as u32, dim as u32]);
        gpu.dispatch(&self.gated_add, &[x, gate, y], &push, [groups_for(n, 256), 1, 1])
    }

    /// SwiGLU over `rows` rows of a `[rows, stride]` buffer. Reads columns
    /// `off..off+2*half` of each row and returns `[rows, half]`.
    pub fn swiglu(&self, gpu: &Gpu, input: &Buf, rows: usize, stride: usize, off: usize, half: usize) -> Result<Buf> {
        let n = rows * half;
        let out = gpu.alloc_f32(n)?;
        let push = words(&[n as u32, half as u32, stride as u32, off as u32]);
        gpu.dispatch(&self.swiglu, &[input, &out], &push, [groups_for(n, 256), 1, 1])?;
        Ok(out)
    }

    /// Copies a `rows x cols` block from `src` (seen through `from`) into `dst`
    /// (seen through `to`). Used for slicing columns, row ranges, and joining.
    pub fn copy(&self, gpu: &Gpu, src: &Buf, from: View, dst: &Buf, to: View, extent: (usize, usize)) -> Result<()> {
        let (rows, cols) = extent;
        let n = rows * cols;
        let push = words(&[
            n as u32,
            cols as u32,
            from.width as u32,
            from.row as u32,
            from.col as u32,
            to.width as u32,
            to.row as u32,
            to.col as u32,
        ]);
        gpu.dispatch(&self.strided_copy, &[src, dst], &push, [groups_for(n, 256), 1, 1])
    }
}

impl Gpu {
    /// A zeroed device buffer of `n` f32 values.
    pub fn alloc_f32(&self, n: usize) -> Result<Buf> {
        self.alloc(
            (n * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(b) = self.staging.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
                self.free(b);
            }
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Whether this device can run the tensor-core GEMM: a 32-lane subgroup, the
/// `VK_KHR_cooperative_matrix` extension with its feature, `shaderFloat16`, and
/// the Vulkan memory model.
fn cooperative_matrix_supported(instance: &Instance, pd: vk::PhysicalDevice) -> bool {
    unsafe {
        let mut vk11p = vk::PhysicalDeviceVulkan11Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut vk11p);
        instance.get_physical_device_properties2(pd, &mut p2);
        if vk11p.subgroup_size != 32 {
            return false;
        }

        let exts = match instance.enumerate_device_extension_properties(pd) {
            Ok(e) => e,
            Err(_) => return false,
        };
        let has_ext = exts.iter().any(|e| {
            CStr::from_ptr(e.extension_name.as_ptr()) == khr::cooperative_matrix::NAME
        });
        if !has_ext {
            return false;
        }

        let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk12).push_next(&mut coop);
        instance.get_physical_device_features2(pd, &mut f2);
        vk12.shader_float16 == vk::TRUE
            && vk12.vulkan_memory_model == vk::TRUE
            && vk12.vulkan_memory_model_device_scope == vk::TRUE
            && coop.cooperative_matrix == vk::TRUE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3;

    /// Deterministic pseudo-random values in [-1, 1).
    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// Largest absolute difference, and the largest magnitude in `want`.
    fn max_diff(got: &[f32], want: &[f32]) -> (f32, f32) {
        assert_eq!(got.len(), want.len());
        let d = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let m = want.iter().fold(0f32, |a, b| a.max(b.abs()));
        (d, m)
    }

    fn open() -> Option<(Gpu, Ops)> {
        match Gpu::open() {
            Ok(g) => {
                let ops = Ops::new(&g).expect("kernels build");
                eprintln!("gpu: {}", g.device_name);
                Some((g, ops))
            }
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                None
            }
        }
    }

    fn assert_close(what: &str, got: &[f32], want: &[f32]) {
        let (d, m) = max_diff(got, want);
        assert!(d <= 1e-3 * m.max(1.0), "{what}: max diff {d} against magnitude {m}");
    }

    #[test]
    fn gemm_matches_cpu_linear() {
        let Some((g, ops)) = open() else { return };
        let (rows, out, inp) = (5, 37, 45);
        let x = values(rows * inp, 1);
        // Round the weights to bf16 (keep the top 16 bits), so the CPU reference sees the same numbers.
        let w: Vec<f32> = values(out * inp, 2)
            .into_iter()
            .map(|v| f32::from_bits(v.to_bits() & 0xffff_0000))
            .collect();
        let raw: Vec<u8> = w.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let xb = g.upload_f32(&x).unwrap();
        let wb = g.upload_bytes(&raw).unwrap();
        let yb = ops.gemm(&g, &xb, rows, &wb, out, inp).unwrap();
        let got = g.download_f32(&yb, rows * out).unwrap();
        let want = qwen3::linear(&x, rows, &w, out, inp);
        assert_close("gemm", &got, &want);
    }

    /// The tensor-core path, on a shape it accepts (multiples of 64 and 16). Activations
    /// are rounded to f16 in the kernel, so the tolerance is looser than the scalar test.
    #[test]
    fn gemm_coopmat_matches_cpu_linear() {
        let Some((g, ops)) = open() else { return };
        if !g.coopmat {
            eprintln!("skipped: no cooperative-matrix support on this device");
            return;
        }
        // 128 rows is two full blocks; 75 and 200 leave partial blocks, the case the
        // 8672-token image sequence needs.
        // K of 256 takes the 64-wide kernel; K of 240 (a multiple of 16 only) takes the 16-wide one.
        // N of 256 takes the 128-wide kernel, N of 192 the 64-wide one.
        for (rows, out, inp) in [(128usize, 192usize, 256usize), (75, 192, 256), (200, 192, 256), (75, 192, 240), (75, 256, 256), (200, 256, 256), (300, 256, 128)] {
            let x = values(rows * inp, 31);
            let w: Vec<f32> = values(out * inp, 32)
                .into_iter()
                .map(|v| f32::from_bits(v.to_bits() & 0xffff_0000))
                .collect();
            let raw: Vec<u8> = w.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
            let xb = g.upload_f32(&x).unwrap();
            let wb = g.upload_bytes(&raw).unwrap();
            let yb = ops.gemm(&g, &xb, rows, &wb, out, inp).unwrap();
            let got = g.download_f32(&yb, rows * out).unwrap();
            let want = qwen3::linear(&x, rows, &w, out, inp);
            let (d, m) = max_diff(&got, &want);
            println!("coopmat gemm, {rows} rows, n {out}, k {inp}: max diff {d:.2e} against magnitude {m:.2}");
            assert!(d <= 3e-3 * m.max(1.0), "gemm_coopmat at {rows} rows, n {out}, k {inp}: max diff {d} against magnitude {m}");
        }
    }

    /// Time of the tensor-core GEMM at the frame's largest transformer shape (8672 rows,
    /// the fused qkv and MLP-in projection, 27648 outputs). K of 3072 takes the 64-wide
    /// kernel; K of 3056 (a multiple of 16 only) takes the 16-wide one.
    #[test]
    #[ignore = "timing only; run with --ignored --nocapture"]
    fn full_frame_gemm_timing() {
        let Some((g, ops)) = open() else { return };
        let rows = 8672usize;
        let out = 27648usize;
        let t0 = std::time::Instant::now();
        g.free(g.alloc_f32(rows * out).unwrap());
        println!("alloc + free of the {rows} x {out} output: {:.3} s", t0.elapsed().as_secs_f64());
        for inp in [3072usize, 3056, 3072, 3056] {
            let x = g.upload_f32(&values(rows * inp, 61)).unwrap();
            let raw = vec![0x3fu8; out * inp * 2];
            let w = g.upload_bytes(&raw).unwrap();
            let t0 = std::time::Instant::now();
            g.free(ops.gemm(&g, &x, rows, &w, out, inp).unwrap());
            let secs = t0.elapsed().as_secs_f64();
            let tflops = 2.0 * rows as f64 * out as f64 * inp as f64 / secs / 1e12;
            println!("gemm {rows} x {out} x {inp}: {secs:.3} s, {tflops:.2} TFLOP/s");
        }
    }

    #[test]
    fn rmsnorm_matches_cpu() {
        let Some((g, ops)) = open() else { return };
        let (rows, dim) = (6, 64);
        let x = values(rows * dim, 3);
        let w = values(dim, 4);
        let xb = g.upload_f32(&x).unwrap();
        let wb = g.upload_f32(&w).unwrap();
        let yb = ops.rmsnorm(&g, &xb, rows, dim, &wb, 1e-6).unwrap();
        let got = g.download_f32(&yb, rows * dim).unwrap();
        let mut want = x.clone();
        qwen3::rms_norm(&mut want, dim, &w, 1e-6);
        assert_close("rmsnorm", &got, &want);
    }

    #[test]
    fn rope_matches_cpu() {
        let Some((g, ops)) = open() else { return };
        let (seq, heads, hd) = (7, 3, 8);
        let v = values(seq * heads * hd, 5);
        let vb = g.upload_f32(&v).unwrap();
        ops.rope(&g, &vb, seq, heads, hd, 10_000.0).unwrap();
        let got = g.download_f32(&vb, v.len()).unwrap();
        let mut want = v.clone();
        qwen3::rope(&mut want, seq, heads, hd, 10_000.0);
        assert_close("rope", &got, &want);
    }

    #[test]
    fn attention_matches_cpu() {
        let Some((g, ops)) = open() else { return };
        let (seq, nh, nkv, hd) = (9, 4, 2, 16);
        let q = values(seq * nh * hd, 6);
        let k = values(seq * nkv * hd, 7);
        let v = values(seq * nkv * hd, 8);
        let qb = g.upload_f32(&q).unwrap();
        let kb = g.upload_f32(&k).unwrap();
        let vb = g.upload_f32(&v).unwrap();
        let ob = ops.attention(&g, &qb, &kb, &vb, (seq, nh, nkv, hd), true).unwrap();
        let got = g.download_f32(&ob, seq * nh * hd).unwrap();
        let want = qwen3::causal_attention(&q, &k, &v, seq, nh, nkv, hd);
        assert_close("attention", &got, &want);
    }

    /// Time for one attention call at the frame's length (8672 tokens, 24 heads, hd 128),
    /// fused and scalar. `cargo test --release full_frame_attention_timing -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn full_frame_attention_timing() {
        let Some((g, ops)) = open() else { return };
        let (seq, nh, hd) = (8672usize, 24usize, 128usize);
        let q = g.upload_f32(&values(seq * nh * hd, 1)).unwrap();
        let k = g.upload_f32(&values(seq * nh * hd, 2)).unwrap();
        let v = g.upload_f32(&values(seq * nh * hd, 3)).unwrap();
        let t0 = std::time::Instant::now();
        g.free(ops.attention(&g, &q, &k, &v, (seq, nh, nh, hd), false).unwrap());
        println!("attention, fused: {:.2} s", t0.elapsed().as_secs_f64());
        let t0 = std::time::Instant::now();
        g.free(ops.attention_chunked(&g, &q, &k, &v, (seq, nh, nh, hd), false, seq, ATTN_SCORE_FLOATS).unwrap());
        println!("attention, scalar chunked: {:.2} s", t0.elapsed().as_secs_f64());
    }

    /// One self-attention call at the Wan DiT's phone-clip length (19320 tokens, 12 heads, hd 128).
    /// `cargo test --release wan_attention_timing -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn wan_attention_timing() {
        let Some((g, ops)) = open() else { return };
        let (seq, nh, hd) = (19320usize, 12usize, 128usize);
        let q = g.upload_f32(&values(seq * nh * hd, 1)).unwrap();
        let k = g.upload_f32(&values(seq * nh * hd, 2)).unwrap();
        let v = g.upload_f32(&values(seq * nh * hd, 3)).unwrap();
        for round in 0..2 {
            let t0 = std::time::Instant::now();
            g.free(ops.attention_valid(&g, &q, &k, &v, (seq, nh, nh, hd), false, seq).unwrap());
            let secs = t0.elapsed().as_secs_f64();
            let flops = 4.0 * (seq as f64) * (seq as f64) * (nh * hd) as f64;
            println!("round {round}: attention {seq} tokens: {secs:.3} s, {:.2} TFLOP/s", flops / secs / 1e12);
        }
    }

    /// Ablation timing of the fused attention kernel at the DiT shape. Each variant in
    /// `shaders/prof/` skips one part of the work, so the time it saves is that part's cost.
    /// `cargo test --release attention_ablation -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn attention_ablation() {
        let Some((g, _ops)) = open() else { return };
        if !g.coopmat {
            return;
        }
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders").join("prof");
        let (seq, nh, hd) = (19320usize, 12usize, 128usize);
        let q = g.upload_f32(&values(seq * nh * hd, 1)).unwrap();
        let k = g.upload_f32(&values(seq * nh * hd, 2)).unwrap();
        let v = g.upload_f32(&values(seq * nh * hd, 3)).unwrap();
        for name in ["BASE", "NO_GATHER", "NO_EXP", "NO_PV", "NO_SCORE", "SKELETON"] {
            let bytes = std::fs::read(dir.join(format!("{name}.spv"))).unwrap();
            let kernel = g.kernel(&bytes, 4, 24).unwrap();
            let out = g.alloc_f32(seq * nh * hd).unwrap();
            let mut push = Vec::new();
            for v in [seq as u32, nh as u32, nh as u32, seq as u32, 0u32] {
                push.extend_from_slice(&v.to_le_bytes());
            }
            push.extend_from_slice(&(1.0 / (hd as f32).sqrt()).to_le_bytes());
            let groups = [seq.div_ceil(64) as u32, nh as u32, 1];
            g.dispatch(&kernel, &[&q, &k, &v, &out], &push, groups).unwrap();
            let t0 = std::time::Instant::now();
            g.dispatch(&kernel, &[&q, &k, &v, &out], &push, groups).unwrap();
            println!("{name:>10}: {:.3} s per layer", t0.elapsed().as_secs_f64());
            g.free(out);
            kernel.destroy(&g);
        }
    }

    /// Tensor-core multiply rate with f32 and with f16 accumulators, in a loop with no memory
    /// traffic. `cargo test --release mma_accumulator_rate -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn mma_accumulator_rate() {
        let Some((g, _ops)) = open() else { return };
        if !g.coopmat {
            return;
        }
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        let groups = 256u32;
        let iters = 20000u32;
        let flops = 2.0 * 16.0 * 16.0 * 16.0 * 4.0 * iters as f64 * 8.0 * groups as f64;
        for name in ["bench_mma_f32.spv", "bench_mma_f16.spv"] {
            let bytes = std::fs::read(dir.join(name)).unwrap();
            let kernel = g.kernel(&bytes, 1, 4).unwrap();
            let out = g.alloc_f32(256 * groups as usize).unwrap();
            let push = iters.to_le_bytes();
            g.dispatch(&kernel, &[&out], &push, [groups, 1, 1]).unwrap();
            let t0 = std::time::Instant::now();
            g.dispatch(&kernel, &[&out], &push, [groups, 1, 1]).unwrap();
            let secs = t0.elapsed().as_secs_f64();
            println!("{name}: {:.2} TFLOP/s", flops / secs / 1e12);
            g.free(out);
            kernel.destroy(&g);
        }
    }

    /// The tensor-core 3x3 convolution matches a direct CPU convolution: odd image size
    /// (partial pixel block, border taps), a bias, and weights rounded to bf16.
    #[test]
    fn conv3x3_coopmat_matches_direct() {
        let Some((g, ops)) = open() else { return };
        if !g.coopmat {
            eprintln!("skipped: no cooperative-matrix support on this device");
            return;
        }
        let (h, w, cin, cout) = (13usize, 9usize, 64usize, 128usize);
        let x = values(h * w * cin, 51);
        let bf: Vec<f32> = values(cout * cin * 9, 52).iter().map(|v| f32::from_bits(v.to_bits() & 0xffff_0000)).collect();
        let mut plain = Vec::with_capacity(bf.len() * 2);
        for v in &bf {
            plain.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        let raw = crate::flux2_vae::repack_conv3x3(&plain, cout, cin);
        let bias = values(cout, 53);
        let xb = g.upload_f32(&x).unwrap();
        let wb = g.upload_bytes(&raw).unwrap();
        let bb = g.upload_f32(&bias).unwrap();
        let y = ops.conv3x3(&g, &xb, (h, w), (cin, cout), (&wb, &bb)).unwrap().expect("shape suits the kernel");
        let got = g.download_f32(&y, h * w * cout).unwrap();
        let mut worst = 0.0f32;
        for oy in 0..h {
            for ox in 0..w {
                for co in 0..cout {
                    let mut acc = bias[co];
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let (iy, ix) = (oy as isize + ky as isize - 1, ox as isize + kx as isize - 1);
                            if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
                                continue;
                            }
                            for ci in 0..cin {
                                let xv = x[((iy as usize) * w + ix as usize) * cin + ci];
                                acc += xv * bf[((co * cin + ci) * 3 + ky) * 3 + kx];
                            }
                        }
                    }
                    let d = (got[(oy * w + ox) * cout + co] - acc).abs();
                    worst = worst.max(d);
                }
            }
        }
        println!("conv3x3 coopmat: max abs diff {worst:.2e}");
        assert!(worst < 0.02, "max abs diff {worst}");
    }

    /// The fused tensor-core attention matches the scalar path, for full and causal masks,
    /// padded keys, and sequence lengths that are not multiples of 64 or 32.
    #[test]
    fn flash_attention_matches_scalar() {
        let Some((g, ops)) = open() else { return };
        if !g.coopmat {
            eprintln!("skipped: no cooperative-matrix support on this device");
            return;
        }
        let (nh, nkv, hd) = (4usize, 2usize, 128usize);
        for (seq, causal, valid) in [(150usize, false, 150usize), (150, true, 150), (150, true, 97), (70, false, 70)] {
            let qb = g.upload_f32(&values(seq * nh * hd, 41)).unwrap();
            let kb = g.upload_f32(&values(seq * nkv * hd, 42)).unwrap();
            let vb = g.upload_f32(&values(seq * nkv * hd, 43)).unwrap();
            let fast = ops.attention_valid(&g, &qb, &kb, &vb, (seq, nh, nkv, hd), causal, valid).unwrap();
            let slow = ops.attention_chunked(&g, &qb, &kb, &vb, (seq, nh, nkv, hd), causal, valid, ATTN_SCORE_FLOATS).unwrap();
            let a = g.download_f32(&fast, seq * nh * hd).unwrap();
            let b = g.download_f32(&slow, seq * nh * hd).unwrap();
            let (d, m) = max_diff(&a, &b);
            println!("flash attention seq {seq} causal {causal} valid {valid}: max diff {d:.2e} against magnitude {m:.2}");
            assert!(d <= 5e-3 * m.max(1.0), "flash attention differs by {d} (magnitude {m}) at seq {seq}, causal {causal}, valid {valid}");
        }
    }

    /// Query-chunked attention gives the same result as one chunk, for both masks. The chunk
    /// size of two rows forces several chunks and an uneven last one (11 = 2*5 + 1).
    #[test]
    fn attention_chunks_match_single_chunk() {
        let Some((g, ops)) = open() else { return };
        let (seq, nh, nkv, hd) = (11, 6, 3, 8);
        let qb = g.upload_f32(&values(seq * nh * hd, 31)).unwrap();
        let kb = g.upload_f32(&values(seq * nkv * hd, 32)).unwrap();
        let vb = g.upload_f32(&values(seq * nkv * hd, 33)).unwrap();
        for causal in [false, true] {
            let whole = ops.attention(&g, &qb, &kb, &vb, (seq, nh, nkv, hd), causal).unwrap();
            let chunked = ops
                .attention_chunked(&g, &qb, &kb, &vb, (seq, nh, nkv, hd), causal, seq, 2 * nh * seq)
                .unwrap();
            let a = g.download_f32(&whole, seq * nh * hd).unwrap();
            let b = g.download_f32(&chunked, seq * nh * hd).unwrap();
            let max = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(max < 1e-6, "causal={causal}: chunked differs by {max}");
        }
    }

    /// Full (non-causal) attention, as FLUX uses it, against a direct CPU computation.
    #[test]
    fn attention_full_matches_cpu() {
        let Some((g, ops)) = open() else { return };
        let (seq, nh, nkv, hd) = (11, 6, 3, 8);
        let q = values(seq * nh * hd, 21);
        let k = values(seq * nkv * hd, 22);
        let v = values(seq * nkv * hd, 23);
        let qb = g.upload_f32(&q).unwrap();
        let kb = g.upload_f32(&k).unwrap();
        let vb = g.upload_f32(&v).unwrap();
        let ob = ops.attention(&g, &qb, &kb, &vb, (seq, nh, nkv, hd), false).unwrap();
        let got = g.download_f32(&ob, seq * nh * hd).unwrap();

        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut want = vec![0f32; seq * nh * hd];
        for i in 0..seq {
            for h in 0..nh {
                let kv = h / group;
                let s: Vec<f32> = (0..seq)
                    .map(|j| {
                        scale * (0..hd).map(|d| q[(i * nh + h) * hd + d] * k[(j * nkv + kv) * hd + d]).sum::<f32>()
                    })
                    .collect();
                let mx = s.iter().cloned().fold(f32::MIN, f32::max);
                let e: Vec<f32> = s.iter().map(|x| (x - mx).exp()).collect();
                let z: f32 = e.iter().sum();
                for d in 0..hd {
                    want[(i * nh + h) * hd + d] =
                        (0..seq).map(|j| e[j] / z * v[(j * nkv + kv) * hd + d]).sum();
                }
            }
        }
        assert_close("attention_full", &got, &want);
    }

    #[test]
    fn silu_mul_and_add_match_cpu() {
        let Some((g, ops)) = open() else { return };
        let n = 1000;
        let a = values(n, 9);
        let b = values(n, 10);
        let ab = g.upload_f32(&a).unwrap();
        let bb = g.upload_f32(&b).unwrap();
        ops.silu_mul(&g, &ab, &bb, n).unwrap();
        let got = g.download_f32(&ab, n).unwrap();
        let want: Vec<f32> = a.iter().zip(&b).map(|(x, u)| qwen3::silu(*x) * u).collect();
        assert_close("silu_mul", &got, &want);

        ops.add_assign(&g, &ab, &bb, n).unwrap();
        let got = g.download_f32(&ab, n).unwrap();
        let want: Vec<f32> = want.iter().zip(&b).map(|(x, y)| x + y).collect();
        assert_close("add", &got, &want);
    }
}

