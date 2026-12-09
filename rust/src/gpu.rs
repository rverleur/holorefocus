//! Portable GPU propagation with ordered dispatches and workgroup-local FFTs.
//!
//! Native wgpu selects Metal, Vulkan or Direct3D 12. No software adapter or CPU
//! FFT fallback is accepted here. Setup uploads the already prepared spectrum;
//! each refocus evaluates the transfer, both inverse FFT axes and the crop on
//! the GPU. Output buffers have independent ownership and may remain resident.

use std::borrow::Cow;
use std::sync::mpsc;
use std::sync::Arc;

use num_complex::Complex32;
use rayon::prelude::*;
use wgpu::util::DeviceExt;

mod projection;
mod readback;

type GpuResult<T> = Result<T, String>;
type Crop = (usize, usize, usize, usize);

const WORKGROUP: u32 = 256;

// The float32 phase is decomposed exactly into two 12-bit significand chunks.
// Table angles are exact f64 numbers; CPU libm does their argument reduction.
// This avoids relying on the loose WGSL sin/cos accuracy guarantees or on
// compiler-sensitive large-angle Cody-Waite reduction in a shader.
fn phase_table() -> Vec<[f32; 2]> {
    let mut values = Vec::with_capacity(254 * 8192);
    for exponent in 1..255 {
        let low_scale = 2.0f64.powi(exponent - 127 - 23);
        let high_scale = 2.0f64.powi(exponent - 127 - 11);
        for scale in [high_scale, low_scale] {
            for chunk in 0..4096 {
                let (sin, cos) = (chunk as f64 * scale).sin_cos();
                values.push([cos as f32, sin as f32]);
            }
        }
    }
    values
}

fn twiddles(length: usize) -> Vec<[f32; 2]> {
    (0..length)
        .map(|i| {
            let (sin, cos) = (2.0 * std::f64::consts::PI * i as f64 / length as f64).sin_cos();
            [cos as f32, sin as f32]
        })
        .collect()
}

fn initialized(
    device: &wgpu::Device,
    name: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(name),
        contents: bytes,
        usage,
    })
}

/// Reorder immutable caches once during setup when x is the first FFT axis.
fn initialized_ordered<T: bytemuck::Pod + Default + Send + Sync>(
    device: &wgpu::Device,
    name: &str,
    values: &[T],
    height: usize,
    width: usize,
    transpose: bool,
) -> GpuResult<wgpu::Buffer> {
    if !transpose {
        return Ok(initialized(
            device,
            name,
            bytemuck::cast_slice(values),
            wgpu::BufferUsages::STORAGE,
        ));
    }
    let mut reordered = crate::core::zeros::<T>(values.len())?;
    const TILE: usize = 32;
    reordered
        .par_chunks_mut(height * TILE)
        .enumerate()
        .for_each(|(block, columns)| {
            let first_col = block * TILE;
            let columns_in_block = columns.len() / height;
            for first_row in (0..height).step_by(TILE) {
                for col in 0..columns_in_block {
                    for row in first_row..(first_row + TILE).min(height) {
                        columns[col * height + row] = values[row * width + first_col + col];
                    }
                }
            }
        });
    Ok(initialized(
        device,
        name,
        bytemuck::cast_slice(&reordered),
        wgpu::BufferUsages::STORAGE,
    ))
}

fn storage(
    device: &wgpu::Device,
    name: &str,
    bytes: u64,
    extra: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(name),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | extra,
        mapped_at_creation: false,
    })
}

fn pipeline(device: &wgpu::Device, name: &str, source: &str, entry: &str) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn bind(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    name: &str,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(i, buffer)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(name),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn dispatch_1d(length: u32, max_groups: u32) -> (u32, u32, u32) {
    let groups = length.div_ceil(WORKGROUP);
    let x = groups.min(max_groups).max(1);
    let y = groups.div_ceil(x);
    (x, y, x * WORKGROUP)
}

struct Dispatch {
    label: String,
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    groups: (u32, u32, u32),
}

impl Dispatch {
    fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.dispatch_workgroups(self.groups.0, self.groups.1, self.groups.2);
    }
}

/// An independently owned float32 crop on the selected hardware GPU.
pub struct GpuOutput {
    device: wgpu::Device,
    queue: wgpu::Queue,
    buffer: wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
    height: usize,
    width: usize,
    readback_pool: Arc<readback::ReadbackPool>,
}

impl GpuOutput {
    pub fn shape(&self) -> (usize, usize) {
        (self.height, self.width)
    }

    pub fn synchronize(&self) -> GpuResult<()> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(self.submission.clone()),
                timeout: None,
            })
            .map_err(|e| format!("GPU synchronization failed: {e}"))?;
        Ok(())
    }
}

pub struct GpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    backend_name: String,
    output_shape: (usize, usize),
    phase_params: wgpu::Buffer,
    phase_dispatch: Option<Dispatch>,
    fft_dispatches: Vec<Dispatch>,
    crop_pipeline: wgpu::ComputePipeline,
    crop_params: wgpu::Buffer,
    crop_input: wgpu::Buffer,
    crop_groups: (u32, u32, u32),
    max_coefficient: f32,
    fft_strategy: String,
    crop_strategy: String,
    readback_pool: Arc<readback::ReadbackPool>,
    projection: Option<projection::ProjectionState>,
}

impl GpuEngine {
    pub fn new(
        spectrum_transposed: &[Complex32],
        coefficients_transposed: &[f32],
        height: usize,
        width: usize,
        crop: Crop,
    ) -> GpuResult<Self> {
        if !height.is_power_of_two() || !width.is_power_of_two() {
            return Err("the GPU backend requires power-of-two padded dimensions; enable use_next_power_of_two or select CPU".into());
        }
        let count = height.checked_mul(width).ok_or("GPU image size overflow")?;
        if count == 0
            || count > u32::MAX as usize
            || spectrum_transposed.len() != count
            || coefficients_transposed.len() != count
        {
            return Err("invalid GPU spectrum/kernel dimensions".into());
        }
        let (top, bottom, left, right) = crop;
        if top >= bottom || left >= right || bottom > height || right > width {
            return Err("invalid GPU crop region".into());
        }
        if coefficients_transposed.iter().any(|v| !v.is_finite()) {
            return Err("GPU kernel coefficients must be finite".into());
        }
        let fft_mode = std::env::var("HOLOREFOCUS_GPU_FFT").unwrap_or_else(|_| "fused".into());
        if !matches!(fft_mode.as_str(), "global" | "fused") {
            return Err("HOLOREFOCUS_GPU_FFT must be 'global' or 'fused'".into());
        }
        let crop_mode = std::env::var("HOLOREFOCUS_GPU_CROP").unwrap_or_else(|_| "pruned".into());
        if !matches!(crop_mode.as_str(), "full" | "pruned") {
            return Err("HOLOREFOCUS_GPU_CROP must be 'full' or 'pruned'".into());
        }
        let pruned = crop_mode == "pruned";
        let fused = fft_mode == "fused";
        let local_limit = std::env::var("HOLOREFOCUS_GPU_LOCAL").unwrap_or_else(|_| "1024".into());
        let local_limit = match local_limit.as_str() {
            "256" => 256,
            "512" => 512,
            "1024" => 1024,
            _ => return Err("HOLOREFOCUS_GPU_LOCAL must be '256', '512' or '1024'".into()),
        };
        let axis_mode = std::env::var("HOLOREFOCUS_GPU_AXIS").unwrap_or_else(|_| "auto".into());
        let passes = |length: usize| -> u64 {
            if length == 1 {
                0
            } else if fused && length <= 16_384 {
                if length <= local_limit {
                    1
                } else {
                    2
                }
            } else {
                length.trailing_zeros().div_ceil(2) as u64
            }
        };
        let work = |first: usize, second: usize, kept: usize| -> u64 {
            count as u64 * passes(first) + (kept * second) as u64 * (1 + passes(second))
        };
        let x_first = match axis_mode.as_str() {
            "x" => true,
            "y" => false,
            "auto" => {
                work(width, height, if pruned { right - left } else { width })
                    < work(height, width, if pruned { bottom - top } else { height })
            }
            _ => return Err("HOLOREFOCUS_GPU_AXIS must be 'auto', 'x' or 'y'".into()),
        };
        let (first_length, second_length, first_start, first_extent) = if x_first {
            (width, height, left, right - left)
        } else {
            (height, width, top, bottom - top)
        };
        let transformed_rows = if pruned { first_extent } else { first_length };
        let transpose_start = if pruned { first_start } else { 0 };
        let transfer_mode =
            std::env::var("HOLOREFOCUS_GPU_TRANSFER").unwrap_or_else(|_| "separate".into());
        if !matches!(transfer_mode.as_str(), "separate" | "fused") {
            return Err("HOLOREFOCUS_GPU_TRANSFER must be 'separate' or 'fused'".into());
        }
        let fused_transfer =
            transfer_mode == "fused" && fused && first_length > 1 && first_length <= 16_384;
        let plane_bytes = count as u64 * 8;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("no compatible hardware GPU is available: {e}"))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(
                "a software GPU adapter was found; the GPU backend requires hardware acceleration"
                    .into(),
            );
        }
        let available = adapter.limits();
        if plane_bytes > available.max_storage_buffer_binding_size
            || plane_bytes > available.max_buffer_size
        {
            return Err(format!("GPU {} supports storage bindings up to {} bytes and buffers up to {} bytes; this padded image needs {} bytes per complex plane", info.name, available.max_storage_buffer_binding_size, available.max_buffer_size, plane_bytes));
        }
        let max_groups = available.max_compute_workgroups_per_dimension;
        if height > max_groups as usize || width > max_groups as usize {
            return Err(format!(
                "GPU FFT row count exceeds the adapter dispatch limit {max_groups}"
            ));
        }
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: plane_bytes.max(254 * 8192 * 8),
            max_buffer_size: plane_bytes.max(254 * 8192 * 8),
            max_compute_workgroups_per_dimension: max_groups,
            ..wgpu::Limits::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("holorefocus GPU"),
            required_limits: limits,
            required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            ..Default::default()
        }))
        .map_err(|e| format!("could not create GPU device: {e}"))?;
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let spectrum = initialized_ordered(
            &device,
            "cached spectrum",
            spectrum_transposed,
            width,
            height,
            x_first,
        )?;
        let coefficients = initialized_ordered(
            &device,
            "cached kernel coefficients",
            coefficients_transposed,
            width,
            height,
            x_first,
        )?;
        let phase_lut = initialized(
            &device,
            "exact float32 phase rotations",
            bytemuck::cast_slice(&phase_table()),
            wgpu::BufferUsages::STORAGE,
        );
        let buffers = [
            storage(
                &device,
                "FFT plane A",
                plane_bytes,
                wgpu::BufferUsages::empty(),
            ),
            storage(
                &device,
                "FFT plane B",
                plane_bytes,
                wgpu::BufferUsages::empty(),
            ),
        ];

        let phase_source = TRANSFER_SHADER.replace("// PHASE_ROTATION", PHASE_ROTATION);
        let phase_pipeline = pipeline(&device, "transfer multiplication", &phase_source, "main");
        let (phase_x, phase_y, phase_stride) = dispatch_1d(count as u32, max_groups);
        let phase_params = initialized(
            &device,
            "depth parameters",
            bytemuck::cast_slice(&[0u32, count as u32, phase_stride, 0]),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let phase_dispatch = (!fused_transfer).then(|| Dispatch {
            label: "transfer".into(),
            bindings: bind(
                &device,
                &phase_pipeline,
                "transfer bindings",
                &[
                    &spectrum,
                    &coefficients,
                    &phase_lut,
                    &buffers[0],
                    &phase_params,
                ],
            ),
            pipeline: phase_pipeline,
            groups: (phase_x, phase_y, 1),
        });
        let r4 = pipeline(&device, "radix4 inverse FFT", FFT_SHADER, "radix4");
        let r2 = pipeline(&device, "radix2 inverse FFT", FFT_SHADER, "radix2");
        let transpose_pipeline = pipeline(&device, "tiled FFT transpose", TRANSPOSE_SHADER, "main");
        let mut fft_dispatches = Vec::new();
        let mut current = 0;
        Self::fft_axis(
            &device,
            &buffers,
            &r4,
            &r2,
            first_length,
            second_length,
            if x_first { "axis_x" } else { "axis_y" },
            fused,
            local_limit,
            fused_transfer.then_some((&spectrum, &coefficients, &phase_lut, &phase_params)),
            &mut current,
            &mut fft_dispatches,
        );
        let transpose_params = initialized(
            &device,
            "transpose dimensions",
            bytemuck::cast_slice(&[
                second_length as u32,
                first_length as u32,
                transpose_start as u32,
                transformed_rows as u32,
            ]),
            wgpu::BufferUsages::UNIFORM,
        );
        fft_dispatches.push(Dispatch {
            label: format!("transpose_{crop_mode}"),
            bindings: bind(
                &device,
                &transpose_pipeline,
                "transpose bindings",
                &[&buffers[current], &buffers[1 - current], &transpose_params],
            ),
            pipeline: transpose_pipeline,
            groups: (
                (transformed_rows as u32).div_ceil(16),
                (second_length as u32).div_ceil(16),
                1,
            ),
        });
        current = 1 - current;
        Self::fft_axis(
            &device,
            &buffers,
            &r4,
            &r2,
            second_length,
            transformed_rows,
            if x_first { "axis_y" } else { "axis_x" },
            fused,
            local_limit,
            None,
            &mut current,
            &mut fft_dispatches,
        );

        let output_shape = (bottom - top, right - left);
        let output_pixels = output_shape.0 * output_shape.1;
        let (crop_x, crop_y, crop_stride) = dispatch_1d(output_pixels as u32, max_groups);
        let crop_pipeline = pipeline(
            &device,
            "cropped amplitude",
            if x_first {
                CROP_TRANSPOSE_SHADER
            } else {
                CROP_SHADER
            },
            "main",
        );
        let crop_params = initialized(
            &device,
            "crop parameters",
            bytemuck::cast_slice(&[
                height as u32,
                width as u32,
                if x_first || !pruned { top as u32 } else { 0 },
                if !x_first || !pruned { left as u32 } else { 0 },
                output_shape.0 as u32,
                output_shape.1 as u32,
                crop_stride,
                0,
            ]),
            wgpu::BufferUsages::UNIFORM,
        );
        if let Some(error) = pollster::block_on(validation.pop()) {
            return Err(format!("GPU pipeline validation failed: {error}"));
        }
        Ok(Self {
            device,
            queue,
            name: info.name,
            backend_name: format!("{:?}", info.backend),
            output_shape,
            phase_params,
            phase_dispatch,
            fft_dispatches,
            crop_pipeline,
            crop_params,
            crop_input: buffers[current].clone(),
            crop_groups: if x_first {
                (
                    (output_shape.0 as u32).div_ceil(16),
                    (output_shape.1 as u32).div_ceil(16),
                    1,
                )
            } else {
                (crop_x, crop_y, 1)
            },
            fft_strategy: format!(
                "{}: first={}, transfer={}, axis_y={}, axis_x={}",
                fft_mode,
                if x_first { "x" } else { "y" },
                if fused_transfer { "fused" } else { "separate" },
                Self::axis_strategy(height, fused, local_limit),
                Self::axis_strategy(width, fused, local_limit)
            ),
            crop_strategy: format!(
                "{crop_mode}: second_axis_rows={transformed_rows}/{first_length}"
            ),
            readback_pool: Arc::new(readback::ReadbackPool::default()),
            projection: None,
            max_coefficient: coefficients_transposed
                .iter()
                .map(|v| v.abs())
                .fold(0.0, f32::max),
        })
    }

    fn fft_axis(
        device: &wgpu::Device,
        buffers: &[wgpu::Buffer; 2],
        r4: &wgpu::ComputePipeline,
        r2: &wgpu::ComputePipeline,
        length: usize,
        rows: usize,
        axis_label: &str,
        fused: bool,
        local_limit: usize,
        transfer: Option<(&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer)>,
        current: &mut usize,
        dispatches: &mut Vec<Dispatch>,
    ) {
        let twiddle = initialized(
            device,
            "FFT twiddles",
            bytemuck::cast_slice(&twiddles(length)),
            wgpu::BufferUsages::STORAGE,
        );
        if fused && length <= 16_384 {
            if length == 1 {
                return;
            }
            let local_length = length.min(local_limit);
            let factor = length / local_length;
            let parameters = initialized(
                device,
                "fused FFT parameters",
                bytemuck::cast_slice(&[length as u32, local_length as u32, rows as u32, 0]),
                wgpu::BufferUsages::UNIFORM,
            );
            let first_source = local_fft_shader(local_limit, transfer.is_some());
            let first = pipeline(device, "workgroup-local inverse FFT", &first_source, "main");
            let mut first_buffers = vec![
                &buffers[*current],
                &buffers[1 - *current],
                &twiddle,
                &parameters,
            ];
            if let Some((spectrum, coefficients, rotations, depth)) = transfer {
                first_buffers[0] = spectrum;
                first_buffers.extend([coefficients, rotations, depth]);
            }
            dispatches.push(Dispatch {
                label: format!(
                    "{axis_label}_local{local_length}_groups{factor}{}",
                    if transfer.is_some() { "_transfer" } else { "" }
                ),
                bindings: bind(device, &first, "local FFT bindings", &first_buffers),
                pipeline: first,
                groups: (factor as u32, rows as u32, 1),
            });
            *current = 1 - *current;
            if factor > 1 {
                let source = register_fft_shader(factor);
                let finish = pipeline(device, "register inverse FFT", &source, "main");
                dispatches.push(Dispatch {
                    label: format!("{axis_label}_register{factor}"),
                    bindings: bind(
                        device,
                        &finish,
                        "register FFT bindings",
                        &[
                            &buffers[*current],
                            &buffers[1 - *current],
                            &twiddle,
                            &parameters,
                        ],
                    ),
                    pipeline: finish,
                    groups: ((local_length as u32).div_ceil(WORKGROUP), rows as u32, 1),
                });
                *current = 1 - *current;
            }
            return;
        }
        let mut stride = 1usize;
        while stride < length {
            let radix = if length / stride >= 4 { 4 } else { 2 };
            let pipeline = if radix == 4 { r4 } else { r2 };
            let parameters = initialized(
                device,
                "FFT stage parameters",
                bytemuck::cast_slice(&[length as u32, stride as u32, rows as u32, 0]),
                wgpu::BufferUsages::UNIFORM,
            );
            dispatches.push(Dispatch {
                label: format!("{axis_label}_radix{radix}_stride{stride}"),
                pipeline: pipeline.clone(),
                bindings: bind(
                    device,
                    pipeline,
                    "FFT stage bindings",
                    &[
                        &buffers[*current],
                        &buffers[1 - *current],
                        &twiddle,
                        &parameters,
                    ],
                ),
                groups: (
                    ((length / radix) as u32).div_ceil(WORKGROUP),
                    rows as u32,
                    1,
                ),
            });
            *current = 1 - *current;
            stride *= radix;
        }
    }

    fn axis_strategy(length: usize, fused: bool, local_limit: usize) -> String {
        if fused && length <= 16_384 {
            format!(
                "local{}xregister{}",
                length.min(local_limit),
                length / length.min(local_limit)
            )
        } else {
            format!("global_radix4_2_length{length}")
        }
    }

    pub fn strategy(&self) -> (String, String) {
        (self.fft_strategy.clone(), self.crop_strategy.clone())
    }

    pub fn adapter_name(&self) -> &str {
        &self.name
    }
    pub fn backend(&self) -> &str {
        &self.backend_name
    }

    /// Diagnostic timings use one timestamped pass per dispatch. The normal
    /// refocus path remains a single pass, so these include extra pass barriers.
    pub fn profile(&mut self, depth: f32) -> GpuResult<Vec<(String, f64)>> {
        if !self
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return Err("this GPU adapter does not support timestamp queries".into());
        }
        if !depth.is_finite() || !(self.max_coefficient * depth).is_finite() {
            return Err("GPU refocus depth must produce a finite float32 phase".into());
        }
        self.queue
            .write_buffer(&self.phase_params, 0, bytemuck::bytes_of(&depth));
        let output = storage(
            &self.device,
            "profile crop",
            (self.output_shape.0 * self.output_shape.1 * 4) as u64,
            wgpu::BufferUsages::empty(),
        );
        let crop = Dispatch {
            label: "crop".into(),
            pipeline: self.crop_pipeline.clone(),
            bindings: bind(
                &self.device,
                &self.crop_pipeline,
                "profile crop bindings",
                &[&self.crop_input, &output, &self.crop_params],
            ),
            groups: self.crop_groups,
        };
        let dispatches: Vec<&Dispatch> = self
            .phase_dispatch
            .iter()
            .chain(self.fft_dispatches.iter())
            .chain(std::iter::once(&crop))
            .collect();
        let query_count = dispatches.len() as u32 * 2;
        let queries = self.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("refocus stage timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: query_count,
        });
        let byte_count = query_count as u64 * 8;
        let resolved = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resolved stage timestamps"),
            size: byte_count,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage timestamp readback"),
            size: byte_count,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("profile refocus stages"),
            });
        for (index, dispatch) in dispatches.iter().enumerate() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&dispatch.label),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &queries,
                    beginning_of_pass_write_index: Some(index as u32 * 2),
                    end_of_pass_write_index: Some(index as u32 * 2 + 1),
                }),
            });
            dispatch.encode(&mut pass);
        }
        encoder.resolve_query_set(&queries, 0..query_count, &resolved, 0);
        encoder.copy_buffer_to_buffer(&resolved, 0, &staging, 0, byte_count);
        let submission = self
            .queue
            .submit([encoder.finish()])
            .ok_or("GPU profile submission failed")?;
        let (sender, receiver) = mpsc::sync_channel(1);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| e.to_string())?;
        receiver
            .recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let mapped = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|e| e.to_string())?;
        let ticks: &[u64] = bytemuck::cast_slice(&mapped);
        let seconds_per_tick = self.queue.get_timestamp_period() as f64 * 1e-9;
        let result = dispatches
            .iter()
            .enumerate()
            .map(|(i, dispatch)| {
                let elapsed = ticks[2 * i + 1].checked_sub(ticks[2 * i]).ok_or_else(|| {
                    format!(
                        "non-monotonic GPU timestamps for {}: start={}, end={}",
                        dispatch.label,
                        ticks[2 * i],
                        ticks[2 * i + 1]
                    )
                })?;
                // Equal timestamps remain explicitly zero: the caller must
                // treat them as unresolved, rather than as a cost-free stage.
                Ok((dispatch.label.clone(), elapsed as f64 * seconds_per_tick))
            })
            .collect();
        drop(mapped);
        staging.unmap();
        result
    }

    pub fn refocus(&mut self, depth: f32) -> GpuResult<GpuOutput> {
        let output = storage(
            &self.device,
            "refocused crop",
            (self.output_shape.0 * self.output_shape.1 * 4) as u64,
            wgpu::BufferUsages::COPY_SRC,
        );
        let submission = self.refocus_into(depth, &output)?;
        Ok(GpuOutput {
            device: self.device.clone(),
            queue: self.queue.clone(),
            buffer: output,
            submission,
            height: self.output_shape.0,
            width: self.output_shape.1,
            readback_pool: self.readback_pool.clone(),
        })
    }

    /// Queue a complete refocus into caller-owned GPU storage, without readback.
    /// Queue submissions order depth uniform updates and reuse of FFT workspace.
    fn refocus_into(
        &mut self,
        depth: f32,
        output: &wgpu::Buffer,
    ) -> GpuResult<wgpu::SubmissionIndex> {
        if !depth.is_finite() || !(self.max_coefficient * depth).is_finite() {
            return Err("GPU refocus depth must produce a finite float32 phase".into());
        }
        if output.size() < (self.output_shape.0 * self.output_shape.1 * 4) as u64 {
            return Err("GPU output buffer is too small".into());
        }
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.queue
            .write_buffer(&self.phase_params, 0, bytemuck::bytes_of(&depth));
        let crop_bindings = bind(
            &self.device,
            &self.crop_pipeline,
            "crop bindings",
            &[&self.crop_input, output, &self.crop_params],
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("holorefocus refocus"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("transfer, inverse FFT and amplitude"),
                timestamp_writes: None,
            });
            if let Some(phase) = &self.phase_dispatch {
                phase.encode(&mut pass);
            }
            for dispatch in &self.fft_dispatches {
                dispatch.encode(&mut pass);
            }
            pass.set_pipeline(&self.crop_pipeline);
            pass.set_bind_group(0, &crop_bindings, &[]);
            pass.dispatch_workgroups(self.crop_groups.0, self.crop_groups.1, self.crop_groups.2);
        }
        let submission = self
            .queue
            .submit([encoder.finish()])
            .ok_or("GPU command submission failed")?;
        if let Some(error) = pollster::block_on(validation.pop()) {
            return Err(format!("GPU refocus validation failed: {error}"));
        }
        Ok(submission)
    }
}

const PHASE_ROTATION: &str = r#"
fn phase_rotation(phase: f32) -> vec2<f32> {
    let bits = bitcast<u32>(phase);
    let exponent = (bits >> 23u) & 255u;
    if exponent == 0u { return vec2<f32>(1.0, phase); }
    let significand = (bits & 0x7fffffu) | 0x800000u;
    let base = (exponent - 1u) * 8192u;
    var rotation = multiply(rotations[base + (significand >> 12u)], rotations[base + 4096u + (significand & 4095u)]);
    if (bits & 0x80000000u) != 0u { rotation.y = -rotation.y; }
    return rotation;
}
"#;

const TRANSFER_SHADER: &str = r#"
struct Params { depth: f32, total: u32, dispatch_width: u32, unused: u32 }
@group(0) @binding(0) var<storage, read> spectrum: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> coefficients: array<f32>;
@group(0) @binding(2) var<storage, read> rotations: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> output_data: array<vec2<f32>>;
@group(0) @binding(4) var<uniform> params: Params;
fn multiply(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
}
// PHASE_ROTATION
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x + gid.y * params.dispatch_width;
    if index >= params.total { return; }
    let coefficient = coefficients[index];
    let phase = coefficient * params.depth;
    var transfer: vec2<f32>;
    if coefficient <= 0.0 { transfer = phase_rotation(phase); }
    else { transfer = vec2<f32>(exp(phase), 0.0); }
    output_data[index] = multiply(spectrum[index], transfer);
}
"#;

const FFT_SHADER: &str = r#"
struct Params { length: u32, stride: u32, rows: u32, unused: u32 }
@group(0) @binding(0) var<storage, read> input_data: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output_data: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> twiddle: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> params: Params;
fn multiply(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
}
@compute @workgroup_size(256)
fn radix4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let quarter = params.length / 4u;
    let j = gid.x;
    if j >= quarter || gid.y >= params.rows { return; }
    let row = gid.y * params.length;
    let k = j % params.stride;
    let twiddle_index = k * (params.length / (4u * params.stride));
    let a = input_data[row + j];
    let b = multiply(input_data[row + j + quarter], twiddle[twiddle_index]);
    let c = multiply(input_data[row + j + 2u*quarter], twiddle[2u*twiddle_index]);
    let d = multiply(input_data[row + j + 3u*quarter], twiddle[3u*twiddle_index]);
    let ac_plus = a + c;
    let ac_minus = a - c;
    let bd_plus = b + d;
    let bd_difference = b - d;
    let bd_i = vec2<f32>(-bd_difference.y, bd_difference.x);
    let output_index = row + (j / params.stride) * (4u * params.stride) + k;
    output_data[output_index] = ac_plus + bd_plus;
    output_data[output_index + params.stride] = ac_minus + bd_i;
    output_data[output_index + 2u*params.stride] = ac_plus - bd_plus;
    output_data[output_index + 3u*params.stride] = ac_minus - bd_i;
}
@compute @workgroup_size(256)
fn radix2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half = params.length / 2u;
    let j = gid.x;
    if j >= half || gid.y >= params.rows { return; }
    let row = gid.y * params.length;
    let k = j % params.stride;
    let a = input_data[row + j];
    let b = multiply(input_data[row + j + half], twiddle[k * (params.length / (2u * params.stride))]);
    let output_index = row + (j / params.stride) * (2u * params.stride) + k;
    output_data[output_index] = a + b;
    output_data[output_index + params.stride] = a - b;
}
"#;

const TRANSPOSE_SHADER: &str = r#"
struct Params { height: u32, width: u32, crop_start: u32, crop_size: u32 }
@group(0) @binding(0) var<storage, read> input_data: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output_data: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> params: Params;
var<workgroup> tile: array<vec2<f32>, 272>;
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let cropped_x = group.x * 16u + local.x;
    let x = cropped_x + params.crop_start;
    let y = group.y * 16u + local.y;
    if cropped_x < params.crop_size && y < params.height { tile[local.y * 17u + local.x] = input_data[y * params.width + x]; }
    workgroupBarrier();
    let output_x = group.y * 16u + local.x;
    let output_y = group.x * 16u + local.y;
    if output_x < params.height && output_y < params.crop_size {
        output_data[output_y * params.height + output_x] = tile[local.x * 17u + local.y];
    }
}
"#;

const CROP_SHADER: &str = r#"
struct Params { height: u32, width: u32, top: u32, left: u32, output_height: u32, output_width: u32, dispatch_width: u32, unused: u32 }
@group(0) @binding(0) var<storage, read> input_data: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x + gid.y * params.dispatch_width;
    if index >= params.output_height * params.output_width { return; }
    let row = index / params.output_width;
    let col = index % params.output_width;
    let value = input_data[(row + params.top) * params.width + col + params.left] / f32(params.height * params.width);
    let scale = max(abs(value.x), abs(value.y));
    if scale == 0.0 { output_data[index] = 0.0; }
    else { output_data[index] = scale * length(value / scale); }
}
"#;

// x-first transforms finish in [cropped x][y] order. Tile the final amplitude
// transpose so both source reads and row-major crop writes remain coalesced.
const CROP_TRANSPOSE_SHADER: &str = r#"
struct Params { height: u32, width: u32, top: u32, left: u32, output_height: u32, output_width: u32, dispatch_width: u32, unused: u32 }
@group(0) @binding(0) var<storage, read> input_data: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
var<workgroup> tile: array<f32,272>;
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let y = group.x * 16u + local.x;
    let x = group.y * 16u + local.y;
    if y < params.output_height && x < params.output_width {
        let value = input_data[(x+params.left)*params.height+y+params.top] / f32(params.height*params.width);
        let scale = max(abs(value.x),abs(value.y));
        var amplitude = 0.0;
        if scale != 0.0 { amplitude = scale * length(value/scale); }
        tile[local.y*17u+local.x] = amplitude;
    }
    workgroupBarrier();
    let output_y = group.x * 16u + local.y;
    let output_x = group.y * 16u + local.x;
    if output_y < params.output_height && output_x < params.output_width {
        output_data[output_y*params.output_width+output_x] = tile[local.x*17u+local.y];
    }
}
"#;

// A row of N values is factored as N=K*M. Workgroup g computes a K-point
// inverse FFT of x[g+M*q] and stores A[g*K+k]. Two 1024-value local buffers
// occupy 16 KiB, within WebGPU's portable workgroup-memory limit. The following
// register FFT combines A[g*K+k]*exp(2*pi*i*g*k/N) across g, producing k+K*l.
const FUSED_LOCAL_SHADER: &str = r#"
struct Params { length: u32, local_length: u32, rows: u32, unused: u32 }
@group(0) @binding(0) var<storage, read> input_data: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output_data: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> twiddle: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> params: Params;
var<workgroup> local_a: array<vec2<f32>,1024>;
var<workgroup> local_b: array<vec2<f32>,1024>;
fn multiply(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
}
fn read_local(index: u32, a: bool) -> vec2<f32> {
    if a { return local_a[index]; }
    return local_b[index];
}
fn write_local(index: u32, value: vec2<f32>, a: bool) {
    if a { local_a[index] = value; }
    else { local_b[index] = value; }
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) thread: vec3<u32>) {
    let factor = params.length / params.local_length;
    let row = group.y * params.length;
    for (var q=thread.x; q<params.local_length; q+=256u) {
        local_a[q] = input_data[row + group.x + q*factor];
    }
    workgroupBarrier();
    var stride = 1u;
    var source_a = true;
    while stride < params.local_length {
        var radix = 4u;
        if params.local_length / stride < 4u { radix = 2u; }
        let count = params.local_length / radix;
        for (var j=thread.x; j<count; j+=256u) {
            let k = j % stride;
            let index = k * (params.length / (radix * stride));
            let a = read_local(j, source_a);
            let b = multiply(read_local(j+count, source_a), twiddle[index]);
            let destination = (j / stride)*(radix*stride)+k;
            if radix == 4u {
                let c = multiply(read_local(j+2u*count, source_a), twiddle[2u*index]);
                let d = multiply(read_local(j+3u*count, source_a), twiddle[3u*index]);
                let ac_plus = a+c;
                let ac_minus = a-c;
                let bd_plus = b+d;
                let bd_difference = b-d;
                let bd_i = vec2<f32>(-bd_difference.y,bd_difference.x);
                write_local(destination, ac_plus+bd_plus, !source_a);
                write_local(destination+stride, ac_minus+bd_i, !source_a);
                write_local(destination+2u*stride, ac_plus-bd_plus, !source_a);
                write_local(destination+3u*stride, ac_minus-bd_i, !source_a);
            } else {
                write_local(destination, a+b, !source_a);
                write_local(destination+stride, a-b, !source_a);
            }
        }
        workgroupBarrier();
        source_a = !source_a;
        stride *= radix;
    }
    for (var k=thread.x; k<params.local_length; k+=256u) {
        output_data[row + group.x*params.local_length + k] = read_local(k,source_a);
    }
}
"#;

fn local_fft_shader(local_limit: usize, transfer: bool) -> String {
    let source = FUSED_LOCAL_SHADER.replace("1024>", &format!("{local_limit}>"));
    if !transfer {
        return source;
    }
    let declarations = r#"
struct PhaseParams { depth: f32, total: u32, dispatch_width: u32, unused: u32 }
@group(0) @binding(4) var<storage, read> coefficients: array<f32>;
@group(0) @binding(5) var<storage, read> rotations: array<vec2<f32>>;
@group(0) @binding(6) var<uniform> phase_params: PhaseParams;
"#;
    let load = r#"
fn propagated_load(index: u32) -> vec2<f32> {
    let coefficient = coefficients[index];
    let phase = coefficient * phase_params.depth;
    var transfer: vec2<f32>;
    if coefficient <= 0.0 { transfer = phase_rotation(phase); }
    else { transfer = vec2<f32>(exp(phase), 0.0); }
    return multiply(input_data[index], transfer);
}
"#;
    let source = source.replace(
        "input_data[row + group.x + q*factor]",
        "propagated_load(row + group.x + q*factor)",
    );
    format!("{declarations}\n{source}\n{PHASE_ROTATION}\n{load}")
}

// Generate explicit scalar registers, rather than dynamically indexed private
// arrays, so the compiler need not spill the small final FFT to device memory.
fn register_fft_shader(factor: usize) -> String {
    use std::fmt::Write;
    let mut shader = String::from(
        r#"
struct Params { length: u32, local_length: u32, rows: u32, unused: u32 }
@group(0) @binding(0) var<storage, read> input_data: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output_data: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> twiddle: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> params: Params;
fn multiply(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= params.local_length || gid.y >= params.rows { return; }
    let row = gid.y*params.length;
"#,
    );
    let bits = factor.trailing_zeros();
    for i in 0..factor {
        let g = i.reverse_bits() >> (usize::BITS - bits);
        writeln!(
            shader,
            "var v{i} = multiply(input_data[row+{g}u*params.local_length+k], twiddle[{g}u*k]);"
        )
        .unwrap();
    }
    let mut length = 2;
    while length <= factor {
        for base in (0..factor).step_by(length) {
            for j in 0..length / 2 {
                let a = base + j;
                let b = a + length / 2;
                let (sin, cos) = (2.0 * std::f64::consts::PI * j as f64 / length as f64).sin_cos();
                writeln!(
                    shader,
                    "let b{length}_{a} = multiply(v{b}, vec2<f32>({:.9e},{:.9e}));",
                    cos as f32, sin as f32
                )
                .unwrap();
                writeln!(shader, "let a{length}_{a} = v{a}; v{a}=a{length}_{a}+b{length}_{a}; v{b}=a{length}_{a}-b{length}_{a};").unwrap();
            }
        }
        length *= 2;
    }
    for i in 0..factor {
        writeln!(shader, "output_data[row+k+{i}u*params.local_length]=v{i};").unwrap();
    }
    shader.push_str("}\n");
    shader
}
