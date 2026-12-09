//! Streaming minimum-amplitude projection without intermediate host transfers.

use super::{bind, dispatch_1d, initialized, pipeline, storage, GpuEngine, GpuOutput, GpuResult};
use crate::core::linspace;

/// Resources are independent of the number of depths and reusable across calls.
pub(super) struct ProjectionState {
    amplitudes: wgpu::Buffer,
    minimum: wgpu::Buffer,
    parameters: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    groups: (u32, u32, u32),
    dispatch_width: u32,
}

impl ProjectionState {
    fn new(engine: &GpuEngine) -> GpuResult<Self> {
        let pixels = engine.output_shape.0 * engine.output_shape.1;
        let validation = engine
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let amplitudes = storage(
            &engine.device,
            "projection amplitude scratch",
            pixels as u64 * 4,
            wgpu::BufferUsages::empty(),
        );
        let minimum = storage(
            &engine.device,
            "projection minimum and depth",
            pixels as u64 * 8,
            wgpu::BufferUsages::COPY_SRC,
        );
        let (x, y, dispatch_width) = dispatch_1d(
            pixels as u32,
            engine.device.limits().max_compute_workgroups_per_dimension,
        );
        let parameters = initialized(
            &engine.device,
            "projection reduction parameters",
            bytemuck::cast_slice(&[0u32, pixels as u32, dispatch_width, 1]),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let pipeline = pipeline(
            &engine.device,
            "minimum amplitude and depth",
            REDUCE_SHADER,
            "main",
        );
        let bindings = bind(
            &engine.device,
            &pipeline,
            "projection reduction bindings",
            &[&amplitudes, &minimum, &parameters],
        );
        if let Some(error) = pollster::block_on(validation.pop()) {
            return Err(format!("GPU projection validation failed: {error}"));
        }
        Ok(Self {
            amplitudes,
            minimum,
            parameters,
            pipeline,
            bindings,
            groups: (x, y, 1),
            dispatch_width,
        })
    }
}

impl GpuEngine {
    /// Return row-major `(height, width, 2)` amplitude/depth pairs. Every plane
    /// is reduced on the GPU; only the final projection is transferred back.
    pub fn project(&mut self, min: f32, max: f32, steps: usize) -> GpuResult<Vec<f32>> {
        if steps == 0 || !min.is_finite() || !max.is_finite() {
            return Err("projection needs finite depths and positive steps".into());
        }
        let state = match self.projection.take() {
            Some(state) => state,
            None => ProjectionState::new(self)?,
        };
        let result = self.project_with_state(&state, min, max, steps);
        // Keep bounded scratch allocations even when a depth fails validation.
        self.projection = Some(state);
        result
    }

    fn project_with_state(
        &mut self,
        state: &ProjectionState,
        min: f32,
        max: f32,
        steps: usize,
    ) -> GpuResult<Vec<f32>> {
        let pixels = self.output_shape.0 * self.output_shape.1;
        let mut last_submission = None;
        for index in 0..steps {
            // Match the CPU implementation's float32 rounding and endpoint
            // construction, including descending ranges and a single step.
            let depth = linspace(min, max, steps, index);
            self.refocus_into(depth, &state.amplitudes)?;
            self.queue.write_buffer(
                &state.parameters,
                0,
                bytemuck::cast_slice(&[
                    depth.to_bits(),
                    pixels as u32,
                    state.dispatch_width,
                    u32::from(index == 0),
                ]),
            );
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("projection reduction"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("streaming minimum amplitude and first depth"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&state.pipeline);
                pass.set_bind_group(0, &state.bindings, &[]);
                pass.dispatch_workgroups(state.groups.0, state.groups.1, state.groups.2);
            }
            // Submission order places the parameter update after the previous
            // reduction and before this one, with no per-plane CPU wait. The
            // next FFT may reuse the same scratch only after this reduction.
            last_submission = self.queue.submit([encoder.finish()]);
            if last_submission.is_none() {
                return Err("GPU projection submission failed".into());
            }
        }
        GpuOutput {
            device: self.device.clone(),
            queue: self.queue.clone(),
            buffer: state.minimum.clone(),
            submission: last_submission.ok_or("GPU projection has no submission")?,
            height: self.output_shape.0,
            width: self.output_shape.1 * 2,
            readback_pool: self.readback_pool.clone(),
        }
        .readback()
    }
}

const REDUCE_SHADER: &str = r#"
struct Params { depth: f32, total: u32, dispatch_width: u32, first: u32 }
@group(0) @binding(0) var<storage, read> amplitudes: array<f32>;
@group(0) @binding(1) var<storage, read_write> minimum: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.y * params.dispatch_width + id.x;
    if index >= params.total { return; }
    var best = vec2<f32>(bitcast<f32>(0x7f800000u), 0.0);
    if params.first == 0u { best = minimum[index]; }
    let amplitude = amplitudes[index];
    // Strict comparison preserves the first depth on ties, and leaves NaNs
    // untouched exactly as the previous CPU streaming reduction did.
    if amplitude < best.x { best = vec2<f32>(amplitude, params.depth); }
    minimum[index] = best;
}
"#;
