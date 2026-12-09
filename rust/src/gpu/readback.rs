//! Mapped readback with reusable staging and direct caller-buffer access.

use std::sync::{mpsc, Arc, Mutex};

use super::{GpuOutput, GpuResult};

#[derive(Default)]
pub(super) struct ReadbackPool {
    buffers: Mutex<Vec<wgpu::Buffer>>,
}

struct Lease {
    buffer: wgpu::Buffer,
    pool: Arc<ReadbackPool>,
    reuse: bool,
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.buffer.unmap();
        if self.reuse {
            let mut buffers = self.pool.buffers.lock().unwrap_or_else(|e| e.into_inner());
            // Bound retained staging memory even with concurrent readers.
            if buffers.len() < 2 {
                buffers.push(self.buffer.clone());
            }
        }
    }
}

impl ReadbackPool {
    fn acquire(self: &Arc<Self>, device: &wgpu::Device, bytes: u64, reuse: bool) -> Lease {
        let cached = if reuse {
            let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            buffers
                .iter()
                .position(|buffer| buffer.size() == bytes)
                .map(|index| buffers.swap_remove(index))
        } else {
            None
        };
        let buffer = cached.unwrap_or_else(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("holorefocus reusable readback"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        Lease {
            buffer,
            pool: self.clone(),
            reuse,
        }
    }
}

impl GpuOutput {
    /// Wait for a GPU copy, then consume its mapped slice without an intermediate Vec.
    /// The slice cannot escape the callback; its staging buffer is unmapped before reuse.
    pub fn readback_with<T>(&self, consume: impl FnOnce(&[f32]) -> T) -> GpuResult<T> {
        let reuse = match std::env::var("HOLOREFOCUS_GPU_READBACK").as_deref() {
            Ok("fresh") => false,
            Ok("reuse") | Err(_) => true,
            Ok(_) => return Err("HOLOREFOCUS_GPU_READBACK must be 'fresh' or 'reuse'".into()),
        };
        let bytes = (self.height * self.width * 4) as u64;
        let lease = self.readback_pool.acquire(&self.device, bytes, reuse);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("holorefocus readback encoder"),
            });
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &lease.buffer, 0, bytes);
        let submission = self
            .queue
            .submit([encoder.finish()])
            .ok_or("GPU command submission failed")?;
        let (sender, receiver) = mpsc::sync_channel(1);
        lease
            .buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| format!("GPU readback synchronization failed: {e}"))?;
        receiver
            .recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("GPU readback mapping failed: {e}"))?;
        let mapped = lease
            .buffer
            .slice(..)
            .get_mapped_range()
            .map_err(|e| format!("GPU mapped range unavailable: {e}"))?;
        let result = consume(bytemuck::cast_slice::<u8, f32>(&mapped));
        drop(mapped);
        // Lease unmaps and returns this staging allocation to the originating device's pool.
        Ok(result)
    }

    pub fn readback(&self) -> GpuResult<Vec<f32>> {
        self.readback_with(|values| values.to_vec())
    }

    pub fn readback_into(&self, destination: &mut [f32]) -> GpuResult<()> {
        if destination.len() != self.height * self.width {
            return Err("readback destination must match the output shape".into());
        }
        self.readback_with(|values| destination.copy_from_slice(values))
    }
}
