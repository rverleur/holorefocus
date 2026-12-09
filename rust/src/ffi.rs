//! Stable C ABI. MATLAB, C/C++, and other bindings use the same Rust engines.
//!
//! Raw pointers follow the contract in include/holorefocus.h: callers supply
//! valid aligned storage and do not race handle destruction with active calls.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::mem::{align_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::sync::{Mutex, MutexGuard};

use rayon::prelude::*;
use rayon::ThreadPool;

use crate::core;
use crate::gpu;

const ABI_VERSION: u32 = 1;
const INVALID_ARGUMENT: i32 = 1;
const RUNTIME_ERROR: i32 = 2;
const PANIC: i32 = 3;
const ROW_MAJOR: u32 = 0;
const COLUMN_MAJOR: u32 = 1;
const CPU: u32 = 0;
const GPU: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct AbiHeader {
    abi_version: u32,
    struct_size: u32,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HolorefocusConfig {
    abi_version: u32,
    struct_size: u32,
    wavelength: f64,
    pixel_pitch: f64,
    padding_factor: f64,
    use_next_power_of_two: u32,
    apodization: u32,
    padding_mode: u32,
    padding_value: f32,
    threads: u32,
    device: u32,
}

impl Default for HolorefocusConfig {
    fn default() -> Self {
        Self {
            abi_version: ABI_VERSION,
            struct_size: size_of::<Self>() as u32,
            wavelength: 532e-9,
            pixel_pitch: 1.07e-6,
            padding_factor: 1.0,
            use_next_power_of_two: 1,
            apodization: 1,
            padding_mode: 1,
            padding_value: 0.0,
            threads: 0,
            device: CPU,
        }
    }
}

#[repr(C)]
pub struct HolorefocusInfo {
    abi_version: u32,
    struct_size: u32,
    device: u32,
    threads: u32,
    height: usize,
    width: usize,
    padded_height: usize,
    padded_width: usize,
    backend: [c_char; 32],
    adapter: [c_char; 128],
    strategy: [c_char; 256],
    fft_strategy: [c_char; 128],
    crop_strategy: [c_char; 128],
}

struct NativeEngine {
    pool: ThreadPool,
    engine: core::Engine,
    gpu: Option<gpu::GpuEngine>,
    height: usize,
    width: usize,
}

pub struct HolorefocusEngine {
    inner: Mutex<NativeEngine>,
}

pub struct HolorefocusOutput {
    output: gpu::GpuOutput,
}

struct FfiError {
    status: i32,
    message: String,
}

type FfiResult<T> = std::result::Result<T, FfiError>;

fn invalid(message: impl Into<String>) -> FfiError {
    FfiError {
        status: INVALID_ARGUMENT,
        message: message.into(),
    }
}

fn runtime(message: impl Into<String>) -> FfiError {
    FfiError {
        status: RUNTIME_ERROR,
        message: message.into(),
    }
}

fn set_error(message: &str) {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::new(message.replace('\0', " ")).unwrap_or_default();
    });
}

fn boundary(operation: impl FnOnce() -> FfiResult<()>) -> i32 {
    set_error("");
    match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(Ok(())) => 0,
        Ok(Err(error)) => {
            set_error(&error.message);
            error.status
        }
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("Rust panic in holorefocus");
            set_error(message);
            PANIC
        }
    }
}

fn validate_pointer<T>(pointer: *const T, label: &str) -> FfiResult<()> {
    if pointer.is_null() || (pointer as usize) % align_of::<T>() != 0 {
        Err(invalid(format!(
            "{label} must be a non-null aligned pointer"
        )))
    } else {
        Ok(())
    }
}

fn validate_layout(layout: u32) -> FfiResult<()> {
    if layout == ROW_MAJOR || layout == COLUMN_MAJOR {
        Ok(())
    } else {
        Err(invalid("layout must be row-major (0) or column-major (1)"))
    }
}

unsafe fn validate_header<T>(pointer: *const T, label: &str) -> FfiResult<()> {
    // Read only the fixed prefix until the caller's declared size is verified.
    let header = ptr::read(pointer.cast::<AbiHeader>());
    if header.abi_version != ABI_VERSION || header.struct_size as usize != size_of::<T>() {
        Err(invalid(format!(
            "{label} ABI version or struct size does not match this library"
        )))
    } else {
        Ok(())
    }
}

fn validate_config(config: &HolorefocusConfig) -> FfiResult<()> {
    if config.abi_version != ABI_VERSION
        || config.struct_size as usize != size_of::<HolorefocusConfig>()
    {
        return Err(invalid(
            "HolorefocusConfig ABI version or struct size does not match this library",
        ));
    }
    if config.device > GPU
        || config.use_next_power_of_two > 1
        || config.apodization > 1
        || config.padding_mode > 3
    {
        return Err(invalid("invalid device, padding or apodization option"));
    }
    core::validate_optics(config.wavelength, config.pixel_pitch).map_err(invalid)?;
    if !config.padding_factor.is_finite()
        || config.padding_factor < 0.0
        || !config.padding_value.is_finite()
    {
        return Err(invalid(
            "padding factor must be finite/non-negative and padding value finite",
        ));
    }
    Ok(())
}

unsafe fn engine_lock<'a>(
    handle: *mut HolorefocusEngine,
) -> FfiResult<MutexGuard<'a, NativeEngine>> {
    validate_pointer(handle, "engine")?;
    // SAFETY: the public C contract requires a live handle created by this library.
    (&*handle)
        .inner
        .lock()
        .map_err(|_| runtime("engine lock was poisoned by an earlier panic"))
}

fn input_row_major(
    input: &[f32],
    height: usize,
    width: usize,
    layout: u32,
) -> core::Result<Vec<f32>> {
    let mut values = core::zeros(input.len())?;
    if layout == ROW_MAJOR {
        values.copy_from_slice(input);
    } else {
        const TILE: usize = 32;
        values
            .par_chunks_mut(width * height.min(TILE))
            .enumerate()
            .for_each(|(block, rows)| {
                let first_row = block * TILE;
                let row_count = rows.len() / width;
                for first_col in (0..width).step_by(TILE) {
                    for row in 0..row_count {
                        for col in first_col..(first_col + TILE).min(width) {
                            rows[row * width + col] = input[col * height + first_row + row];
                        }
                    }
                }
            });
    }
    Ok(values)
}

fn write_layout(input: &[f32], output: &mut [f32], height: usize, width: usize, layout: u32) {
    if layout == ROW_MAJOR {
        output.copy_from_slice(input);
    } else {
        const TILE: usize = 32;
        output
            .par_chunks_mut(height * width.min(TILE))
            .enumerate()
            .for_each(|(block, columns)| {
                let first_col = block * TILE;
                let col_count = columns.len() / height;
                for first_row in (0..height).step_by(TILE) {
                    for col in 0..col_count {
                        for row in first_row..(first_row + TILE).min(height) {
                            columns[col * height + row] = input[row * width + first_col + col];
                        }
                    }
                }
            });
    }
}

fn write_text<const N: usize>(destination: &mut [c_char; N], text: &str) {
    let mut length = text.len().min(N - 1);
    while !text.is_char_boundary(length) {
        length -= 1;
    }
    for (out, byte) in destination.iter_mut().zip(text.as_bytes()[..length].iter()) {
        *out = *byte as c_char;
    }
}

#[no_mangle]
pub extern "C" fn holorefocus_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn holorefocus_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn holorefocus_config_default(config: *mut HolorefocusConfig) -> i32 {
    boundary(|| {
        validate_pointer(config, "config")?;
        ptr::write(config, HolorefocusConfig::default());
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn holorefocus_create(
    image: *const f32,
    image_len: usize,
    height: usize,
    width: usize,
    layout: u32,
    config: *const HolorefocusConfig,
    output: *mut *mut HolorefocusEngine,
) -> i32 {
    boundary(|| {
        validate_pointer(output, "output engine handle")?;
        ptr::write(output, ptr::null_mut());
        validate_pointer(image, "image")?;
        validate_pointer(config, "config")?;
        validate_header(config, "HolorefocusConfig")?;
        validate_layout(layout)?;
        let config = ptr::read(config);
        validate_config(&config)?;
        let pixels = core::size(height, width).map_err(invalid)?;
        if image_len != pixels {
            return Err(invalid("image_len must equal height*width"));
        }
        let input = slice::from_raw_parts(image, pixels);
        let pool = core::pool(config.threads as usize).map_err(runtime)?;
        let mode = match config.padding_mode {
            0 => "constant",
            1 => "replicate",
            2 => "reflect",
            _ => "circular",
        };
        let apodization = if config.apodization == 1 {
            Some("hann")
        } else {
            None
        };
        let (_, _, mut engine) = pool
            .install(|| {
                let values = input_row_major(input, height, width, layout)?;
                core::prepare(
                    values,
                    height,
                    width,
                    None,
                    config.wavelength,
                    config.pixel_pitch,
                    config.padding_factor,
                    config.use_next_power_of_two == 1,
                    apodization,
                    mode,
                    config.padding_value,
                )
            })
            .map_err(runtime)?;
        let gpu = if config.device == GPU {
            let gpu = gpu::GpuEngine::new(
                &engine.spectrum,
                &engine.coefficients,
                engine.height,
                engine.width,
                engine.crop,
            )
            .map_err(runtime)?;
            engine.work = Vec::new();
            engine.spatial = Vec::new();
            Some(gpu)
        } else {
            None
        };
        let handle = HolorefocusEngine {
            inner: Mutex::new(NativeEngine {
                pool,
                engine,
                gpu,
                height,
                width,
            }),
        };
        ptr::write(output, Box::into_raw(Box::new(handle)));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn holorefocus_info(
    handle: *mut HolorefocusEngine,
    output: *mut HolorefocusInfo,
) -> i32 {
    boundary(|| {
        validate_pointer(output, "info")?;
        validate_header(output, "HolorefocusInfo")?;
        let state = engine_lock(handle)?;
        let mut info = HolorefocusInfo {
            abi_version: ABI_VERSION,
            struct_size: size_of::<HolorefocusInfo>() as u32,
            device: if state.gpu.is_some() { GPU } else { CPU },
            threads: state.pool.current_num_threads() as u32,
            height: state.height,
            width: state.width,
            padded_height: state.engine.height,
            padded_width: state.engine.width,
            backend: [0; 32],
            adapter: [0; 128],
            strategy: [0; 256],
            fft_strategy: [0; 128],
            crop_strategy: [0; 128],
        };
        if let Some(gpu) = &state.gpu {
            write_text(&mut info.backend, gpu.backend());
            write_text(&mut info.adapter, gpu.adapter_name());
            let (fft, crop) = gpu.strategy();
            write_text(&mut info.strategy, &format!("{fft}; {crop}"));
            write_text(&mut info.fft_strategy, &fft);
            write_text(&mut info.crop_strategy, &crop);
        } else {
            write_text(&mut info.backend, "RustFFT/Rayon");
            write_text(&mut info.adapter, "CPU");
            write_text(
                &mut info.strategy,
                "cached transposed spectrum; full inverse FFT; cropped magnitude",
            );
            write_text(
                &mut info.fft_strategy,
                "RustFFT/Rayon separable inverse FFT",
            );
            write_text(&mut info.crop_strategy, "full transform; cropped magnitude");
        }
        ptr::write(output, info);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn holorefocus_refocus(
    handle: *mut HolorefocusEngine,
    depth: f32,
    output: *mut f32,
    output_len: usize,
    layout: u32,
) -> i32 {
    boundary(|| {
        validate_pointer(output, "output")?;
        validate_layout(layout)?;
        if !depth.is_finite() {
            return Err(invalid("depth must be finite"));
        }
        let mut state = engine_lock(handle)?;
        let pixels = core::size(state.height, state.width).map_err(invalid)?;
        if output_len < pixels {
            return Err(invalid("output buffer is smaller than height*width"));
        }
        let destination = slice::from_raw_parts_mut(output, pixels);
        if let Some(gpu) = state.gpu.as_mut() {
            let output = gpu.refocus(depth).map_err(runtime)?;
            return output
                .readback_with(|mapped| {
                    state.pool.install(|| {
                        write_layout(mapped, destination, state.height, state.width, layout)
                    })
                })
                .map_err(runtime);
        }
        let NativeEngine { pool, engine, .. } = &mut *state;
        let values = pool.install(|| engine.refocus(&[depth])).map_err(runtime)?;
        state
            .pool
            .install(|| write_layout(&values, destination, state.height, state.width, layout));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn holorefocus_refocus_resident_wait(
    handle: *mut HolorefocusEngine,
    depth: f32,
) -> i32 {
    boundary(|| {
        let mut state = engine_lock(handle)?;
        let gpu = state
            .gpu
            .as_mut()
            .ok_or_else(|| invalid("resident refocusing requires a GPU engine"))?;
        gpu.refocus(depth)
            .and_then(|output| output.synchronize())
            .map_err(runtime)
    })
}

#[no_mangle]
pub unsafe extern "C" fn holorefocus_refocus_resident(
    handle: *mut HolorefocusEngine,
    depth: f32,
    output: *mut *mut HolorefocusOutput,
) -> i32 {
    boundary(|| {
        validate_pointer(output, "output handle")?;
        ptr::write(output, ptr::null_mut());
        let mut state = engine_lock(handle)?;
        let gpu = state
            .gpu
            .as_mut()
            .ok_or_else(|| invalid("resident refocusing requires a GPU engine"))?;
        let output_value = gpu.refocus(depth).map_err(runtime)?;
        ptr::write(
            output,
            Box::into_raw(Box::new(HolorefocusOutput {
                output: output_value,
            })),
        );
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn holorefocus_output_wait(handle: *mut HolorefocusOutput) -> i32 {
    boundary(|| {
        validate_pointer(handle, "GPU output handle")?;
        (&*handle).output.synchronize().map_err(runtime)
    })
}

#[no_mangle]
pub unsafe extern "C" fn holorefocus_output_read(
    handle: *mut HolorefocusOutput,
    destination: *mut f32,
    destination_len: usize,
    layout: u32,
) -> i32 {
    boundary(|| {
        validate_pointer(handle, "GPU output handle")?;
        validate_pointer(destination, "destination")?;
        validate_layout(layout)?;
        let output = &(*handle).output;
        let (height, width) = output.shape();
        let pixels = core::size(height, width).map_err(invalid)?;
        if destination_len < pixels {
            return Err(invalid(
                "destination buffer is smaller than the output shape",
            ));
        }
        output
            .readback_with(|mapped| {
                write_layout(
                    mapped,
                    slice::from_raw_parts_mut(destination, pixels),
                    height,
                    width,
                    layout,
                )
            })
            .map_err(runtime)
    })
}

#[no_mangle]
pub unsafe extern "C" fn holorefocus_output_destroy(handle: *mut HolorefocusOutput) -> i32 {
    boundary(|| {
        if !handle.is_null() {
            validate_pointer(handle, "GPU output handle")?;
            drop(Box::from_raw(handle));
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn holorefocus_destroy(handle: *mut HolorefocusEngine) -> i32 {
    boundary(|| {
        if !handle.is_null() {
            validate_pointer(handle, "engine")?;
            drop(Box::from_raw(handle));
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_api_layouts_lengths_and_cpu_resident_rejection() {
        unsafe {
            let mut config = HolorefocusConfig::default();
            config.apodization = 0;
            config.padding_factor = 0.0;
            config.use_next_power_of_two = 0;
            config.threads = 2;
            let row_major = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
            let column_major = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
            for (input, layout) in [(&row_major, ROW_MAJOR), (&column_major, COLUMN_MAJOR)] {
                let mut handle = ptr::null_mut();
                assert_eq!(
                    holorefocus_create(input.as_ptr(), 6, 2, 3, layout, &config, &mut handle),
                    0
                );
                let mut output = [0.0; 6];
                assert_eq!(
                    holorefocus_refocus(handle, 0.0, output.as_mut_ptr(), 5, ROW_MAJOR),
                    INVALID_ARGUMENT
                );
                assert_eq!(
                    holorefocus_refocus(handle, 0.0, output.as_mut_ptr(), 6, ROW_MAJOR),
                    0
                );
                for (actual, expected) in output.iter().zip(row_major.iter()) {
                    assert!((actual - expected).abs() < 1e-5);
                }
                assert_eq!(
                    holorefocus_refocus(handle, 0.0, output.as_mut_ptr(), 6, COLUMN_MAJOR),
                    0
                );
                for (actual, expected) in output.iter().zip(column_major.iter()) {
                    assert!((actual - expected).abs() < 1e-5);
                }
                assert_eq!(
                    holorefocus_refocus_resident_wait(handle, 0.0),
                    INVALID_ARGUMENT
                );
                let mut info = std::mem::MaybeUninit::<HolorefocusInfo>::zeroed().assume_init();
                info.abi_version = ABI_VERSION;
                info.struct_size = 8;
                assert_eq!(holorefocus_info(handle, &mut info), INVALID_ARGUMENT);
                assert_eq!(info.struct_size, 8);
                info.struct_size = size_of::<HolorefocusInfo>() as u32;
                assert_eq!(holorefocus_info(handle, &mut info), 0);
                assert_eq!((info.height, info.width), (2, 3));
                assert_eq!(holorefocus_destroy(handle), 0);
            }
        }
    }

    #[test]
    fn invalid_config_and_null_outputs_are_rejected() {
        unsafe {
            assert_eq!(
                holorefocus_config_default(ptr::null_mut()),
                INVALID_ARGUMENT
            );
            let mut config = HolorefocusConfig::default();
            config.abi_version = 999;
            let mut output = ptr::null_mut();
            assert_eq!(
                holorefocus_create([1.0].as_ptr(), 1, 1, 1, ROW_MAJOR, &config, &mut output),
                INVALID_ARGUMENT
            );
            assert!(output.is_null());
            assert_eq!(holorefocus_destroy(ptr::null_mut()), 0);
        }
    }

    #[test]
    fn column_layout_conversion_handles_partial_tiles() {
        let (height, width) = (37, 73);
        let row_major: Vec<_> = (0..height * width).map(|value| value as f32).collect();
        let mut column_major = vec![0.0; row_major.len()];
        write_layout(&row_major, &mut column_major, height, width, COLUMN_MAJOR);
        for row in 0..height {
            for column in 0..width {
                assert_eq!(
                    column_major[column * height + row],
                    row_major[row * width + column]
                );
            }
        }
        assert_eq!(
            input_row_major(&column_major, height, width, COLUMN_MAJOR).unwrap(),
            row_major
        );
    }
}
