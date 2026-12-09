//! CPU hologram processing with reusable, parallel single-precision FFT plans.

mod gpu;

use std::sync::Arc;

use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

type Result<T> = std::result::Result<T, String>;
type Crop = (usize, usize, usize, usize);

fn py_error(message: String) -> PyErr {
    PyValueError::new_err(message)
}

fn size(height: usize, width: usize) -> Result<usize> {
    if height == 0 || width == 0 {
        return Err("image dimensions must be positive".into());
    }
    height
        .checked_mul(width)
        .filter(|n| *n <= isize::MAX as usize / 8)
        .ok_or_else(|| "image dimensions are too large".into())
}

fn zeros<T: Default + Clone>(length: usize) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(length)
        .map_err(|e| format!("unable to allocate array: {e}"))?;
    result.resize(length, T::default());
    Ok(result)
}

fn pool(threads: usize) -> Result<ThreadPool> {
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())
}

fn input_f32(array: PyReadonlyArray2<'_, f32>) -> PyResult<(usize, usize, Vec<f32>)> {
    let view = array.as_array();
    let (height, width) = view.dim();
    size(height, width).map_err(py_error)?;
    Ok((height, width, view.iter().copied().collect()))
}

fn input_complex(
    array: PyReadonlyArray2<'_, Complex32>,
) -> PyResult<(usize, usize, Vec<Complex32>)> {
    let view = array.as_array();
    let (height, width) = view.dim();
    size(height, width).map_err(py_error)?;
    Ok((height, width, view.iter().copied().collect()))
}

fn array2<'py, T: numpy::Element>(
    py: Python<'py>,
    h: usize,
    w: usize,
    values: Vec<T>,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    Ok(Array2::from_shape_vec((h, w), values)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py))
}

fn array3<'py>(
    py: Python<'py>,
    a: usize,
    b: usize,
    c: usize,
    values: Vec<f32>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    Ok(Array3::from_shape_vec((a, b, c), values)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py))
}

fn normalize(
    mut image: Vec<f32>,
    height: usize,
    width: usize,
    background: Option<(usize, usize, Vec<f32>)>,
) -> Result<Vec<f32>> {
    if let Some((bh, bw, values)) = background {
        if (bh, bw) != (1, 1) && (bh, bw) != (height, width) {
            return Err("background must have shape (1, 1) or match image".into());
        }
        image.par_iter_mut().enumerate().for_each(|(i, pixel)| {
            let denominator = values[if values.len() == 1 { 0 } else { i }];
            let denominator = if denominator < f32::EPSILON {
                f32::EPSILON
            } else {
                denominator
            };
            *pixel /= denominator;
            if *pixel < 0.0 {
                *pixel = 0.0;
            }
        });
    } else {
        image.par_iter_mut().for_each(|pixel| {
            if *pixel < 0.0 {
                *pixel = 0.0;
            }
        });
    }
    Ok(image)
}

fn hann(length: usize) -> Vec<f32> {
    if length == 1 {
        return vec![1.0];
    }
    let increment = (2.0 * std::f64::consts::PI / (length - 1) as f64) as f32;
    (0..length)
        .map(|i| 0.5 - 0.5 * (i as f32 * increment).cos())
        .collect()
}

fn apodize(
    mut image: Vec<f32>,
    height: usize,
    width: usize,
    apodization: Option<&str>,
) -> Result<Vec<f32>> {
    match apodization.map(str::to_lowercase).as_deref() {
        None | Some("none") => return Ok(image),
        Some("hann") => {}
        Some(other) => return Err(format!("Unsupported apodization window: {other}")),
    }
    let rows = hann(height);
    let cols = hann(width);
    image
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(row, values)| {
            for (col, value) in values.iter_mut().enumerate() {
                *value *= rows[row] * cols[col];
            }
        });
    Ok(image)
}

#[derive(Clone, Copy)]
enum PadMode {
    Constant,
    Replicate,
    Reflect,
    Circular,
}

fn pad_mode(mode: &str) -> Result<PadMode> {
    match mode {
        "constant" => Ok(PadMode::Constant),
        "replicate" => Ok(PadMode::Replicate),
        "reflect" => Ok(PadMode::Reflect),
        "circular" => Ok(PadMode::Circular),
        _ => Err(format!("unsupported padding mode: {mode}")),
    }
}

fn map_index(index: isize, length: usize, mode: PadMode) -> Option<usize> {
    if (0..length as isize).contains(&index) {
        return Some(index as usize);
    }
    match mode {
        PadMode::Constant => None,
        PadMode::Replicate => Some(index.clamp(0, length as isize - 1) as usize),
        PadMode::Reflect => Some(if index < 0 {
            -index
        } else {
            2 * length as isize - 2 - index
        } as usize),
        PadMode::Circular => Some(index.rem_euclid(length as isize) as usize),
    }
}

fn pad_once(
    image: &[f32],
    height: usize,
    width: usize,
    sides: (usize, usize, usize, usize),
    mode: PadMode,
    value: f32,
) -> Result<(Vec<f32>, usize, usize)> {
    let (top, bottom, left, right) = sides;
    match mode {
        PadMode::Reflect
            if top >= height || bottom >= height || left >= width || right >= width =>
        {
            return Err(
                "reflect padding must be smaller than the corresponding input dimension".into(),
            )
        }
        PadMode::Circular if top > height || bottom > height || left > width || right > width => {
            return Err("circular padding cannot wrap more than once".into())
        }
        _ => {}
    }
    let out_h = height
        .checked_add(top)
        .and_then(|h| h.checked_add(bottom))
        .ok_or("padding is too large")?;
    let out_w = width
        .checked_add(left)
        .and_then(|w| w.checked_add(right))
        .ok_or("padding is too large")?;
    let mut output = zeros::<f32>(size(out_h, out_w)?)?;
    let row_indices: Vec<_> = (0..out_h)
        .map(|r| map_index(r as isize - top as isize, height, mode))
        .collect();
    let col_indices: Vec<_> = (0..out_w)
        .map(|c| map_index(c as isize - left as isize, width, mode))
        .collect();
    output
        .par_chunks_mut(out_w)
        .enumerate()
        .for_each(|(row, pixels)| {
            for (col, pixel) in pixels.iter_mut().enumerate() {
                *pixel = match (row_indices[row], col_indices[col]) {
                    (Some(r), Some(c)) => image[r * width + c],
                    _ => value,
                };
            }
        });
    Ok((output, out_h, out_w))
}

fn padding(
    image: &[f32],
    height: usize,
    width: usize,
    factor: f64,
    next_power: bool,
    mode: &str,
    value: f32,
) -> Result<(Vec<f32>, usize, usize, Crop)> {
    if !factor.is_finite() || factor < 0.0 {
        return Err("padding_factor must be finite and non-negative".into());
    }
    let top_float = factor * height as f64;
    let left_float = factor * width as f64;
    if top_float > isize::MAX as f64 || left_float > isize::MAX as f64 {
        return Err("padding is too large".into());
    }
    let top = top_float as usize;
    let left = left_float as usize;
    let mode = pad_mode(mode)?;
    let (first, first_h, first_w) =
        pad_once(image, height, width, (top, top, left, left), mode, value)?;
    let crop = (top, top + height, left, left + width);
    if !next_power {
        return Ok((first, first_h, first_w, crop));
    }
    let target_h = first_h
        .checked_next_power_of_two()
        .ok_or("padded dimension is too large")?;
    let target_w = first_w
        .checked_next_power_of_two()
        .ok_or("padded dimension is too large")?;
    if target_h == first_h && target_w == first_w {
        return Ok((first, first_h, first_w, crop));
    }
    let (padded, h, w) = pad_once(
        &first,
        first_h,
        first_w,
        (0, target_h - first_h, 0, target_w - first_w),
        mode,
        value,
    )?;
    Ok((padded, h, w, crop))
}

fn frequency(index: usize, length: usize, pitch: f64) -> f32 {
    let signed = if index < (length + 1) / 2 {
        index as isize
    } else {
        index as isize - length as isize
    };
    signed as f32 * (1.0 / (length as f64 * pitch)) as f32
}

fn validate_optics(wavelength: f64, pitch: f64) -> Result<()> {
    if !wavelength.is_finite() || wavelength <= 0.0 || !pitch.is_finite() || pitch <= 0.0 {
        Err("wavelength and pixel_pitch must be finite and positive".into())
    } else {
        Ok(())
    }
}

// Negative coefficients encode imaginary propagating kernels. Positive
// coefficients encode the real evanescent kernel, preserving the Python sign.
fn kernel_coefficients(
    height: usize,
    width: usize,
    wavelength: f64,
    pitch: f64,
    transposed: bool,
) -> Result<Vec<f32>> {
    validate_optics(wavelength, pitch)?;
    let mut coefficients = zeros::<f32>(size(height, width)?)?;
    let fx: Vec<_> = (0..width)
        .map(|i| wavelength as f32 * frequency(i, width, pitch))
        .collect();
    let fy: Vec<_> = (0..height)
        .map(|i| wavelength as f32 * frequency(i, height, pitch))
        .collect();
    let wave_number = (2.0 * std::f64::consts::PI / wavelength) as f32;
    let stride = if transposed { height } else { width };
    coefficients
        .par_chunks_mut(stride)
        .enumerate()
        .for_each(|(outer, values)| {
            for (inner, coefficient) in values.iter_mut().enumerate() {
                let (y, x) = if transposed {
                    (inner, outer)
                } else {
                    (outer, inner)
                };
                let term = (1.0 - fx[x] * fx[x]) - fy[y] * fy[y];
                *coefficient = if term >= 0.0 {
                    -wave_number * term.sqrt()
                } else {
                    wave_number * (-term).sqrt()
                };
            }
        });
    Ok(coefficients)
}

fn coefficient_complex(coefficient: f32) -> Complex32 {
    if coefficient <= 0.0 {
        Complex32::new(0.0, coefficient)
    } else {
        Complex32::new(coefficient, 0.0)
    }
}

fn transpose(input: &[Complex32], output: &mut [Complex32], height: usize, width: usize) {
    const TILE: usize = 32;
    output
        .par_chunks_mut(height * TILE)
        .enumerate()
        .for_each(|(block, columns)| {
            let first_col = block * TILE;
            let col_count = columns.len() / height;
            for first_row in (0..height).step_by(TILE) {
                let last_row = (first_row + TILE).min(height);
                for col in 0..col_count {
                    for row in first_row..last_row {
                        columns[col * height + row] = input[row * width + first_col + col];
                    }
                }
            }
        });
}

fn fft_rows(data: &mut [Complex32], row_size: usize, fft: &Arc<dyn Fft<f32>>) {
    let scratch_length = fft.get_inplace_scratch_len();
    data.par_chunks_mut(row_size).for_each_init(
        || vec![Complex32::default(); scratch_length],
        |scratch, row| fft.process_with_scratch(row, scratch),
    );
}

struct Plans {
    forward_x: Arc<dyn Fft<f32>>,
    forward_y: Arc<dyn Fft<f32>>,
    inverse_x: Arc<dyn Fft<f32>>,
    inverse_y: Arc<dyn Fft<f32>>,
}

impl Plans {
    fn new(height: usize, width: usize) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        Self {
            forward_x: planner.plan_fft_forward(width),
            forward_y: planner.plan_fft_forward(height),
            inverse_x: planner.plan_fft_inverse(width),
            inverse_y: planner.plan_fft_inverse(height),
        }
    }
}

struct Engine {
    height: usize,
    width: usize,
    crop: Crop,
    plans: Plans,
    spectrum: Vec<Complex32>,
    coefficients: Vec<f32>,
    complex_kernel: Option<Vec<Complex32>>,
    all_propagating: bool,
    work: Vec<Complex32>,
    spatial: Vec<Complex32>,
}

impl Engine {
    fn from_image(
        image: Vec<f32>,
        height: usize,
        width: usize,
        crop: Crop,
        wavelength: f64,
        pitch: f64,
    ) -> Result<Self> {
        let count = size(height, width)?;
        let plans = Plans::new(height, width);
        let mut spatial: Vec<_> = image.into_iter().map(|v| Complex32::new(v, 0.0)).collect();
        let mut spectrum = zeros::<Complex32>(count)?;
        fft_rows(&mut spatial, width, &plans.forward_x);
        transpose(&spatial, &mut spectrum, height, width);
        fft_rows(&mut spectrum, height, &plans.forward_y);
        let coefficients = kernel_coefficients(height, width, wavelength, pitch, true)?;
        let all_propagating = coefficients.iter().all(|c| *c <= 0.0);
        Ok(Self {
            height,
            width,
            crop,
            plans,
            spectrum,
            coefficients,
            complex_kernel: None,
            all_propagating,
            work: zeros(count)?,
            spatial,
        })
    }

    fn from_spectrum(
        spectrum: Vec<Complex32>,
        kernel: Vec<Complex32>,
        height: usize,
        width: usize,
        crop: Crop,
    ) -> Result<Self> {
        validate_crop(crop, height, width)?;
        let count = size(height, width)?;
        let mut transposed_spectrum = zeros(count)?;
        let mut transposed_kernel = zeros(count)?;
        transpose(&spectrum, &mut transposed_spectrum, height, width);
        transpose(&kernel, &mut transposed_kernel, height, width);
        Ok(Self {
            height,
            width,
            crop,
            plans: Plans::new(height, width),
            spectrum: transposed_spectrum,
            coefficients: Vec::new(),
            complex_kernel: Some(transposed_kernel),
            all_propagating: false,
            work: zeros(count)?,
            spatial: zeros(count)?,
        })
    }

    fn propagate(&mut self, depth: f32) {
        if let Some(kernel) = &self.complex_kernel {
            self.work
                .par_iter_mut()
                .zip(self.spectrum.par_iter())
                .zip(kernel.par_iter())
                .for_each(|((out, spectrum), k)| {
                    *out = *spectrum * (*k * depth).exp();
                });
        } else if self.all_propagating {
            self.work
                .par_iter_mut()
                .zip(self.spectrum.par_iter())
                .zip(self.coefficients.par_iter())
                .for_each(|((out, spectrum), coefficient)| {
                    let (sin, cos) = (*coefficient * depth).sin_cos();
                    *out = *spectrum * Complex32::new(cos, sin);
                });
        } else {
            self.work
                .par_iter_mut()
                .zip(self.spectrum.par_iter())
                .zip(self.coefficients.par_iter())
                .for_each(|((out, spectrum), coefficient)| {
                    let transfer = if *coefficient <= 0.0 {
                        let (sin, cos) = (*coefficient * depth).sin_cos();
                        Complex32::new(cos, sin)
                    } else {
                        Complex32::new((*coefficient * depth).exp(), 0.0)
                    };
                    *out = *spectrum * transfer;
                });
        }
        fft_rows(&mut self.work, self.height, &self.plans.inverse_y);
        transpose(&self.work, &mut self.spatial, self.width, self.height);
        fft_rows(&mut self.spatial, self.width, &self.plans.inverse_x);
    }

    fn crop_into(&self, result: &mut [f32]) {
        let (top, bottom, left, right) = self.crop;
        let crop_width = right - left;
        let scale = 1.0 / (self.height * self.width) as f32;
        assert_eq!(result.len(), (bottom - top) * crop_width);
        result
            .par_chunks_mut(crop_width)
            .enumerate()
            .for_each(|(row, out)| {
                for (col, value) in out.iter_mut().enumerate() {
                    let point = self.spatial[(top + row) * self.width + left + col];
                    *value = point.norm() * scale;
                }
            });
    }

    fn refocus(&mut self, depths: &[f32]) -> Result<Vec<f32>> {
        if depths.is_empty() {
            return Err("depth input must contain at least one value".into());
        }
        if depths.iter().any(|v| !v.is_finite()) {
            return Err("depths must be finite".into());
        }
        let (top, bottom, left, right) = self.crop;
        let plane = size(bottom - top, right - left)?;
        let mut output = zeros(
            plane
                .checked_mul(depths.len())
                .ok_or("depth stack is too large")?,
        )?;
        for (depth, out) in depths.iter().zip(output.chunks_mut(plane)) {
            self.propagate(*depth);
            self.crop_into(out);
        }
        Ok(output)
    }

    fn project(&mut self, min: f32, max: f32, steps: usize, batch: usize) -> Result<Vec<f32>> {
        if steps == 0 {
            return Err("steps must be at least 1".into());
        }
        if batch == 0 {
            return Err("batch_size must be at least 1".into());
        }
        if !min.is_finite() || !max.is_finite() {
            return Err("depths must be finite".into());
        }
        let (top, bottom, left, right) = self.crop;
        let pixels = size(bottom - top, right - left)?;
        let mut output = zeros::<f32>(pixels.checked_mul(2).ok_or("projection is too large")?)?;
        output
            .par_chunks_mut(2)
            .for_each(|pixel| pixel[0] = f32::INFINITY);
        let mut values = zeros(pixels)?;
        for index in 0..steps {
            let depth = linspace(min, max, steps, index);
            self.propagate(depth);
            self.crop_into(&mut values);
            output
                .par_chunks_mut(2)
                .zip(values.par_iter())
                .for_each(|(pixel, amplitude)| {
                    if *amplitude < pixel[0] {
                        pixel[0] = *amplitude;
                        pixel[1] = depth;
                    }
                });
        }
        Ok(output)
    }
}

fn validate_crop((top, bottom, left, right): Crop, height: usize, width: usize) -> Result<()> {
    if top >= bottom || left >= right || bottom > height || right > width {
        Err("crop region is outside the image".into())
    } else {
        Ok(())
    }
}

fn linspace(min: f32, max: f32, steps: usize, index: usize) -> f32 {
    if steps == 1 {
        return min;
    }
    let increment = (max - min) / (steps - 1) as f32;
    if index < steps / 2 {
        min + increment * index as f32
    } else {
        max - increment * (steps - index - 1) as f32
    }
}

#[pyclass(module = "holorefocus._rust")]
struct GpuArray {
    output: gpu::GpuOutput,
}

#[pymethods]
impl GpuArray {
    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.output.shape()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        "float32"
    }

    fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.output.synchronize())
            .map_err(PyRuntimeError::new_err)
    }

    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (height, width) = self.output.shape();
        let values = py
            .detach(|| self.output.readback())
            .map_err(PyRuntimeError::new_err)?;
        array2(py, height, width, values)
    }
}

#[pyclass(module = "holorefocus._rust")]
struct RefocusCore {
    pool: ThreadPool,
    engine: Engine,
    gpu: Option<gpu::GpuEngine>,
    raw: Vec<f32>,
    windowed: Vec<f32>,
    original_height: usize,
    original_width: usize,
    padding_factor: f64,
    next_power: bool,
    padding_mode: String,
    padding_value: f32,
}

#[pymethods]
impl RefocusCore {
    #[new]
    #[pyo3(signature = (image, background, wavelength, pixel_pitch, padding_factor=1.0, use_next_power_of_two=true, apodization=Some("hann"), padding_mode="replicate", padding_value=0.0, threads=0))]
    fn new(
        py: Python<'_>,
        image: PyReadonlyArray2<'_, f32>,
        background: Option<PyReadonlyArray2<'_, f32>>,
        wavelength: f64,
        pixel_pitch: f64,
        padding_factor: f64,
        use_next_power_of_two: bool,
        apodization: Option<&str>,
        padding_mode: &str,
        padding_value: f32,
        threads: usize,
    ) -> PyResult<Self> {
        let (h, w, image) = input_f32(image)?;
        let background = background.map(input_f32).transpose()?;
        let pool = pool(threads).map_err(py_error)?;
        let (raw, windowed, engine) = py
            .detach(|| {
                pool.install(|| -> Result<_> {
                    validate_optics(wavelength, pixel_pitch)?;
                    let raw = normalize(image, h, w, background)?;
                    let windowed = apodize(raw.clone(), h, w, apodization)?;
                    let (padded, ph, pw, crop) = padding(
                        &windowed,
                        h,
                        w,
                        padding_factor,
                        use_next_power_of_two,
                        padding_mode,
                        padding_value,
                    )?;
                    let engine = Engine::from_image(padded, ph, pw, crop, wavelength, pixel_pitch)?;
                    Ok((raw, windowed, engine))
                })
            })
            .map_err(py_error)?;
        Ok(Self {
            pool,
            engine,
            gpu: None,
            raw,
            windowed,
            original_height: h,
            original_width: w,
            padding_factor,
            next_power: use_next_power_of_two,
            padding_mode: padding_mode.into(),
            padding_value,
        })
    }

    #[getter]
    fn original_shape(&self) -> (usize, usize) {
        (self.original_height, self.original_width)
    }
    #[getter]
    fn padded_shape(&self) -> (usize, usize) {
        (self.engine.height, self.engine.width)
    }
    #[getter]
    fn crop_region(&self) -> Crop {
        self.engine.crop
    }
    #[getter]
    fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    fn enable_gpu(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.gpu.is_some() {
            return Ok(());
        }
        let engine = py
            .detach(|| {
                gpu::GpuEngine::new(
                    &self.engine.spectrum,
                    &self.engine.coefficients,
                    self.engine.height,
                    self.engine.width,
                    self.engine.crop,
                )
            })
            .map_err(PyRuntimeError::new_err)?;
        self.gpu = Some(engine);
        // GPU refocusing uses device scratch; keep only CPU diagnostics/setup.
        self.engine.work = Vec::new();
        self.engine.spatial = Vec::new();
        Ok(())
    }

    #[getter]
    fn gpu_info(&self) -> Option<(String, String)> {
        self.gpu.as_ref().map(|engine| {
            (
                engine.adapter_name().to_owned(),
                engine.backend().to_owned(),
            )
        })
    }

    #[getter]
    fn gpu_strategy(&self) -> Option<(String, String)> {
        self.gpu.as_ref().map(|engine| engine.strategy())
    }

    fn refocus_gpu(&mut self, py: Python<'_>, depth: f32) -> PyResult<GpuArray> {
        if !depth.is_finite() {
            return Err(PyValueError::new_err("depth must be finite"));
        }
        let engine = self.gpu.as_mut().ok_or_else(|| {
            PyRuntimeError::new_err("select device='gpu' before requesting a GPU result")
        })?;
        let output = py
            .detach(|| engine.refocus(depth))
            .map_err(PyRuntimeError::new_err)?;
        Ok(GpuArray { output })
    }

    fn profile_gpu(&mut self, py: Python<'_>, depth: f32) -> PyResult<Vec<(String, f64)>> {
        let engine = self.gpu.as_mut().ok_or_else(|| {
            PyRuntimeError::new_err("select device='gpu' before profiling GPU stages")
        })?;
        py.detach(|| engine.profile(depth))
            .map_err(PyRuntimeError::new_err)
    }
    #[getter]
    fn raw_hologram<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        array2(
            py,
            self.original_height,
            self.original_width,
            self.raw.clone(),
        )
    }
    #[getter]
    fn windowed_hologram<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        array2(
            py,
            self.original_height,
            self.original_width,
            self.windowed.clone(),
        )
    }
    #[getter]
    fn padded_hologram<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (values, h, w, _) = py
            .detach(|| {
                self.pool.install(|| {
                    padding(
                        &self.windowed,
                        self.original_height,
                        self.original_width,
                        self.padding_factor,
                        self.next_power,
                        &self.padding_mode,
                        self.padding_value,
                    )
                })
            })
            .map_err(py_error)?;
        array2(py, h, w, values)
    }
    #[getter]
    fn spectrum<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<Complex32>>> {
        let values = py
            .detach(|| {
                self.pool.install(|| -> Result<_> {
                    let mut out = zeros(self.engine.spectrum.len())?;
                    transpose(
                        &self.engine.spectrum,
                        &mut out,
                        self.engine.width,
                        self.engine.height,
                    );
                    Ok(out)
                })
            })
            .map_err(py_error)?;
        array2(py, self.engine.height, self.engine.width, values)
    }
    #[getter]
    fn unit_kernel<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<Complex32>>> {
        let values = py
            .detach(|| {
                self.pool.install(|| -> Result<_> {
                    let mut out = zeros::<Complex32>(self.engine.coefficients.len())?;
                    out.par_chunks_mut(self.engine.width)
                        .enumerate()
                        .for_each(|(row, values)| {
                            for (col, value) in values.iter_mut().enumerate() {
                                *value = coefficient_complex(
                                    self.engine.coefficients[col * self.engine.height + row],
                                );
                            }
                        });
                    Ok(out)
                })
            })
            .map_err(py_error)?;
        array2(py, self.engine.height, self.engine.width, values)
    }

    fn refocus<'py>(
        &mut self,
        py: Python<'py>,
        depths: Vec<f32>,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let values = py
            .detach(|| -> Result<Vec<f32>> {
                if let Some(engine) = self.gpu.as_mut() {
                    if depths.is_empty() || depths.iter().any(|value| !value.is_finite()) {
                        return Err(
                            "depths must contain at least one finite value and no nonfinite values"
                                .into(),
                        );
                    }
                    let plane = size(self.original_height, self.original_width)?;
                    let mut values = zeros(
                        plane
                            .checked_mul(depths.len())
                            .ok_or("depth stack is too large")?,
                    )?;
                    for (depth, out) in depths.iter().zip(values.chunks_mut(plane)) {
                        out.copy_from_slice(&engine.refocus(*depth)?.readback()?);
                    }
                    Ok(values)
                } else {
                    self.pool.install(|| self.engine.refocus(&depths))
                }
            })
            .map_err(py_error)?;
        array3(
            py,
            depths.len(),
            self.original_height,
            self.original_width,
            values,
        )
    }

    #[pyo3(signature = (min_depth, max_depth, steps=1000, batch_size=10))]
    fn minimum_amplitude_projection<'py>(
        &mut self,
        py: Python<'py>,
        min_depth: f32,
        max_depth: f32,
        steps: usize,
        batch_size: usize,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let values = py
            .detach(|| {
                if let Some(engine) = self.gpu.as_mut() {
                    if steps == 0
                        || batch_size == 0
                        || !min_depth.is_finite()
                        || !max_depth.is_finite()
                    {
                        return Err(
                            "projection needs finite depths and positive steps/batch_size".into(),
                        );
                    }
                    let pixels = size(self.original_height, self.original_width)?;
                    let mut output =
                        zeros::<f32>(pixels.checked_mul(2).ok_or("projection is too large")?)?;
                    for pixel in output.chunks_mut(2) {
                        pixel[0] = f32::INFINITY;
                    }
                    for index in 0..steps {
                        let depth = linspace(min_depth, max_depth, steps, index);
                        let amplitudes = engine.refocus(depth)?.readback()?;
                        self.pool.install(|| {
                            output
                                .par_chunks_mut(2)
                                .zip(amplitudes.par_iter())
                                .for_each(|(pixel, amplitude)| {
                                    if *amplitude < pixel[0] {
                                        pixel[0] = *amplitude;
                                        pixel[1] = depth;
                                    }
                                });
                        });
                    }
                    Ok(output)
                } else {
                    self.pool
                        .install(|| self.engine.project(min_depth, max_depth, steps, batch_size))
                }
            })
            .map_err(py_error)?;
        array3(py, self.original_height, self.original_width, 2, values)
    }
}

#[pyfunction]
#[pyo3(signature = (image, background=None))]
fn normalize_hologram<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'_, f32>,
    background: Option<PyReadonlyArray2<'_, f32>>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (h, w, values) = input_f32(image)?;
    let background = background.map(input_f32).transpose()?;
    let values = py
        .detach(|| normalize(values, h, w, background))
        .map_err(py_error)?;
    array2(py, h, w, values)
}

#[pyfunction]
fn build_hann_window<'py>(
    py: Python<'py>,
    height: usize,
    width: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let n = size(height, width).map_err(py_error)?;
    let values = py
        .detach(|| -> Result<_> {
            let y = hann(height);
            let x = hann(width);
            let mut out = zeros(n)?;
            out.par_chunks_mut(width)
                .enumerate()
                .for_each(|(row, values)| {
                    for (col, value) in values.iter_mut().enumerate() {
                        *value = y[row] * x[col];
                    }
                });
            Ok(out)
        })
        .map_err(py_error)?;
    array2(py, height, width, values)
}

#[pyfunction]
fn apply_apodization<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'_, f32>,
    apodization: Option<&str>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (h, w, values) = input_f32(image)?;
    let values = py
        .detach(|| apodize(values, h, w, apodization))
        .map_err(py_error)?;
    array2(py, h, w, values)
}

#[pyfunction]
#[pyo3(signature = (image, padding_factor, mode="constant", constant_value=0.0, use_next_power_of_two=true))]
fn pad_hologram<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'_, f32>,
    padding_factor: f64,
    mode: &str,
    constant_value: f32,
    use_next_power_of_two: bool,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Crop)> {
    let (h, w, values) = input_f32(image)?;
    let (out, ph, pw, crop) = py
        .detach(|| {
            padding(
                &values,
                h,
                w,
                padding_factor,
                use_next_power_of_two,
                mode,
                constant_value,
            )
        })
        .map_err(py_error)?;
    Ok((array2(py, ph, pw, out)?, crop))
}

#[pyfunction]
fn build_rayleigh_sommerfeld_kernel<'py>(
    py: Python<'py>,
    height: usize,
    width: usize,
    wavelength: f64,
    pixel_pitch: f64,
) -> PyResult<Bound<'py, PyArray2<Complex32>>> {
    let values = py
        .detach(|| -> Result<_> {
            Ok(
                kernel_coefficients(height, width, wavelength, pixel_pitch, false)?
                    .into_iter()
                    .map(coefficient_complex)
                    .collect(),
            )
        })
        .map_err(py_error)?;
    array2(py, height, width, values)
}

#[pyfunction]
#[pyo3(signature = (spectrum, unit_kernel, depths, threads=0))]
fn refocus_stack<'py>(
    py: Python<'py>,
    spectrum: PyReadonlyArray2<'_, Complex32>,
    unit_kernel: PyReadonlyArray2<'_, Complex32>,
    depths: Vec<f32>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let (h, w, spectrum) = input_complex(spectrum)?;
    let (kh, kw, kernel) = input_complex(unit_kernel)?;
    if (h, w) != (kh, kw) {
        return Err(PyValueError::new_err(
            "spectrum and kernel shapes must match",
        ));
    }
    let values = py
        .detach(|| -> Result<_> {
            pool(threads)?.install(|| {
                Engine::from_spectrum(spectrum, kernel, h, w, (0, h, 0, w))?.refocus(&depths)
            })
        })
        .map_err(py_error)?;
    array3(py, depths.len(), h, w, values)
}

#[pyfunction]
#[pyo3(signature = (spectrum, unit_kernel, crop_region, min_depth, max_depth, steps=1000, batch_size=10, threads=0))]
fn projection_from_spectrum<'py>(
    py: Python<'py>,
    spectrum: PyReadonlyArray2<'_, Complex32>,
    unit_kernel: PyReadonlyArray2<'_, Complex32>,
    crop_region: Crop,
    min_depth: f32,
    max_depth: f32,
    steps: usize,
    batch_size: usize,
    threads: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let (h, w, spectrum) = input_complex(spectrum)?;
    let (kh, kw, kernel) = input_complex(unit_kernel)?;
    if (h, w) != (kh, kw) {
        return Err(PyValueError::new_err(
            "spectrum and kernel shapes must match",
        ));
    }
    validate_crop(crop_region, h, w).map_err(py_error)?;
    let values = py
        .detach(|| -> Result<_> {
            pool(threads)?.install(|| {
                Engine::from_spectrum(spectrum, kernel, h, w, crop_region)?
                    .project(min_depth, max_depth, steps, batch_size)
            })
        })
        .map_err(py_error)?;
    array3(
        py,
        crop_region.1 - crop_region.0,
        crop_region.3 - crop_region.2,
        2,
        values,
    )
}

#[pymodule]
fn _rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<GpuArray>()?;
    module.add_class::<RefocusCore>()?;
    module.add_function(wrap_pyfunction!(normalize_hologram, module)?)?;
    module.add_function(wrap_pyfunction!(build_hann_window, module)?)?;
    module.add_function(wrap_pyfunction!(apply_apodization, module)?)?;
    module.add_function(wrap_pyfunction!(pad_hologram, module)?)?;
    module.add_function(wrap_pyfunction!(build_rayleigh_sommerfeld_kernel, module)?)?;
    module.add_function(wrap_pyfunction!(refocus_stack, module)?)?;
    module.add_function(wrap_pyfunction!(projection_from_spectrum, module)?)?;
    Ok(())
}
