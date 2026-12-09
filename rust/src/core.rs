//! Numerical implementation shared by Python and the stable C ABI.
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

pub(crate) type Result<T> = std::result::Result<T, String>;
pub(crate) type Crop = (usize, usize, usize, usize);

pub(crate) fn size(height: usize, width: usize) -> Result<usize> {
    if height == 0 || width == 0 {
        return Err("image dimensions must be positive".into());
    }
    height
        .checked_mul(width)
        .filter(|n| *n <= isize::MAX as usize / 8)
        .ok_or_else(|| "image dimensions are too large".into())
}

pub(crate) fn zeros<T: Default + Clone>(length: usize) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(length)
        .map_err(|e| format!("unable to allocate array: {e}"))?;
    result.resize(length, T::default());
    Ok(result)
}

pub(crate) fn pool(threads: usize) -> Result<ThreadPool> {
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())
}

pub(crate) fn normalize(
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

pub(crate) fn hann(length: usize) -> Vec<f32> {
    if length == 1 {
        return vec![1.0];
    }
    let increment = (2.0 * std::f64::consts::PI / (length - 1) as f64) as f32;
    (0..length)
        .map(|i| 0.5 - 0.5 * (i as f32 * increment).cos())
        .collect()
}

pub(crate) fn apodize(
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

pub(crate) fn padding(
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

pub(crate) fn frequency(index: usize, length: usize, pitch: f64) -> f32 {
    let signed = if index < (length + 1) / 2 {
        index as isize
    } else {
        index as isize - length as isize
    };
    signed as f32 * (1.0 / (length as f64 * pitch)) as f32
}

pub(crate) fn validate_optics(wavelength: f64, pitch: f64) -> Result<()> {
    if !wavelength.is_finite() || wavelength <= 0.0 || !pitch.is_finite() || pitch <= 0.0 {
        Err("wavelength and pixel_pitch must be finite and positive".into())
    } else {
        Ok(())
    }
}

// Negative coefficients encode imaginary propagating kernels. Positive
// coefficients encode the real evanescent kernel, preserving the Python sign.
pub(crate) fn kernel_coefficients(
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

pub(crate) fn coefficient_complex(coefficient: f32) -> Complex32 {
    if coefficient <= 0.0 {
        Complex32::new(0.0, coefficient)
    } else {
        Complex32::new(coefficient, 0.0)
    }
}

pub(crate) fn transpose(
    input: &[Complex32],
    output: &mut [Complex32],
    height: usize,
    width: usize,
) {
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

pub(crate) fn fft_rows(data: &mut [Complex32], row_size: usize, fft: &Arc<dyn Fft<f32>>) {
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

pub(crate) struct Engine {
    pub(crate) height: usize,
    pub(crate) width: usize,
    pub(crate) crop: Crop,
    plans: Plans,
    pub(crate) spectrum: Vec<Complex32>,
    pub(crate) coefficients: Vec<f32>,
    complex_kernel: Option<Vec<Complex32>>,
    all_propagating: bool,
    pub(crate) work: Vec<Complex32>,
    pub(crate) spatial: Vec<Complex32>,
}

impl Engine {
    pub(crate) fn from_image(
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

    pub(crate) fn from_spectrum(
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

    pub(crate) fn refocus(&mut self, depths: &[f32]) -> Result<Vec<f32>> {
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

    pub(crate) fn project(
        &mut self,
        min: f32,
        max: f32,
        steps: usize,
        batch: usize,
    ) -> Result<Vec<f32>> {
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

pub(crate) fn validate_crop(
    (top, bottom, left, right): Crop,
    height: usize,
    width: usize,
) -> Result<()> {
    if top >= bottom || left >= right || bottom > height || right > width {
        Err("crop region is outside the image".into())
    } else {
        Ok(())
    }
}

pub(crate) fn linspace(min: f32, max: f32, steps: usize, index: usize) -> f32 {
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

/// Identical normalization, apodization, padding and FFT preparation for every binding.
pub(crate) fn prepare(
    image: Vec<f32>,
    height: usize,
    width: usize,
    background: Option<(usize, usize, Vec<f32>)>,
    wavelength: f64,
    pixel_pitch: f64,
    padding_factor: f64,
    next_power: bool,
    apodization: Option<&str>,
    padding_mode: &str,
    padding_value: f32,
) -> Result<(Vec<f32>, Vec<f32>, Engine)> {
    validate_optics(wavelength, pixel_pitch)?;
    let raw = normalize(image, height, width, background)?;
    let windowed = apodize(raw.clone(), height, width, apodization)?;
    let (padded, ph, pw, crop) = padding(
        &windowed,
        height,
        width,
        padding_factor,
        next_power,
        padding_mode,
        padding_value,
    )?;
    let engine = Engine::from_image(padded, ph, pw, crop, wavelength, pixel_pitch)?;
    Ok((raw, windowed, engine))
}
