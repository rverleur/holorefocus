//! Thin PyO3/NumPy adaptation of the shared numerical core.
use crate::core::*;
use crate::gpu;
use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use rayon::ThreadPool;
use rustfft::num_complex::Complex32;

fn py_error(message: String) -> PyErr {
    PyValueError::new_err(message)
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
                    prepare(
                        image,
                        h,
                        w,
                        background,
                        wavelength,
                        pixel_pitch,
                        padding_factor,
                        use_next_power_of_two,
                        apodization,
                        padding_mode,
                        padding_value,
                    )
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
                        engine.refocus(*depth)?.readback_into(out)?;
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
                    match std::env::var("HOLOREFOCUS_GPU_PROJECTION").as_deref() {
                        Ok("readback") => {}
                        Ok("device") | Err(_) => {
                            return engine.project(min_depth, max_depth, steps)
                        }
                        Ok(_) => {
                            return Err(
                                "HOLOREFOCUS_GPU_PROJECTION must be 'device' or 'readback'".into()
                            )
                        }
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
