"""Regression coverage for GPU FFT fusion and exact spatial-row pruning."""

from __future__ import annotations

import os

import numpy as np
import pytest

from holorefocus import Hologram


@pytest.fixture(scope="session")
def optimization_gpu_available():
    try:
        probe = Hologram(
            image=np.ones((4, 4), dtype=np.float32),
            wavelength=532e-9,
            pixel_pitch=1.07e-6,
            padding_factor=0.0,
            device="gpu",
            threads=2,
        )
        probe.refocus_gpu(0.0).synchronize()
    except RuntimeError as error:
        if os.environ.get("HOLOREFOCUS_TEST_GPU") == "1":
            pytest.fail(f"A native GPU is required for this test run: {error}")
        pytest.skip(f"Native GPU unavailable: {error}")


def _pair(image, *, padding_factor, apodization="hann"):
    options = dict(
        image=image,
        wavelength=532e-9,
        pixel_pitch=1.07e-6,
        padding_factor=padding_factor,
        apodization=apodization,
        padding_mode="replicate",
        threads=2,
    )
    return Hologram(device="gpu", **options), Hologram(device="cpu", **options)


def _assert_close(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.float32
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-5)
    difference = actual.astype(np.float64) - expected
    rmse = np.sqrt(np.mean(difference * difference))
    reference_rms = np.sqrt(np.mean(expected.astype(np.float64) ** 2))
    normalized_rmse = float(rmse / max(reference_rms, np.finfo(np.float32).tiny))
    assert normalized_rmse <= 1e-5, normalized_rmse


MODES = [("global", "full"), ("global", "pruned"), ("fused", "full"), ("fused", "pruned")]


@pytest.mark.parametrize("fft_mode,crop_mode", MODES)
def test_gpu_optimization_modes_preserve_asymmetric_crop(
    optimization_gpu_available, monkeypatch, fft_mode, crop_mode
):
    monkeypatch.setenv("HOLOREFOCUS_GPU_FFT", fft_mode)
    monkeypatch.setenv("HOLOREFOCUS_GPU_CROP", crop_mode)
    image = np.random.default_rng(901).random((11, 17), dtype=np.float32)
    gpu, cpu = _pair(image, padding_factor=0.5)
    assert gpu.padded_shape == cpu.padded_shape == (32, 64)
    assert (gpu.crop_region.top, gpu.crop_region.left) == (5, 8)
    for depth in (0.0, 0.005, -0.015):
        resident = gpu.refocus_gpu(depth)
        resident.synchronize()
        _assert_close(resident.to_numpy(), cpu.refocus(depth))


@pytest.mark.parametrize("fft_mode,crop_mode", MODES)
def test_gpu_optimization_modes_preserve_impulses_at_crop_boundaries(
    optimization_gpu_available, monkeypatch, fft_mode, crop_mode
):
    monkeypatch.setenv("HOLOREFOCUS_GPU_FFT", fft_mode)
    monkeypatch.setenv("HOLOREFOCUS_GPU_CROP", crop_mode)
    image = np.zeros((11, 17), dtype=np.float32)
    image[0, 0] = 1.0
    image[0, -1] = 0.5
    image[-1, 0] = 0.25
    image[-1, -1] = 0.75
    image[5, 8] = 0.375
    gpu, cpu = _pair(image, padding_factor=0.5, apodization=None)
    depths = [0.0, -0.005, 0.015]
    _assert_close(gpu.refocus(depths), cpu.refocus(depths))


@pytest.mark.parametrize("shape", [(32, 2048), (2048, 32), (16, 16384)])
def test_fused_fft_two_pass_factorization_matches_cpu(
    optimization_gpu_available, monkeypatch, shape
):
    monkeypatch.setenv("HOLOREFOCUS_GPU_FFT", "fused")
    monkeypatch.setenv("HOLOREFOCUS_GPU_CROP", "pruned")
    image = np.random.default_rng(1229).random(shape, dtype=np.float32)
    gpu, cpu = _pair(image, padding_factor=0.0, apodization=None)
    assert gpu.padded_shape == cpu.padded_shape == shape
    for depth in (0.0, 0.005, -0.015):
        _assert_close(gpu.refocus(depth), cpu.refocus(depth))
