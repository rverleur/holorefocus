"""Numerical checks for axis ordering, fused propagation, and staging reuse."""

import concurrent.futures
import os

import numpy as np
import pytest

from holorefocus import Hologram


@pytest.fixture(scope="module")
def gpu_required():
    try:
        Hologram(np.ones((2, 2), dtype=np.float32), 532e-9, 1.07e-6, device="gpu").refocus_gpu(0).synchronize()
    except RuntimeError as error:
        if os.environ.get("HOLOREFOCUS_TEST_GPU") == "1":
            pytest.fail(str(error))
        pytest.skip(str(error))


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("transfer", ["separate", "fused"])
@pytest.mark.parametrize("local", [256, 512, 1024])
def test_axis_transfer_factorizations(gpu_required, monkeypatch, axis, transfer, local):
    monkeypatch.setenv("HOLOREFOCUS_GPU_AXIS", axis)
    monkeypatch.setenv("HOLOREFOCUS_GPU_TRANSFER", transfer)
    monkeypatch.setenv("HOLOREFOCUS_GPU_LOCAL", str(local))
    # Exercise register factors up to64 on the FIRST axis, where phase fusion lives.
    shape = (17, 16384) if axis == "x" else (16384, 17)
    image = np.random.default_rng(416).random(shape, dtype=np.float32)
    options = dict(image=image, wavelength=532e-9, pixel_pitch=1.07e-6, padding_factor=0, threads=2)
    actual = Hologram(**options, device="gpu")
    expected = Hologram(**options)
    for depth in (0.0, 0.01, -0.015):
        np.testing.assert_allclose(actual.refocus(depth), expected.refocus(depth), rtol=1e-4, atol=2e-5)


@pytest.mark.parametrize("axis", ["x", "y", "auto"])
@pytest.mark.parametrize("fft,crop", [("fused", "pruned"), ("global", "pruned"), ("fused", "full")])
def test_asymmetric_crop_and_fallback(gpu_required, monkeypatch, axis, fft, crop):
    monkeypatch.setenv("HOLOREFOCUS_GPU_AXIS", axis)
    monkeypatch.setenv("HOLOREFOCUS_GPU_TRANSFER", "fused")
    monkeypatch.setenv("HOLOREFOCUS_GPU_FFT", fft)
    monkeypatch.setenv("HOLOREFOCUS_GPU_CROP", crop)
    image = np.zeros((11, 19), dtype=np.float32)
    image[0, 0], image[0, -1], image[-1, 0], image[-1, -1] = 1, .5, .25, .75
    options = dict(image=image, wavelength=532e-9, pixel_pitch=1.07e-6, padding_factor=.5, apodization=None, threads=2)
    actual = Hologram(**options, device="gpu")
    expected = Hologram(**options)
    np.testing.assert_allclose(actual.refocus([-.01, 0, .015]), expected.refocus([-.01, 0, .015]), rtol=1e-4, atol=2e-5)


@pytest.mark.parametrize("mode", ["reuse", "fresh"])
def test_readback_pool_preserves_queued_outputs_and_concurrent_readers(gpu_required, monkeypatch, mode):
    monkeypatch.setenv("HOLOREFOCUS_GPU_READBACK", mode)
    image = np.random.default_rng(71).random((19, 23), dtype=np.float32)
    engine = Hologram(image, 532e-9, 1.07e-6, device="gpu", threads=2)
    outputs = [engine.refocus_gpu(depth) for depth in (.005, .01, .015)]
    expected = [output.to_numpy() for output in outputs]
    del engine
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        for _ in range(3):
            actual = list(executor.map(lambda output: output.to_numpy(), outputs))
            for value, reference in zip(actual, expected):
                np.testing.assert_array_equal(value, reference)


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("shape,pitch,depth", [((7, 11), 100e-9, 2e-8), ((1, 16), 1.07e-6, .01), ((16, 1), 1.07e-6, .01), ((1, 1), 1.07e-6, .01)])
def test_fused_transfer_evanescent_and_singleton_axes(gpu_required, monkeypatch, axis, shape, pitch, depth):
    monkeypatch.setenv("HOLOREFOCUS_GPU_AXIS", axis)
    monkeypatch.setenv("HOLOREFOCUS_GPU_TRANSFER", "fused")
    image = np.random.default_rng(82).random(shape, dtype=np.float32)
    options = dict(image=image, wavelength=532e-9, pixel_pitch=pitch, padding_factor=0, apodization=None, threads=2)
    actual = Hologram(**options, device="gpu")
    expected = Hologram(**options)
    np.testing.assert_allclose(actual.refocus([-depth, 0, depth]), expected.refocus([-depth, 0, depth]), rtol=1e-4, atol=2e-5)
