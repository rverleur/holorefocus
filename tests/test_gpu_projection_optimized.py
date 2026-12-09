"""Device-side projection must preserve the previous streaming reduction."""

import os

import numpy as np
import pytest

from holorefocus import Hologram


def _engine(image, *, device="gpu", **options):
    return Hologram(
        image=image, wavelength=532e-9, pixel_pitch=options.pop("pixel_pitch", 1.07e-6),
        device=device, threads=2, padding_factor=options.pop("padding_factor", 0.25),
        **options,
    )


@pytest.fixture(scope="module")
def available_gpu():
    try:
        engine = _engine(np.ones((4, 4), dtype=np.float32))
        engine.refocus_gpu(0.0).synchronize()
    except RuntimeError as error:
        if os.environ.get("HOLOREFOCUS_TEST_GPU") == "1":
            pytest.fail(f"GPU required: {error}")
        pytest.skip(f"GPU unavailable: {error}")


def _assert_projection(actual, expected, *, exact_amplitude=False):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.float32
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual[..., 1], expected[..., 1])
    if exact_amplitude:
        np.testing.assert_array_equal(actual[..., 0], expected[..., 0])
    else:
        np.testing.assert_allclose(actual[..., 0], expected[..., 0], rtol=1e-4, atol=2e-5)
        difference = actual[..., 0].astype(np.float64) - expected[..., 0]
        relative = np.linalg.norm(difference) / max(
            np.linalg.norm(expected[..., 0].astype(np.float64)), np.finfo(float).tiny,
        )
        assert relative < 1e-5


@pytest.mark.parametrize("minimum,maximum,steps,batch", [
    (0.001, 0.05, 7, 1),
    (0.015, 0.005, 6, 3),
    (-0.015, -0.005, 5, 2),
    (-0.004, 0.006, 5, 8),
    (0.007, 0.007, 4, 3),
])
def test_projection_matches_old_gpu_reduction_and_cpu(
    available_gpu, monkeypatch, minimum, maximum, steps, batch,
):
    image = np.random.default_rng(31).random((11, 17), dtype=np.float32)
    monkeypatch.setenv("HOLOREFOCUS_GPU_PROJECTION", "readback")
    old = _engine(image)
    expected = old.minimum_amplitude_projection(minimum, maximum, steps=steps, batch_size=batch)
    monkeypatch.setenv("HOLOREFOCUS_GPU_PROJECTION", "device")
    new = _engine(image)
    actual = new.minimum_amplitude_projection(minimum, maximum, steps=steps, batch_size=batch)
    _assert_projection(actual, expected, exact_amplitude=True)
    cpu = _engine(image, device="cpu")
    _assert_projection(actual, cpu.minimum_amplitude_projection(
        minimum, maximum, steps=steps, batch_size=batch,
    ))


@pytest.mark.parametrize("minimum,maximum", [(0.001, 0.05), (0.015, -0.015)])
def test_first_depth_wins_every_zero_amplitude_tie(available_gpu, monkeypatch, minimum, maximum):
    monkeypatch.setenv("HOLOREFOCUS_GPU_PROJECTION", "device")
    engine = _engine(np.zeros((7, 13), dtype=np.float32))
    result = engine.minimum_amplitude_projection(minimum, maximum, steps=9, batch_size=2)
    np.testing.assert_array_equal(result[..., 0], np.zeros((7, 13), dtype=np.float32))
    np.testing.assert_array_equal(result[..., 1], np.full((7, 13), minimum, dtype=np.float32))


def test_single_depth_uses_minimum_and_ignores_maximum(available_gpu, monkeypatch):
    monkeypatch.setenv("HOLOREFOCUS_GPU_PROJECTION", "device")
    image = np.random.default_rng(32).random((8, 16), dtype=np.float32)
    engine = _engine(image, padding_factor=0.0)
    result = engine.minimum_amplitude_projection(-0.007, 0.05, steps=1, batch_size=3)
    np.testing.assert_array_equal(result[..., 0], engine.refocus(-0.007))
    np.testing.assert_array_equal(result[..., 1], np.full(image.shape, -0.007, dtype=np.float32))


def test_projection_reuse_and_queued_refocus_keep_independent_outputs(available_gpu, monkeypatch):
    monkeypatch.setenv("HOLOREFOCUS_GPU_PROJECTION", "device")
    image = np.random.default_rng(33).random((9, 15), dtype=np.float32)
    engine = _engine(image)
    resident = engine.refocus_gpu(0.005)
    resident_expected = resident.to_numpy()
    first = engine.minimum_amplitude_projection(0.005, 0.015, steps=4, batch_size=1)
    snapshot = first.copy()
    second = engine.minimum_amplitude_projection(-0.015, -0.005, steps=4, batch_size=3)
    np.testing.assert_array_equal(first, snapshot)
    np.testing.assert_array_equal(resident.to_numpy(), resident_expected)
    assert np.all(second[..., 1] < 0)
    second.fill(-100)
    again = engine.minimum_amplitude_projection(0.005, 0.015, steps=4, batch_size=1)
    np.testing.assert_array_equal(again, snapshot)


def test_projection_evanescent_kernel_matches_cpu(available_gpu, monkeypatch):
    monkeypatch.setenv("HOLOREFOCUS_GPU_PROJECTION", "device")
    image = np.random.default_rng(34).random((8, 8), dtype=np.float32)
    options = dict(pixel_pitch=100e-9, padding_factor=0.0, apodization=None)
    actual = _engine(image, **options).minimum_amplitude_projection(-1e-8, 2e-8, steps=3)
    expected = _engine(image, device="cpu", **options).minimum_amplitude_projection(-1e-8, 2e-8, steps=3)
    _assert_projection(actual, expected)


def test_projection_rejects_invalid_parameters_and_recovers(available_gpu, monkeypatch):
    monkeypatch.setenv("HOLOREFOCUS_GPU_PROJECTION", "device")
    engine = _engine(np.ones((4, 8), dtype=np.float32), apodization=None)
    for options in (dict(steps=0), dict(batch_size=0)):
        with pytest.raises(ValueError):
            engine.minimum_amplitude_projection(0.005, 0.015, **options)
    for minimum, maximum in ((np.nan, 0.015), (0.005, np.inf)):
        with pytest.raises((ValueError, RuntimeError)):
            engine.minimum_amplitude_projection(minimum, maximum, steps=2)
    assert np.isfinite(engine.minimum_amplitude_projection(0.005, 0.015, steps=2)).all()
