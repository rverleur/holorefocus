"""Public fusion integration on CPU; compilation is always replaced by its graph."""

import math

import numpy as np
import pytest
import torch

from holorefocus import DimensionlessHologram, Hologram
from holorefocus import propagation as propagation_module
from holorefocus import propagation_product as product_module


@pytest.fixture
def compiler_graph(monkeypatch):
    calls = []

    def compile_without_codegen(function, **options):
        calls.append(function)
        return function

    monkeypatch.setattr(torch, "compile", compile_without_codegen)
    monkeypatch.setattr(product_module, "_CACHE", {})
    monkeypatch.setattr(product_module, "_AUTO_DISABLED_DEVICES", {})
    monkeypatch.setattr(product_module, "_AUTO_WARNING_EMITTED", False)
    monkeypatch.setattr(product_module, "_CAPACITY_FAILURE", None)
    return calls


def image(shape=(9, 11)):
    return np.random.default_rng(518).uniform(0.1, 1.0, shape).astype(np.float32)


def dimensional(values, fusion, **options):
    arguments = dict(
        wavelength=0.5,
        pixel_pitch=1.0,
        padding_factor=0.25,
        fft_size="exact",
        apodization=None,
        device="cpu",
        fusion=fusion,
    )
    arguments.update(options)
    return Hologram(values, **arguments)


@pytest.mark.parametrize("depths", [0.1, [0.0, -0.1, 0.3]])
def test_public_compiled_refocus_matches_eager_and_is_lazy(depths, compiler_graph):
    eager = dimensional(image(), "eager")
    fused = dimensional(image(), "compiled")
    assert compiler_graph == []
    expected = eager.refocus(depths)
    actual = fused.refocus(depths)
    assert len(compiler_graph) == 1
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(
        fused.refocus(depths, output="numpy"), expected.numpy(), rtol=2e-5, atol=2e-6
    )
    assert len(compiler_graph) == 1


@pytest.mark.parametrize("policy", ["auto", "eager", "compiled"])
def test_projection_forwards_policy_and_guard_for_all_batches(
    policy, compiler_graph, monkeypatch
):
    eager = dimensional(image(), "eager")
    expected = eager.minimum_amplitude_projection(0.05, 0.3, steps=5, batch_size=2)
    engine = dimensional(image(), policy)
    original = propagation_module.propagation_product
    calls = []

    def observed_product(spectrum, coefficient, phases, *, method, pure_phase):
        calls.append((method, pure_phase, phases.numel()))
        return original(
            spectrum, coefficient, phases, method=method, pure_phase=pure_phase
        )

    monkeypatch.setattr(propagation_module, "propagation_product", observed_product)
    actual = engine.minimum_amplitude_projection(0.05, 0.3, steps=5, batch_size=2)
    assert calls == [(policy, True, 2), (policy, True, 2), (policy, True, 1)]
    torch.testing.assert_close(actual[..., 0], expected[..., 0], rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual[..., 1], expected[..., 1], rtol=0, atol=0)
    assert len(compiler_graph) == (2 if policy == "compiled" else 0)


def test_new_frame_preserves_fusion_and_reuses_optics_and_compilation(
    compiler_graph, monkeypatch
):
    original = dimensional(image(), "compiled")
    before = original.refocus(0.1).clone()

    def unexpected_optics(*args, **kwargs):
        raise AssertionError(
            "new_frame must retain its existing optics and fusion guard"
        )

    monkeypatch.setattr(
        "holorefocus.core.build_rayleigh_sommerfeld_kernel", unexpected_optics
    )
    monkeypatch.setattr("holorefocus.core.can_use_pure_phase", unexpected_optics)
    new = original.new_frame(image() * 0.5)
    assert new.core.fusion == original.core.fusion == "compiled"
    assert new.core._pure_phase is original.core._pure_phase is True
    assert new.core.unit_kernel is original.core.unit_kernel
    assert new.core.spectrum is not original.core.spectrum
    torch.testing.assert_close(new.refocus(0.1), before * 0.5, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(original.refocus(0.1), before, rtol=0, atol=0)
    assert len(compiler_graph) == 1


@pytest.mark.parametrize(
    "ratio", [3.0, math.sqrt(2) * (1 - 4 * torch.finfo(torch.float32).eps)]
)
def test_unsafe_band_keeps_generic_complex_product(ratio, compiler_graph, monkeypatch):
    options = dict(
        wavelength_per_pixel=ratio,
        padding_factor=0.0,
        fft_size="exact",
        apodization=None,
        device="cpu",
    )
    eager = DimensionlessHologram(image((8, 6)), fusion="eager", **options)
    fused = DimensionlessHologram(image((8, 6)), fusion="compiled", **options)
    assert fused._pure_phase is False
    if ratio == 3.0:
        assert torch.count_nonzero(fused.unit_kernel.real).item() > 0
    calls = []
    original = propagation_module.propagation_product

    def observed_product(spectrum, coefficient, phases, *, method, pure_phase):
        calls.append((method, pure_phase))
        return original(
            spectrum, coefficient, phases, method=method, pure_phase=pure_phase
        )

    monkeypatch.setattr(propagation_module, "propagation_product", observed_product)
    expected = eager.refocus([-0.2, 0.0, 0.2])
    actual = fused.refocus([-0.2, 0.0, 0.2])
    assert calls == [("eager", False), ("compiled", False)]
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("next_power,expected_guard", [(False, True), (True, False)])
def test_guard_uses_padded_frequency_grid(next_power, expected_guard, compiler_graph):
    core = DimensionlessHologram(
        image((3, 5)),
        wavelength_per_pixel=1.5,
        padding_factor=0.0,
        fft_size="power2" if next_power else "exact",
        apodization=None,
        device="cpu",
        fusion="auto",
    )
    assert core.padded_shape == ((4, 8) if next_power else (3, 5))
    assert core._pure_phase is expected_guard
    assert (
        bool(torch.count_nonzero(core.unit_kernel.real).item() == 0) is expected_guard
    )
    core.refocus(0.1)
    assert compiler_graph == []  # Automatic CPU operation remains eager.


def test_explicit_fusion_preserves_public_input_gradients(compiler_graph):
    first = torch.from_numpy(image()).requires_grad_()
    second = first.detach().clone().requires_grad_()
    eager = dimensional(first, "eager")
    fused = dimensional(second, "compiled")
    expected = eager.refocus(0.1)
    actual = fused.refocus(0.1)
    (expected_gradient,) = torch.autograd.grad(expected.square().mean(), first)
    (actual_gradient,) = torch.autograd.grad(actual.square().mean(), second)
    assert compiler_graph == []
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)


@pytest.mark.parametrize("policy", [None, "compiled_pack", "unsupported"])
@pytest.mark.parametrize("interface", ["dimensional", "dimensionless"])
def test_invalid_constructor_fusion_is_rejected(interface, policy, compiler_graph):
    with pytest.raises(ValueError, match="fusion"):
        if interface == "dimensional":
            dimensional(image(), policy)
        else:
            DimensionlessHologram(
                image(), wavelength_per_pixel=0.5, device="cpu", fusion=policy
            )
    assert compiler_graph == []
