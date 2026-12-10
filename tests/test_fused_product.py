"""Production fusion selection, failure behavior, gradients and opt-in compiler checks."""

import math
import os
import warnings
from types import SimpleNamespace

import pytest
import torch

from holorefocus import propagation_product as product_module
from holorefocus.propagation_product import (
    compilation_diagnostics,
    effective_method,
    propagation_product,
)


def inputs(shape=(3, 5)):
    generator = torch.Generator().manual_seed(417)
    spectrum = torch.randn(shape, generator=generator, dtype=torch.complex64)
    radicand = torch.linspace(-0.5, 1.0, spectrum.numel()).reshape(shape)
    coefficient = -1j * torch.sqrt(radicand.to(torch.complex64))
    phases = torch.tensor([-3.0, 0.0, 2.0], dtype=torch.float32)
    return spectrum, coefficient, phases


@pytest.fixture
def fresh_cache(monkeypatch):
    monkeypatch.setattr(product_module, "_CACHE", {})
    monkeypatch.setattr(product_module, "_AUTO_DISABLED_DEVICES", {})
    monkeypatch.setattr(product_module, "_AUTO_WARNING_EMITTED", False)
    monkeypatch.setattr(product_module, "_CAPACITY_FAILURE", None)


@pytest.mark.parametrize("view", ["contiguous", "transpose", "conjugate", "strided"])
def test_compiled_graph_algebra_without_running_compiler(
    view, monkeypatch, fresh_cache
):
    monkeypatch.setattr(torch, "compile", lambda function, **options: function)
    spectrum, coefficient, phases = inputs()
    if view == "transpose":
        spectrum, coefficient = spectrum.T, coefficient.T
    elif view == "conjugate":
        spectrum, coefficient = spectrum.conj(), coefficient.conj()
    elif view == "strided":
        spectrum, coefficient, phases = (
            spectrum[:, ::2],
            coefficient[:, ::2],
            phases[::2],
        )
    values = (spectrum, coefficient, phases)
    before = [value.clone() for value in values]
    expected = propagation_product(*values, method="eager")
    actual = propagation_product(*values, method="compiled")
    assert actual.dtype == torch.complex64 and actual.shape == (
        phases.numel(),
        *spectrum.shape,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    for value, original in zip(values, before):
        torch.testing.assert_close(value, original, rtol=0, atol=0)


def test_auto_selection_is_limited_to_measured_mps_band(monkeypatch):
    monkeypatch.setattr(product_module, "_tracks_gradients", lambda values: False)
    for device, bins, pure, expected in (
        ("cpu", 2048**2, True, "eager"),
        ("cuda", 2048**2, True, "eager"),
        ("mps", 2048**2 - 1, True, "eager"),
        ("mps", 2048**2, False, "eager"),
        ("mps", 2048**2, True, "compiled"),
    ):
        spectrum = SimpleNamespace(device=torch.device(device), numel=lambda: bins)
        assert (
            effective_method(spectrum, None, None, "auto", pure_phase=pure) == expected
        )


@pytest.mark.parametrize("method", ["auto", "compiled"])
def test_reverse_gradients_always_use_general_eager_formula(method, monkeypatch):
    monkeypatch.setattr(
        torch, "compile", lambda *args, **kwargs: pytest.fail("Unexpected compilation")
    )
    expected_inputs = [value.requires_grad_() for value in inputs()]
    actual_inputs = [
        value.detach().clone().requires_grad_() for value in expected_inputs
    ]
    expected = propagation_product(*expected_inputs, method="eager")
    actual = propagation_product(*actual_inputs, method=method, pure_phase=True)
    expected_gradients = torch.autograd.grad(
        expected.abs().square().mean(), expected_inputs
    )
    actual_gradients = torch.autograd.grad(actual.abs().square().mean(), actual_inputs)
    for received, reference in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(received, reference, rtol=0, atol=0)


def test_forward_ad_uses_eager_even_inside_no_grad(monkeypatch):
    monkeypatch.setattr(
        torch, "compile", lambda *args, **kwargs: pytest.fail("Unexpected compilation")
    )
    spectrum, coefficient, phases = inputs()
    with torch.autograd.forward_ad.dual_level(), torch.no_grad():
        dual = torch.autograd.forward_ad.make_dual(
            coefficient, torch.ones_like(coefficient)
        )
        expected = propagation_product(spectrum, dual, phases, method="eager")
        actual = propagation_product(
            spectrum, dual, phases, method="compiled", pure_phase=True
        )
        expected = torch.autograd.forward_ad.unpack_dual(expected)
        actual = torch.autograd.forward_ad.unpack_dual(actual)
        torch.testing.assert_close(actual.primal, expected.primal, rtol=0, atol=0)
        torch.testing.assert_close(actual.tangent, expected.tangent, rtol=0, atol=0)


def test_no_grad_allows_explicit_compilation():
    values = inputs()
    values[0].requires_grad_()
    assert effective_method(*values, "compiled") == "eager"
    with torch.no_grad():
        assert effective_method(*values, "compiled") == "compiled"


def test_layouts_get_distinct_code_objects_and_reuse_cached_function(
    monkeypatch, fresh_cache
):
    functions = []

    def fake_compile(function, **options):
        assert options == {"fullgraph": True, "dynamic": False}
        functions.append(function)
        return function

    monkeypatch.setattr(torch, "compile", fake_compile)
    for height in range(1, 13):
        values = inputs((height, 5))
        propagation_product(*values, method="compiled")
        propagation_product(*values, method="compiled")
    assert len(functions) == 12
    assert len({id(function.__code__) for function in functions}) == 12
    assert len({function.__code__.co_name for function in functions}) == 12
    assert compilation_diagnostics()["ready_layouts"] == 12


def test_auto_failure_warns_once_records_reason_and_does_not_retry(
    monkeypatch, fresh_cache
):
    calls = []

    def failing_compile(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("test backend unavailable")

    monkeypatch.setattr(torch, "compile", failing_compile)
    original_selector = product_module.effective_method

    def simulated_mps_selector(
        spectrum, coefficient, phases, method="auto", *, pure_phase=False
    ):
        if (
            method == "auto"
            and str(spectrum.device) not in product_module._AUTO_DISABLED_DEVICES
        ):
            return "compiled"
        return original_selector(
            spectrum, coefficient, phases, method, pure_phase=pure_phase
        )

    monkeypatch.setattr(product_module, "effective_method", simulated_mps_selector)
    values = inputs()
    with warnings.catch_warnings(record=True) as received:
        warnings.simplefilter("always")
        first = propagation_product(*values, method="auto")
        second = propagation_product(*values, method="auto")
        propagation_product(*inputs((4, 5)), method="auto")
    assert len(received) == 1 and len(calls) == 1
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert (
        "test backend unavailable" in compilation_diagnostics()["failures"][0]["reason"]
    )
    with pytest.raises(RuntimeError, match="test backend unavailable"):
        propagation_product(*values, method="compiled")


def test_cache_capacity_does_not_evict_and_recompile(monkeypatch, fresh_cache):
    monkeypatch.setattr(product_module, "_MAX_COMPILED_LAYOUTS", 1)
    monkeypatch.setattr(torch, "compile", lambda function, **kwargs: function)
    values = inputs()
    propagation_product(*values, method="compiled")
    with pytest.raises(RuntimeError, match="cache reached"):
        propagation_product(*inputs((4, 5)), method="compiled")
    propagation_product(*values, method="compiled")
    assert compilation_diagnostics()["ready_layouts"] == 1


@pytest.mark.parametrize(
    "problem",
    [
        "method",
        "old_alias",
        "shape",
        "phase_rank",
        "phase_dtype",
        "complex_dtype",
        "pure_phase",
    ],
)
def test_invalid_prepared_inputs_rejected(problem):
    spectrum, coefficient, phases = inputs()
    method, pure = "eager", False
    if problem in {"method", "old_alias"}:
        method = "missing" if problem == "method" else "compiled_pack"
    elif problem == "shape":
        coefficient = coefficient[:1]
    elif problem == "phase_rank":
        phases = phases[:, None]
    elif problem == "phase_dtype":
        phases = phases.double()
    elif problem == "complex_dtype":
        spectrum = spectrum.to(torch.complex128)
    else:
        pure = 1
    with pytest.raises(ValueError):
        propagation_product(
            spectrum, coefficient, phases, method=method, pure_phase=pure
        )


@pytest.mark.skipif(
    os.environ.get("HOLOREFOCUS_TEST_COMPILE") != "1",
    reason="Set HOLOREFOCUS_TEST_COMPILE=1 for explicit compiler validation",
)
@pytest.mark.parametrize("pure_phase", [False, True])
def test_compiled_product_matches_eager_on_requested_device(pure_phase):
    device = os.environ.get("HOLOREFOCUS_COMPILE_DEVICE", "cpu")
    values = [value.to(device) for value in inputs()]
    if pure_phase:
        values[1] = torch.complex(torch.zeros_like(values[1].real), values[1].imag)
    expected = propagation_product(*values, method="eager")
    actual = propagation_product(*values, method="compiled", pure_phase=pure_phase)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.skipif(
    os.environ.get("HOLOREFOCUS_TEST_COMPILE_GRIDS") != "1",
    reason="Set HOLOREFOCUS_TEST_COMPILE_GRIDS=1 to compile more than eight distinct grids",
)
def test_actual_compilation_exceeds_eight_grids_without_shared_limit(fresh_cache):
    device = os.environ.get("HOLOREFOCUS_COMPILE_DEVICE", "cpu")
    for height in range(1, 13):
        values = [value.to(device) for value in inputs((height, 5))]
        expected = propagation_product(*values, method="eager")
        actual = propagation_product(*values, method="compiled")
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    assert compilation_diagnostics()["ready_layouts"] == 12


def test_phase_slices_reuse_one_cached_function(monkeypatch, fresh_cache):
    functions = []

    def fake_compile(function, **options):
        functions.append(function)
        return function

    monkeypatch.setattr(torch, "compile", fake_compile)
    spectrum, coefficient, _ = inputs()
    phases = torch.linspace(-3, 3, 12)
    for start in range(12):
        current = phases[start : start + 1]
        actual = propagation_product(spectrum, coefficient, current, method="compiled")
        expected = propagation_product(spectrum, coefficient, current, method="eager")
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    assert len(functions) == 1


@pytest.mark.skipif(
    os.environ.get("HOLOREFOCUS_TEST_COMPILE_GRIDS") != "1",
    reason="Set HOLOREFOCUS_TEST_COMPILE_GRIDS=1 for sliced-phase compiler reuse validation",
)
def test_actual_compiler_reuses_projection_phase_slices(fresh_cache):
    device = os.environ.get("HOLOREFOCUS_COMPILE_DEVICE", "cpu")
    spectrum, coefficient, _ = [value.to(device) for value in inputs()]
    phases = torch.linspace(-3, 3, 12, device=device)
    for start in range(12):
        current = phases[start : start + 1]
        actual = propagation_product(spectrum, coefficient, current, method="compiled")
        expected = propagation_product(spectrum, coefficient, current, method="eager")
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    assert compilation_diagnostics()["ready_layouts"] == 1


def test_pure_phase_guard_has_float32_margin_at_even_nyquist():
    from holorefocus.propagation_product import can_use_pure_phase

    eps = torch.finfo(torch.float32).eps
    critical = math.sqrt(2)
    assert not can_use_pure_phase((128, 128), critical)
    assert not can_use_pure_phase((128, 128), critical * (1 - 4 * eps))
    assert can_use_pure_phase((128, 128), critical * (1 - 16 * eps))


def test_pure_phase_guard_uses_actual_odd_grid_frequencies():
    from holorefocus.propagation_product import can_use_pure_phase

    eps = torch.finfo(torch.float32).eps
    critical = 1 / math.sqrt((1 / 3) ** 2 + (2 / 5) ** 2)
    assert can_use_pure_phase((3, 5), 1.5)  # Safe despite ratio > sqrt(2).
    assert not can_use_pure_phase((3, 5), critical * (1 - 4 * eps))
    assert can_use_pure_phase((3, 5), critical * (1 - 16 * eps))
    assert can_use_pure_phase((1, 7), 2.1)
    assert not can_use_pure_phase((1, 7), 2.4)
    assert not can_use_pure_phase((1, 1), 1e300)


@pytest.mark.parametrize("ratio", [0, -1, float("nan"), float("inf"), complex(1, 1)])
def test_pure_phase_guard_rejects_invalid_ratio(ratio):
    from holorefocus.propagation_product import can_use_pure_phase

    with pytest.raises(ValueError, match="finite and positive"):
        can_use_pure_phase((8, 8), ratio)


@pytest.mark.parametrize(
    "shape,ratio",
    [
        ((8, 8), 0.5),
        ((3, 5), 1.5),
        ((1, 7), 2.1),
        ((1, 1), 10.0),
        ((128, 128), math.sqrt(2) * (1 - 16 * torch.finfo(torch.float32).eps)),
    ],
)
def test_safe_guard_has_exactly_zero_float32_real_coefficient(shape, ratio):
    from holorefocus.propagation import build_rayleigh_sommerfeld_kernel
    from holorefocus.propagation_product import can_use_pure_phase

    assert can_use_pure_phase(shape, ratio)
    coefficient = build_rayleigh_sommerfeld_kernel(
        shape, ratio, device=torch.device("cpu")
    )
    assert bool(torch.isfinite(coefficient).all())
    assert torch.count_nonzero(coefficient.real).item() == 0
