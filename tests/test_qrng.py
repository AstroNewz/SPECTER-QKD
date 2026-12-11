from pathlib import Path

import numpy as np
import pytest
from numpy.random import default_rng

from specter_qkd.qrng_certifier import (
    assess_batch, assess_stream, hadamard_bits, lcg_low_bits, min_entropy_bound, vacuum_bits,
)


@pytest.mark.parametrize("generate", [hadamard_bits, vacuum_bits])
def test_seeded_qrng_models_pass_selected_tests(generate):
    report = assess_stream(generate(65_536, default_rng(1729)))
    assert report.passed
    assert 0.97 < report.min_entropy < 1.0


def test_published_photon_number_parity_passes_selected_tests():
    fixture = Path(__file__).with_name("data") / "photon_parity.bin"
    bits = np.unpackbits(np.frombuffer(fixture.read_bytes(), dtype=np.uint8), bitorder="big")
    assert bits.size == 65_536
    assert assess_stream(bits).passed


def test_threshold_bias_and_period_two_lcg_are_detected():
    biased = assess_stream(vacuum_bits(65_536, default_rng(5), threshold=0.20))
    assert not biased.passed
    assert biased.p_values["monobit"] < 0.01
    assert biased.p_values["runs"] == 0.0
    assert biased.min_entropy < 0.82

    alternating = assess_stream(lcg_low_bits(65_536, 7))
    assert not alternating.passed
    assert alternating.p_values["monobit"] == 1.0
    assert all(alternating.p_values[name] < 0.01 for name in ("runs", "spectral_dft", "approximate_entropy"))


def test_min_entropy_is_symmetric_and_zero_for_a_constant_stream():
    bits = np.r_[np.zeros(700, dtype=np.uint8), np.ones(300, dtype=np.uint8)]
    assert min_entropy_bound(bits) == pytest.approx(min_entropy_bound(bits ^ 1))
    assert min_entropy_bound(np.zeros(1000, dtype=np.uint8)) == 0.0
    assert min_entropy_bound(bits, 0.99) < min_entropy_bound(bits, 0.90)


def test_batch_reports_uniformity_separately_from_pass_proportion():
    uniform = assess_batch(np.linspace(0.005, 0.995, 100))
    assert uniform.passed and uniform.passed_streams == 99
    constant = assess_batch(np.ones(100))
    assert constant.pass_proportion == 1 and not constant.passed
    assert assess_batch([0.5, 0.7]).uniformity_p is None


def test_qrng_rejects_nonbinary_and_short_inputs():
    with pytest.raises(ValueError, match="binary"):
        assess_stream(np.full(1000, 2))
    with pytest.raises(ValueError, match="1000 bits"):
        assess_stream([0, 1])
