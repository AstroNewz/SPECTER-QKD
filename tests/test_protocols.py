from itertools import product

import numpy as np
import pytest
from numpy.random import default_rng

from specter_qkd.channel_models import Channel, Detector, Fiber, FreeSpace, ThermalProfile
from specter_qkd.protocols import (
    cascade_reconcile, chsh_parameter, estimate_decoy_rate, postprocess, simulate_bb84,
    simulate_e91, toeplitz_hash,
)

IDEAL = Channel(Fiber(0, 0), Detector(1, 0, 0), ThermalProfile(0, 0))


def test_bb84_sifted_signal_agrees_and_public_bits_are_removed():
    trace = simulate_bb84(24_000, 0, default_rng(31), channel=IDEAL)
    sifted = trace.sift()
    assert sifted.alice.size > 3000
    np.testing.assert_array_equal(sifted.alice, sifted.bob)
    assert sifted.public_qber == 0
    assert trace.decoy_counts()[2].detected == 0
    estimate = estimate_decoy_rate(trace.decoy_counts())
    assert estimate is not None and estimate.rate_per_gate > 0

    key = postprocess(sifted, 1, default_rng(32))
    assert key.verified and key.residual_errors == 0
    assert key.raw_bits + key.public_bits == sifted.alice.size
    assert key.alice.size == key.raw_bits - key.parity_bits - key.verification_bits
    np.testing.assert_array_equal(key.alice, key.bob)


def test_cascade_corrects_scattered_errors():
    rng = default_rng(14)
    alice = rng.integers(0, 2, 4096, dtype=np.uint8)
    bob = alice.copy()
    bob[rng.choice(bob.size, 120, replace=False)] ^= 1
    result = cascade_reconcile(alice, bob, 120 / bob.size, rng)
    assert 0 < result.parity_bits < bob.size
    assert result.residual_errors == 0
    np.testing.assert_array_equal(result.corrected, alice)
    assert np.count_nonzero(alice != bob) == 120


def test_toeplitz_matches_explicit_gf2_matrix():
    rng = default_rng(91)
    bits = rng.integers(0, 2, 19, dtype=np.uint8)
    length = 11
    seed = rng.integers(0, 2, bits.size + length - 1, dtype=np.uint8)
    diagonals = bits.size - 1 + np.arange(length)[:, None] - np.arange(bits.size)
    result = toeplitz_hash(bits, seed, length)
    assert result.size == length
    np.testing.assert_array_equal(result, (seed[diagonals] @ bits) % 2)
    with pytest.raises(ValueError, match="seed length"):
        toeplitz_hash(bits, seed[:-1], length)


def test_chsh_local_bound_and_singlet_value():
    for a0, a1, b0, b1 in product((-1, 1), repeat=4):
        assert chsh_parameter(np.outer([a0, a1], [b0, b1])) == 2
    correlations = np.array([[-1, -1], [-1, 1]]) / np.sqrt(2)
    assert chsh_parameter(correlations) == pytest.approx(2 * np.sqrt(2))

    trace = simulate_e91(180_000, 0, default_rng(42), channel=IDEAL)
    value, coincidences = trace.bell_sample()
    assert coincidences > 80_000
    assert value == pytest.approx(2 * np.sqrt(2), abs=0.025)
    assert trace.sift().public_qber == 0
    assert trace.phase_qber() == 0


def test_no_clicks_leave_parameter_estimates_unavailable():
    dark = Channel(Fiber(0, 0), Detector(0, 0, 0), ThermalProfile(0, 0))
    e91 = simulate_e91(1000, 0, default_rng(36), channel=dark)
    assert e91.bell_sample() == (None, 0)
    assert e91.sift().public_qber is None
    bb84 = simulate_bb84(1000, 0, default_rng(37), channel=dark)
    assert estimate_decoy_rate(bb84.decoy_counts()) is None
    key = postprocess(bb84.sift(), 1.0, default_rng(38))
    assert not key.verified and key.alice.size == 0


def test_fiber_loss_free_space_geometry_and_detector_holdoff():
    fiber = Fiber(0.2, 0)
    assert fiber.transmittance(50) == pytest.approx(0.1)
    free_space = FreeSpace(extinction_db_per_km=0)
    assert 0 < free_space.transmittance(40) < free_space.transmittance(10) < 1

    detector = Detector(1, 0, dead_time_s=3, gate_hz=1)
    incident = np.array([0, 1, 0, 0, 1, 0, 0], dtype=np.int8)
    np.testing.assert_array_equal(detector.record(incident, default_rng(9)), [0, 1, -1, 0, 1, -1, 0])
    noisy = Detector(0, 1, 0).record(np.full(4096, -1, dtype=np.int8), default_rng(11))
    assert noisy.mean() == pytest.approx(0.5, abs=0.025)
