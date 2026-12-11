import numpy as np
import pytest
from numpy.random import default_rng

from specter_qkd.adversaries import Attack, AttackKind
from specter_qkd.channel_models import Channel, Detector, Fiber, ThermalProfile
from specter_qkd.drift_classifier import measure_window
from specter_qkd.protocols import estimate_decoy_rate, simulate_bb84, simulate_e91


def test_full_intercept_resend_has_expected_qber():
    link = Channel(Fiber(0, 0), Detector(1, 0, 0), ThermalProfile(0, 0))
    attacked = simulate_bb84(160_000, 0, default_rng(4), channel=link,
                             attack=Attack(AttackKind.INTERCEPT_RESEND))
    assert attacked.sift().public_qber == pytest.approx(0.25, abs=0.015)


def test_pns_skews_weak_and_signal_gains_with_low_qber():
    link = Channel(thermal=ThermalProfile(0, 0))
    quiet = simulate_bb84(240_000, 45, default_rng(12), channel=link)
    pns = simulate_bb84(240_000, 45, default_rng(13), channel=link, attack=Attack(AttackKind.PNS))
    quiet_estimate = estimate_decoy_rate(quiet.decoy_counts())
    pns_estimate = estimate_decoy_rate(pns.decoy_counts())
    assert quiet_estimate is not None and pns_estimate is not None
    assert measure_window(pns).decoy_gain_ratio < 0.65 * measure_window(quiet).decoy_gain_ratio
    assert pns_estimate.single_yield_lower < 0.5 * quiet_estimate.single_yield_lower
    assert pns.sift().public_qber < 0.02


def test_blinding_changes_click_bias_even_at_low_qber():
    link = Channel(thermal=ThermalProfile(0, 0))
    trace = simulate_bb84(100_000, 25, default_rng(17), channel=link, attack=Attack(AttackKind.BLINDING))
    window = measure_window(trace)
    assert window.basis_click_bias > 0.55
    assert window.qber < 0.045


def test_pns_has_no_effect_on_single_pair_source():
    quiet = simulate_e91(8000, 30, default_rng(65))
    pns = simulate_e91(8000, 30, default_rng(65), attack=Attack(AttackKind.PNS))
    np.testing.assert_array_equal(quiet.bob_bit, pns.bob_bit)
    assert quiet.bell_sample() == pns.bell_sample()
