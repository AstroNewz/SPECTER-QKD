import numpy as np
from numpy.random import SeedSequence, default_rng
from sklearn.metrics import roc_auc_score

from specter_qkd.adversaries import Attack, AttackKind
from specter_qkd.channel_models import Channel, ThermalProfile
from specter_qkd.drift_classifier import (
    ACTIVE_THRESHOLD, BENIGN_REGIMES, HISTORY_WINDOWS, STATIC_THRESHOLD, active_probability, extract_windows,
    feature_matrix, fit_fingerprinter, measure_window,
)
from specter_qkd.protocols import BB84Trace, simulate_bb84


def _windows(distances, seed):
    regimes = ["quiet", "thermal", "intercept_resend", "pns", "blinding"]
    windows, features, labels = [], [], []
    for km in distances:
        for run in range(2):
            for index, regime in enumerate(regimes):
                rng = default_rng(SeedSequence([seed, km, run, index]))
                active = regime not in BENIGN_REGIMES
                excursion = 0.92 if regime == "thermal" or (active and run == 1) else 0
                channel = Channel(thermal=ThermalProfile(excursion_rad=excursion))
                attack = Attack(AttackKind(regime), 0.90) if active else Attack()
                trace = simulate_bb84(65_536, km, rng, channel=channel, attack=attack)
                measured = extract_windows(trace, 8192)
                windows.extend(measured)
                features.append(feature_matrix(measured))
                labels.extend([regime] * len(measured))
    return windows, np.vstack(features), np.asarray(labels)


def test_mixed_regime_fingerprinter_rejects_thermal_qber_spikes():
    _, train, training_labels = _windows([15, 35, 55], 8)
    test, features, labels = _windows([20, 40, 60], 9)
    model = fit_fingerprinter(train, training_labels, seed=31)
    scores = active_probability(model, model.predict_proba(features))
    active = ~np.isin(labels, list(BENIGN_REGIMES))
    static = np.array([window.qber or 0 for window in test])
    thermal_spikes = (labels == "thermal") & (static >= STATIC_THRESHOLD)
    assert thermal_spikes.sum() >= 10
    assert (scores[thermal_spikes] < ACTIVE_THRESHOLD).mean() >= 0.60
    assert roc_auc_score(active, scores) > 0.87
    assert roc_auc_score(active, scores) > roc_auc_score(active, static) + 0.15


def test_completed_window_excludes_undisclosed_bits_and_future_gates():
    basis = np.zeros(6, dtype=np.int8)
    intensity = np.array([0, 0, 1, 2, 0, 1], dtype=np.int8)
    alice = np.zeros(6, dtype=np.int8)
    bob = np.array([1, 1, 0, 1, 1, 1], dtype=np.int8)
    public = np.array([True, False, True, True, True, True])
    trace = BB84Trace(basis, basis, intensity, alice, bob, public)
    first, last = extract_windows(trace, 4)
    assert first == measure_window(trace, 0, 4)
    assert first.calibration_bits == 2 and first.calibration_errors == 1
    assert first.qber == 0.5 and last.qber == 1.0
    assert (last.start, last.stop) == (4, 6)
    np.testing.assert_array_equal(feature_matrix([first])[0], feature_matrix([first, last])[0])
    sequence = [first, last] * HISTORY_WINDOWS
    np.testing.assert_array_equal(feature_matrix(sequence)[-1], feature_matrix(sequence[-HISTORY_WINDOWS:])[-1])
