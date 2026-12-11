"""Completed-window telemetry and gradient-boosted regime scores."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import GradientBoostingClassifier

from .protocols import BB84Trace, DecoySettings

BENIGN_REGIMES = frozenset({"quiet", "thermal"})
STATIC_THRESHOLD = 0.11
ACTIVE_THRESHOLD = 0.50
HISTORY_WINDOWS = 5

LOCAL_FEATURES = (
    "qber_smoothed", "qber_z", "qber_x", "qber_basis_gap", "calibration_bits", "click_rate",
    "basis_click_bias", "signal_gain", "weak_gain", "vacuum_gain", "decoy_gain_ratio",
)
HISTORICAL_FEATURES = ("recent_qber", "recent_qber_floor", "qber_rise",
                       "recent_basis_click_bias", "recent_decoy_gain_ratio", "history_windows")
FEATURES = LOCAL_FEATURES + HISTORICAL_FEATURES


@dataclass(frozen=True)
class Window:
    start: int
    stop: int
    calibration_bits: int
    calibration_errors: int
    qber_z: float
    qber_x: float
    click_rate: float
    basis_click_bias: float
    signal_gain: float
    weak_gain: float
    vacuum_gain: float
    decoy_gain_ratio: float

    @property
    def qber(self) -> float | None:
        return self.calibration_errors / self.calibration_bits if self.calibration_bits else None

    @property
    def qber_smoothed(self) -> float:
        return (self.calibration_errors + 0.5) / (self.calibration_bits + 1)

    @property
    def qber_basis_gap(self) -> float:
        return self.qber_x - self.qber_z


def measure_window(
    trace: BB84Trace, start: int = 0, stop: int | None = None, *,
    decoys: DecoySettings = DecoySettings(),
) -> Window:
    """Use detections, public settings and disclosed calibration bits."""
    if stop is None:
        stop = trace.bob_bit.size
    if not 0 <= start < stop <= trace.bob_bit.size:
        raise ValueError("window must be a nonempty interval inside the trace")

    section = slice(start, stop)
    basis = trace.bob_basis[section]
    intensity = trace.intensity[section]
    hits = trace.bob_bit[section] >= 0
    public = hits & (basis == trace.alice_basis[section]) & trace.disclosed[section] & (intensity != 2)
    errors = public & (trace.bob_bit[section] != trace.alice_bit[section])
    public_by_basis = np.bincount(basis[public], minlength=2)
    errors_by_basis = np.bincount(basis[errors], minlength=2)
    qber_z, qber_x = (errors_by_basis + 0.5) / (public_by_basis + 1)

    basis_gates = np.bincount(basis, minlength=2)
    basis_hits = np.bincount(basis[hits], minlength=2)
    gain_z, gain_x = (basis_hits + 0.5) / (basis_gates + 1)
    bias = (gain_z - gain_x) / (gain_z + gain_x)

    intensity_gates = np.bincount(intensity, minlength=3)
    intensity_hits = np.bincount(intensity[hits], minlength=3)
    signal_gain, weak_gain, vacuum_gain = (intensity_hits + 0.5) / (intensity_gates + 1)
    decoy_ratio = (weak_gain / decoys.weak) / (signal_gain / decoys.signal)
    return Window(start, stop, int(public.sum()), int(errors.sum()), float(qber_z), float(qber_x),
                  float(hits.mean()), float(bias), float(signal_gain), float(weak_gain),
                  float(vacuum_gain), float(decoy_ratio))


def extract_windows(
    trace: BB84Trace, window_size: int, *, decoys: DecoySettings = DecoySettings(),
) -> list[Window]:
    if window_size <= 0:
        raise ValueError("window size must be positive")
    return [measure_window(trace, start, min(start + window_size, trace.bob_bit.size), decoys=decoys)
            for start in range(0, trace.bob_bit.size, window_size)]


def feature_matrix(windows: Sequence[Window]) -> NDArray[np.float64]:
    """Build features for one run with a causal history of completed windows."""
    result = np.empty((len(windows), len(FEATURES)), dtype=np.float64)
    for index, window in enumerate(windows):
        recent = windows[max(0, index - HISTORY_WINDOWS + 1):index + 1]
        past_bits = sum(entry.calibration_bits for entry in recent[:-1])
        past_errors = sum(entry.calibration_errors for entry in recent[:-1])
        pooled_qber = (past_errors + window.calibration_errors + 0.5) / (past_bits + window.calibration_bits + 1)
        past_qber = (past_errors + 0.5) / (past_bits + 1) if past_bits else window.qber_smoothed
        qber_floor = min(entry.qber_smoothed for entry in recent)
        lengths = [entry.stop - entry.start for entry in recent]
        biases = [entry.basis_click_bias for entry in recent]
        ratios = [entry.decoy_gain_ratio for entry in recent]
        signal_weights = [length * entry.signal_gain for length, entry in zip(lengths, recent)]
        local = [getattr(window, name) for name in LOCAL_FEATURES]
        result[index] = [*local, pooled_qber, qber_floor, window.qber_smoothed - past_qber,
                         np.average(biases, weights=lengths), np.average(ratios, weights=signal_weights), len(recent)]
    return result


def fit_fingerprinter(
    features: NDArray[np.float64], regimes: Sequence[str], seed: int,
) -> GradientBoostingClassifier:
    model = GradientBoostingClassifier(n_estimators=80, learning_rate=0.08, max_depth=2,
                                       min_samples_leaf=12, random_state=seed)
    return model.fit(features, regimes)


def active_probability(
    model: GradientBoostingClassifier, probabilities: NDArray[np.float64],
) -> NDArray[np.float64]:
    active_columns = [label not in BENIGN_REGIMES for label in model.classes_]
    return probabilities[:, active_columns].sum(axis=1)
