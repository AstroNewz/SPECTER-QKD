"""Reproducible fiber, fingerprinting and randomness experiments."""

import csv
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path
from platform import python_version

import numpy as np
from numpy.random import Generator, SeedSequence, default_rng
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve

from .adversaries import Attack, AttackKind
from .channel_models import Channel, ThermalProfile
from .drift_classifier import (
    ACTIVE_THRESHOLD, BENIGN_REGIMES, FEATURES, HISTORY_WINDOWS, STATIC_THRESHOLD, Window,
    active_probability, extract_windows, feature_matrix, fit_fingerprinter,
)
from .protocols import (
    DecoyCounts, DecoySettings, ProcessedKey, binary_entropy, estimate_decoy_rate, postprocess,
    simulate_bb84, simulate_e91,
)
from .qrng_certifier import assess_batch, assess_stream, hadamard_bits, lcg_low_bits, vacuum_bits

REGIMES = ("quiet", "thermal", "intercept_resend", "pns", "blinding")
TRAIN_DISTANCES = tuple(range(15, 96, 10))
TEST_DISTANCES = tuple(range(10, 101, 10))
DETAIL_DISTANCE = 30
DISCLOSURE = 0.50
RECONCILIATION_EFFICIENCY = 1.16
QRNG_ALPHA = 0.01
QRNG_CONFIDENCE = 0.99
QRNG_PATTERN_LENGTH = 2
INTENSITIES = ("signal", "weak", "vacuum")
COUNT_FIELDS = ("matched", "detected", "disclosed", "errors")

Record = dict[str, str | int | float | bool | None]


@dataclass(frozen=True)
class BenchmarkSettings:
    seed: int = 1729
    pulses: int = 262_144
    window: int = 16_384
    repeats: int = 2
    qrng_bits: int = 65_536
    qrng_streams: int = 100

    def __post_init__(self) -> None:
        if self.seed < 0 or not 1 <= self.window <= self.pulses or self.repeats <= 0:
            raise ValueError("use a nonnegative seed, positive repeat count and window within the trace")
        if self.qrng_bits < 1000 or self.qrng_streams <= 0:
            raise ValueError("use at least 1000 bits per QRNG stream and a positive stream count")


def _scenario(regime: str, rng: Generator) -> tuple[Channel, Attack]:
    active = regime not in BENIGN_REGIMES
    heating = regime == "thermal" or (active and rng.random() < 0.5)
    peak = rng.uniform(0.65, 1.02) if heating else 0.0
    thermal = ThermalProfile(rng.uniform(0.035, 0.085), rng.uniform(0.075, 0.135), peak)
    if active:
        minimum_coverage = 0.78 if regime == "pns" else 0.60
        attack = Attack(AttackKind(regime), rng.uniform(minimum_coverage, 1.0))
    else:
        attack = Attack(coverage=0)
    return Channel(thermal=thermal), attack


def _scenario_grid(
    settings: BenchmarkSettings, *, training: bool,
) -> Iterator[tuple[int, int, str, SeedSequence]]:
    for km in TRAIN_DISTANCES if training else TEST_DISTANCES:
        for repeat in range(settings.repeats):
            for index, regime in enumerate(REGIMES):
                seed = SeedSequence([settings.seed, int(not training), km, repeat, index])
                yield km, repeat, regime, seed


def _training_data(settings: BenchmarkSettings) -> tuple[NDArray[np.float64], list[str]]:
    features, labels = [], []
    for km, _, regime, seed in _scenario_grid(settings, training=True):
        scenario_seed, bb84_seed = seed.spawn(2)
        channel, attack = _scenario(regime, default_rng(scenario_seed))
        trace = simulate_bb84(settings.pulses, km, default_rng(bb84_seed), channel=channel,
                              attack=attack, disclosure=DISCLOSURE)
        measured = extract_windows(trace, settings.window)
        features.append(feature_matrix(measured))
        labels.extend([regime] * len(measured))
    return np.vstack(features), labels


@dataclass
class Evaluation:
    runs: list[Record]
    labels: list[Record]
    windows: list[Window]
    features: NDArray[np.float64]
    time_series: list[Record]


def _key_record(key: ProcessedKey) -> Record:
    return {
        "sifted_bits": key.raw_bits + key.public_bits,
        "disclosed_bits": key.public_bits,
        "raw_bits": key.raw_bits,
        "qber": key.qber,
        "parity_leak_bits": key.parity_bits,
        "verification_leak_bits": key.verification_bits,
        "residual_errors": key.residual_errors,
        "reconciliation_verified": key.verified,
        "final_bits": key.alice.size,
        "final_agreement": bool(np.array_equal(key.alice, key.bob)) if key.alice.size else None,
    }


def _evaluate(settings: BenchmarkSettings) -> Evaluation:
    runs, labels, windows, features, time_series = [], [], [], [], []
    for km, repeat, regime, seed in _scenario_grid(settings, training=False):
        scenario_seed, bb84_seed, e91_seed, bb84_post_seed, e91_post_seed = seed.spawn(5)
        channel, attack = _scenario(regime, default_rng(scenario_seed))
        bb84 = simulate_bb84(settings.pulses, km, default_rng(bb84_seed), channel=channel,
                             attack=attack, disclosure=DISCLOSURE)
        e91 = simulate_e91(settings.pulses, km, default_rng(e91_seed), channel=channel,
                           attack=attack, disclosure=DISCLOSURE)
        metadata = {"run_id": f"{km:03d}-{repeat:02d}-{regime}", "distance_km": km,
                    "repeat": repeat, "regime": regime}
        common = {**metadata, "pulses": settings.pulses, "attack_coverage": attack.coverage,
                  "thermal_excursion_rad": channel.thermal.excursion_rad}

        counts = bb84.decoy_counts()
        estimate = estimate_decoy_rate(counts, reconciliation_efficiency=RECONCILIATION_EFFICIENCY)
        bb84_key = postprocess(bb84.sift(), estimate.secret_fraction if estimate else 0.0,
                               default_rng(bb84_post_seed))
        decoy_metrics = {f"{name}_{field}": getattr(count, field)
                         for name, count in zip(INTENSITIES, counts) for field in COUNT_FIELDS}
        runs.append({**common, "protocol": "bb84", "clicks": int(np.count_nonzero(bb84.bob_bit >= 0)),
                     **_key_record(bb84_key), "asymptotic_rate": estimate.rate_per_gate if estimate else None,
                     **decoy_metrics})

        bell_s, coincidences = e91.bell_sample()
        phase_qber = e91.phase_qber()
        entropy = 1 - binary_entropy(min(phase_qber, 0.5)) if phase_qber is not None else 0.0
        e91_key = postprocess(e91.sift(), entropy, default_rng(e91_post_seed))
        runs.append({**common, "protocol": "e91", "clicks": int(np.count_nonzero(e91.bob_bit >= 0)),
                     **_key_record(e91_key), "phase_qber": phase_qber, "bell_s": bell_s,
                     "bell_coincidences": coincidences})

        measured = extract_windows(bb84, settings.window)
        windows.extend(measured)
        features.append(feature_matrix(measured))
        labels.extend([metadata] * len(measured))
        if km == DETAIL_DISTANCE and repeat == 0:
            for window in measured:
                bell_s, coincidences = e91.bell_sample(window.start, window.stop)
                midpoint = (window.start + window.stop) / 2
                time_series.append({**metadata, "start": window.start, "stop": window.stop,
                                    "time_ms": 1000 * midpoint / channel.detector.gate_hz,
                                    "bb84_qber": window.qber, "qber_samples": window.calibration_bits,
                                    "e91_s": bell_s, "bell_coincidences": coincidences})
    return Evaluation(runs, labels, windows, np.vstack(features), time_series)


def _pooled_counts(runs: list[Record]) -> tuple[DecoyCounts, ...]:
    return tuple(DecoyCounts(*(sum(row[f"{name}_{field}"] for row in runs) for field in COUNT_FIELDS))
                 for name in INTENSITIES)


def _key_rates(runs: list[Record]) -> list[Record]:
    rows = []
    for regime in REGIMES:
        for km in TEST_DISTANCES:
            selected = [run for run in runs if run["protocol"] == "bb84"
                        and run["regime"] == regime and run["distance_km"] == km]
            counts = _pooled_counts(selected)
            estimate = estimate_decoy_rate(counts, reconciliation_efficiency=RECONCILIATION_EFFICIENCY)
            signal = counts[0]
            rows.append({"distance_km": km, "regime": regime, "repeats": len(selected),
                         "signal_qber": signal.errors / signal.disclosed if signal.disclosed else None,
                         **(asdict(estimate) if estimate else {})})
    return rows


def _score_windows(
    settings: BenchmarkSettings,
    training: NDArray[np.float64], training_labels: list[str], evaluation: Evaluation,
) -> tuple[dict, list[Record]]:
    model_seed = int(SeedSequence([settings.seed, 3]).generate_state(1)[0])
    model = fit_fingerprinter(training, training_labels, model_seed)
    probabilities = model.predict_proba(evaluation.features)
    active_scores = active_probability(model, probabilities)
    static_scores = np.array([window.qber or 0.0 for window in evaluation.windows])
    truth = [row["regime"] for row in evaluation.labels]
    active = np.array([regime not in BENIGN_REGIMES for regime in truth])
    predicted = model.classes_[probabilities.argmax(axis=1)]
    rows = []
    for index, (details, window) in enumerate(zip(evaluation.labels, evaluation.windows)):
        rows.append({**details, **asdict(window), "qber": window.qber, "active": int(active[index]),
                     **dict(zip(FEATURES, evaluation.features[index].tolist())),
                     "static_score": float(static_scores[index]), "ml_score": float(active_scores[index]),
                     "predicted_regime": str(predicted[index]),
                     **{f"p_{label}": float(probabilities[index, column])
                        for column, label in enumerate(model.classes_)}})

    metrics = {}
    for name, scores, threshold in (("static", static_scores, STATIC_THRESHOLD),
                                    ("fingerprinter", active_scores, ACTIVE_THRESHOLD)):
        matrix = confusion_matrix(active, scores >= threshold, labels=[False, True])
        tn, fp, fn, tp = matrix.ravel().tolist()
        metrics[name] = {"threshold": threshold, "roc_auc": float(roc_auc_score(active, scores)),
                         "true_positive_rate": tp / (tp + fn), "false_positive_rate": fp / (fp + tn),
                         "confusion": matrix.tolist()}
    fpr, tpr, _ = roc_curve(active, active_scores, drop_intermediate=False)
    match_index = np.flatnonzero(fpr <= metrics["static"]["false_positive_rate"])[-1]
    return {
        **metrics, "training_windows": len(training), "test_windows": len(evaluation.windows),
        "history_windows": HISTORY_WINDOWS,
        "fingerprinter_at_static_fpr": {"true_positive_rate": float(tpr[match_index]),
                                        "false_positive_rate": float(fpr[match_index])},
        "regimes": list(REGIMES), "regime_accuracy": float(accuracy_score(truth, predicted)),
        "regime_confusion": confusion_matrix(truth, predicted, labels=REGIMES).tolist(),
        "feature_importance": dict(zip(FEATURES, model.feature_importances_.tolist())),
    }, rows


def _pcg64_bits(count: int, rng: Generator) -> np.ndarray:
    return rng.integers(0, 2, count, dtype=np.uint8)


def _lcg_control(count: int, rng: Generator) -> np.ndarray:
    return lcg_low_bits(count, int(rng.integers(0, 2**31)))


def _benchmark_qrng(settings: BenchmarkSettings) -> tuple[dict, list[Record]]:
    generators = {
        "hadamard": hadamard_bits,
        "vacuum": vacuum_bits,
        "biased_vacuum": partial(vacuum_bits, threshold=0.20),
        "pcg64": _pcg64_bits,
        "lcg_low_bit": _lcg_control,
    }
    families, rows = {}, []
    for index, (name, generate) in enumerate(generators.items()):
        reports = []
        for stream in range(settings.qrng_streams):
            rng = default_rng(SeedSequence([settings.seed, 2, index, stream]))
            report = assess_stream(generate(settings.qrng_bits, rng), alpha=QRNG_ALPHA,
                                   confidence=QRNG_CONFIDENCE, pattern_length=QRNG_PATTERN_LENGTH)
            rows.append({"family": name, "stream": stream, "bits": report.bits, "ones": report.ones,
                         "iid_min_entropy": report.min_entropy, "passed_all": report.passed,
                         **report.p_values})
            reports.append(report)
        tests = {}
        for test in reports[0].p_values:
            batch = assess_batch([report.p_values[test] for report in reports], QRNG_ALPHA)
            tests[test] = {**asdict(batch), "passed": batch.passed}
        families[name] = {"streams_passing_all": sum(report.passed for report in reports),
                          "minimum_iid_min_entropy": min(report.min_entropy for report in reports),
                          "median_iid_min_entropy": float(np.median([r.min_entropy for r in reports])),
                          "tests": tests}
    return {"alpha": QRNG_ALPHA, "min_entropy_confidence": QRNG_CONFIDENCE,
            "pattern_length": QRNG_PATTERN_LENGTH, "families": families}, rows


def _write_csv(path: Path, rows: list[Record]) -> None:
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(settings: BenchmarkSettings, output: Path) -> dict:
    training, training_labels = _training_data(settings)
    evaluation = _evaluate(settings)
    classifier, window_scores = _score_windows(settings, training, training_labels, evaluation)
    qrng, qrng_rows = _benchmark_qrng(settings)
    key_rates = _key_rates(evaluation.runs)
    channel = Channel()
    summary = {
        "settings": asdict(settings),
        "environment": {"python": python_version(), **{name: version(name) for name in
                        ("numpy", "scipy", "scikit-learn", "matplotlib", "pillow")}},
        "qkd": {"train_distances_km": TRAIN_DISTANCES, "test_distances_km": TEST_DISTANCES,
                "illustrated_distance_km": DETAIL_DISTANCE, "test_runs_per_protocol": len(evaluation.runs) // 2,
                "fiber": asdict(channel.path), "detector": asdict(channel.detector),
                "decoy_settings": asdict(DecoySettings()), "disclosure_probability": DISCLOSURE,
                "reconciliation_efficiency": RECONCILIATION_EFFICIENCY},
        "classifier": classifier,
        "qrng": qrng,
    }
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("qkd_runs.csv", evaluation.runs), ("key_rates.csv", key_rates),
                           ("time_series.csv", evaluation.time_series), ("classifier_scores.csv", window_scores),
                           ("qrng.csv", qrng_rows)):
        _write_csv(output / filename, rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8", newline="\n")
    return summary
