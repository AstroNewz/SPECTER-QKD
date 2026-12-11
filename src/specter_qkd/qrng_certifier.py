"""Seeded QRNG models and four tests from NIST SP 800-22 Rev. 1a."""

from dataclasses import dataclass
from math import erfc, log, log2, sqrt

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray
from scipy.special import betaincinv, gammaincc


def hadamard_bits(count: int, rng: Generator) -> NDArray[np.uint8]:
    """Sample the Born probabilities of H|0> measured in Z."""
    return (rng.random(count) < 0.5).astype(np.uint8)


def vacuum_bits(count: int, rng: Generator, *, threshold: float = 0.0) -> NDArray[np.uint8]:
    """Digitize Gaussian vacuum quadratures in units of standard deviation."""
    if not np.isfinite(threshold):
        raise ValueError("digitizer threshold must be finite")
    return (rng.standard_normal(count) > threshold).astype(np.uint8)


def lcg_low_bits(count: int, seed: int) -> NDArray[np.uint8]:
    """Low-bit control for the LCG with multiplier 1103515245 and increment 12345."""
    if count < 0:
        raise ValueError("bit count must be nonnegative")
    # Both constants are odd, so every update reverses the low bit.
    return ((np.arange(count) + (seed + 1) % 2) % 2).astype(np.uint8)


def _binary(bits: ArrayLike) -> NDArray[np.uint8]:
    values = np.asarray(bits)
    if values.ndim != 1 or not values.size or not np.all((values == 0) | (values == 1)):
        raise ValueError("expected a nonempty binary vector")
    return values.astype(np.uint8, copy=False)


def _iid_bound(size: int, ones: int, confidence: float) -> float:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    tail = (1 - confidence) / 2
    lower = betaincinv(ones, size - ones + 1, tail) if ones else 0.0
    upper = betaincinv(ones + 1, size - ones, 1 - tail) if ones < size else 1.0
    return float(-log2(max(upper, 1 - lower)))


def min_entropy_bound(bits: ArrayLike, confidence: float = 0.99) -> float:
    """Lower IID bit min-entropy bound from an exact binomial interval."""
    sequence = _binary(bits)
    return _iid_bound(sequence.size, int(sequence.sum()), confidence)


def _runs(sequence: NDArray[np.uint8], fraction: float) -> float:
    size = sequence.size
    if abs(fraction - 0.5) >= 2 / sqrt(size):
        return 0.0
    changes = 1 + np.count_nonzero(sequence[1:] != sequence[:-1])
    product = fraction * (1 - fraction)
    return erfc(abs(changes - 2 * size * product) / (2 * sqrt(2 * size) * product))


def _spectral(sequence: NDArray[np.uint8]) -> float:
    size = sequence.size - sequence.size % 2
    transformed = np.fft.rfft(1.0 - 2.0 * sequence[:size])[:size // 2]
    below = np.count_nonzero(np.abs(transformed) < sqrt(log(20) * size))
    expected = 0.95 * size / 2
    deviation = (below - expected) / sqrt(size * 0.95 * 0.05 / 4)
    return erfc(abs(deviation) / sqrt(2))


def _log_frequency(patterns: NDArray[np.intp]) -> float:
    counts = np.bincount(patterns)
    probabilities = counts[counts > 0] / patterns.size
    return float(probabilities @ np.log(probabilities))


def _approximate_entropy(sequence: NDArray[np.uint8], length: int) -> float:
    size = sequence.size
    extended = np.concatenate((sequence, sequence[:length]))
    patterns = np.zeros(size, dtype=np.intp)
    for offset in range(length):
        patterns = (patterns << 1) | extended[offset:offset + size]
    phi_m = _log_frequency(patterns)
    phi_next = _log_frequency((patterns << 1) | extended[length:length + size])
    half_chi_squared = size * max(0.0, log(2) - (phi_m - phi_next))
    return float(gammaincc(2 ** (length - 1), half_chi_squared))


@dataclass(frozen=True)
class StreamReport:
    bits: int
    ones: int
    p_values: dict[str, float]
    min_entropy: float
    alpha: float

    @property
    def passed(self) -> bool:
        return all(value >= self.alpha for value in self.p_values.values())


def assess_stream(
    bits: ArrayLike, *, alpha: float = 0.01, pattern_length: int = 2, confidence: float = 0.99,
) -> StreamReport:
    """Evaluate one binary stream. The DFT uses its even-length prefix."""
    sequence = _binary(bits)
    size = sequence.size
    if size < 1000:
        raise ValueError("the DFT test requires at least 1000 bits")
    if not 1 <= pattern_length < (size.bit_length() - 1) - 5:
        raise ValueError("pattern length must be below floor(log2(n)) - 5")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    ones = int(sequence.sum())
    p_values = {
        "monobit": erfc(abs(2 * ones - size) / sqrt(2 * size)),
        "runs": _runs(sequence, ones / size),
        "spectral_dft": _spectral(sequence),
        "approximate_entropy": _approximate_entropy(sequence, pattern_length),
    }
    return StreamReport(size, ones, p_values, _iid_bound(size, ones, confidence), alpha)


@dataclass(frozen=True)
class BatchTest:
    streams: int
    passed_streams: int
    pass_proportion: float
    minimum_pass_proportion: float
    uniformity_p: float | None

    @property
    def passed(self) -> bool | None:
        if self.uniformity_p is None:
            return None
        return self.pass_proportion >= self.minimum_pass_proportion and self.uniformity_p >= 0.0001


def assess_batch(p_values: ArrayLike, alpha: float = 0.01) -> BatchTest:
    """Summarize per-test pass rates and ten-bin p-value uniformity."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or not values.size or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("expected a nonempty vector of p-values in [0, 1]")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    size = values.size
    successes = int(np.count_nonzero(values >= alpha))
    minimum = max(0.0, 1 - alpha - 3 * sqrt(alpha * (1 - alpha) / size))
    uniformity = None
    if size >= 55:
        bins, _ = np.histogram(values, bins=np.linspace(0, 1, 11))
        expected = size / 10
        chi_squared = np.sum((bins - expected) ** 2 / expected)
        uniformity = float(gammaincc(4.5, chi_squared / 2))
    return BatchTest(size, successes, successes / size, minimum, uniformity)
