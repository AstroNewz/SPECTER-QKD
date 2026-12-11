"""Decoy BB84, entanglement-based E91, and key post-processing."""

from collections import deque
from dataclasses import dataclass
from math import exp, floor, log2

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray

from .adversaries import Attack, AttackKind, apply_blinding_response, intercept_resend, pns_forwarding
from .channel_models import Channel, analyzer_overlap

_BB84_ANGLES = np.array([0.0, np.pi / 4])
_E91_BOB_ANGLES = np.array([np.pi / 8, -np.pi / 8, 0.0, np.pi / 4])


@dataclass(frozen=True)
class DecoySettings:
    signal: float = 0.55
    weak: float = 0.13
    signal_probability: float = 0.70
    weak_probability: float = 0.20

    def __post_init__(self) -> None:
        if not 0 < self.weak < self.signal or not np.isfinite(self.signal):
            raise ValueError("decoy intensities must satisfy 0 < weak < signal < infinity")
        if not (min(self.signal_probability, self.weak_probability) > 0
                and self.signal_probability + self.weak_probability < 1):
            raise ValueError("signal, weak and vacuum pulses each need positive probability")


@dataclass(frozen=True)
class SiftedKey:
    alice: NDArray[np.int8]
    bob: NDArray[np.int8]
    disclosed: NDArray[np.bool_]

    @property
    def public_qber(self) -> float | None:
        return estimate_qber(self.alice[self.disclosed], self.bob[self.disclosed])


def estimate_qber(alice: ArrayLike, bob: ArrayLike) -> float | None:
    a, b = np.asarray(alice), np.asarray(bob)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("QBER requires two equally sized bit vectors")
    return float(np.mean(a != b)) if a.size else None


@dataclass(frozen=True)
class DecoyCounts:
    matched: int
    detected: int
    disclosed: int
    errors: int


@dataclass(frozen=True)
class BB84Trace:
    alice_basis: NDArray[np.int8]
    bob_basis: NDArray[np.int8]
    intensity: NDArray[np.int8]
    alice_bit: NDArray[np.int8]
    bob_bit: NDArray[np.int8]
    disclosed: NDArray[np.bool_]

    def sift(self, *, signal_only: bool = True) -> SiftedKey:
        mask = (self.alice_basis == self.bob_basis) & (self.bob_bit >= 0)
        if signal_only:
            mask &= self.intensity == 0
        return SiftedKey(self.alice_bit[mask], self.bob_bit[mask], self.disclosed[mask])

    def decoy_counts(self) -> tuple[DecoyCounts, ...]:
        matched = self.alice_basis == self.bob_basis
        detected = matched & (self.bob_bit >= 0)
        public = detected & self.disclosed
        errors = public & (self.alice_bit != self.bob_bit)
        counts = [np.bincount(self.intensity[mask], minlength=3)
                  for mask in (matched, detected, public, errors)]
        return tuple(DecoyCounts(*map(int, row)) for row in zip(*counts))


@dataclass(frozen=True)
class E91Trace:
    alice_setting: NDArray[np.int8]
    bob_setting: NDArray[np.int8]
    alice_bit: NDArray[np.int8]
    bob_bit: NDArray[np.int8]
    disclosed: NDArray[np.bool_]

    def sift(self) -> SiftedKey:
        mask = (self.alice_setting == 0) & (self.bob_setting == 2) & (self.bob_bit >= 0)
        return SiftedKey(self.alice_bit[mask], self.bob_bit[mask] ^ 1, self.disclosed[mask])

    def phase_qber(self) -> float | None:
        mask = (self.alice_setting == 1) & (self.bob_setting == 3) & (self.bob_bit >= 0)
        return estimate_qber(self.alice_bit[mask], self.bob_bit[mask] ^ 1)

    def bell_sample(self, start: int = 0, stop: int | None = None) -> tuple[float | None, int]:
        selection = slice(start, stop)
        bob_setting = self.bob_setting[selection]
        bob_bit = self.bob_bit[selection]
        clicks = (bob_setting < 2) & (bob_bit >= 0)
        pairs = 2 * self.alice_setting[selection][clicks] + bob_setting[clicks]
        counts = np.bincount(pairs, minlength=4)
        coincidences = int(counts.sum())
        if not counts.all():
            return None, coincidences
        signs = 1 - 2 * (self.alice_bit[selection][clicks] != bob_bit[clicks])
        sums = np.bincount(pairs, weights=signs, minlength=4)
        return chsh_parameter((sums / counts).reshape(2, 2)), coincidences


def chsh_parameter(correlations: ArrayLike) -> float:
    values = np.asarray(correlations, dtype=float)
    if values.shape != (2, 2) or not np.all(np.abs(values) <= 1):
        raise ValueError("CHSH requires four correlations in [-1, 1]")
    return float(abs(values[0, 0] + values[0, 1] + values[1, 0] - values[1, 1]))


def _check_run(gates: int, disclosure: float) -> None:
    if gates <= 0 or not 0 <= disclosure <= 1:
        raise ValueError("use a positive gate count and a disclosure probability in [0, 1]")


def simulate_bb84(
    gates: int,
    km: float,
    rng: Generator,
    *,
    channel: Channel = Channel(),
    attack: Attack = Attack(),
    decoys: DecoySettings = DecoySettings(),
    disclosure: float = 0.50,
) -> BB84Trace:
    _check_run(gates, disclosure)
    alice_bit, alice_basis, bob_basis = rng.integers(0, 2, (3, gates), dtype=np.int8)
    draw = rng.random(gates)
    intensity = ((draw >= decoys.signal_probability).astype(np.int8)
                 + (draw >= decoys.signal_probability + decoys.weak_probability))
    photons = rng.poisson(np.array([decoys.signal, decoys.weak, 0.0])[intensity])
    path = channel.path.transmittance(km)
    transmission = path
    prepared_bit, prepared_basis = alice_bit, alice_basis
    blinded = None
    if attack.kind == AttackKind.INTERCEPT_RESEND:
        prepared_bit, prepared_basis, photons = intercept_resend(
            alice_bit, alice_basis, photons, attack.selection(gates, rng), rng,
        )
    elif attack.kind == AttackKind.PNS:
        photons, transmission = pns_forwarding(photons, attack.selection(gates, rng), path, rng)
    elif attack.kind == AttackKind.BLINDING:
        blinded = attack.selection(gates, rng)

    retardance = channel.thermal.retardance(gates, rng)
    overlap = analyzer_overlap(_BB84_ANGLES[prepared_basis], _BB84_ANGLES[bob_basis], retardance)
    arrived = rng.binomial(photons, transmission * channel.detector.efficiency)
    flipped = rng.binomial(arrived, np.clip((1 - overlap) / 2, 0, 1))
    incident = np.where(arrived, prepared_bit ^ (flipped == arrived), -1).astype(np.int8)
    double_arrivals = (flipped > 0) & (flipped < arrived)
    if blinded is not None:
        ideal_bit = alice_bit ^ ((alice_basis != bob_basis) & (rng.random(gates) < 0.5))
        apply_blinding_response(incident, bob_basis, blinded, photons > 0, ideal_bit,
                                path * channel.detector.efficiency, rng)
        double_arrivals &= ~blinded
    bob_bit = channel.detector.record(incident, rng, blinded, double_arrivals)
    return BB84Trace(alice_basis, bob_basis, intensity, alice_bit, bob_bit,
                     rng.random(gates) < disclosure)


def simulate_e91(
    gates: int,
    km: float,
    rng: Generator,
    *,
    channel: Channel = Channel(),
    attack: Attack = Attack(),
    disclosure: float = 0.50,
) -> E91Trace:
    _check_run(gates, disclosure)
    alice_bit, alice_setting = rng.integers(0, 2, (2, gates), dtype=np.int8)
    bob_setting = rng.integers(0, 4, gates, dtype=np.int8)
    alice_angle = _BB84_ANGLES[alice_setting]
    bob_angle = _E91_BOB_ANGLES[bob_setting]
    retardance = channel.thermal.retardance(gates, rng)
    overlap = analyzer_overlap(alice_angle, bob_angle, retardance)
    if attack.kind == AttackKind.INTERCEPT_RESEND:
        selected = attack.selection(gates, rng)
        eve_angle = _BB84_ANGLES[rng.integers(0, 2, selected.sum())]
        overlap[selected] = (np.cos(2 * (alice_angle[selected] - eve_angle))
                             * analyzer_overlap(eve_angle, bob_angle[selected], retardance[selected]))

    single_detection = channel.path.transmittance(km) * channel.detector.efficiency
    arrived = rng.random(gates) < single_detection
    measurement = rng.random(gates)
    bob_bit = (alice_bit ^ 1) ^ (measurement < (1 - overlap) / 2)
    incident = np.where(arrived, bob_bit, -1).astype(np.int8)
    blinded = None
    if attack.kind == AttackKind.BLINDING:
        blinded = attack.selection(gates, rng)
        ideal_overlap = np.cos(2 * (alice_angle - bob_angle))
        ideal_bit = (alice_bit ^ 1) ^ (measurement < (1 - ideal_overlap) / 2)
        apply_blinding_response(incident, bob_setting, blinded, np.ones(gates, dtype=bool),
                                ideal_bit, single_detection, rng)
    # Each emitted pair has one traveling photon, so the PNS model has no target.
    bob_bit = channel.detector.record(incident, rng, blinded)
    return E91Trace(alice_setting, bob_setting, alice_bit, bob_bit, rng.random(gates) < disclosure)


def binary_entropy(error: float) -> float:
    if not 0 <= error <= 1:
        raise ValueError("binary entropy requires a probability in [0, 1]")
    if error in (0, 1):
        return 0.0
    return -error * log2(error) - (1 - error) * log2(1 - error)


@dataclass(frozen=True)
class DecoyEstimate:
    signal_gain: float
    weak_gain: float
    vacuum_gain: float
    single_yield_lower: float
    single_error_upper: float
    secret_fraction: float
    rate_per_gate: float


def estimate_decoy_rate(
    counts: tuple[DecoyCounts, ...], settings: DecoySettings = DecoySettings(),
    reconciliation_efficiency: float = 1.16,
) -> DecoyEstimate | None:
    """Vacuum + weak decoy plug-in estimate using matched-basis gains."""
    signal, weak, vacuum = counts
    if not all(entry.matched for entry in counts) or not signal.disclosed or not weak.disclosed:
        return None
    if not np.isfinite(reconciliation_efficiency) or reconciliation_efficiency < 1:
        raise ValueError("reconciliation efficiency must be finite and at least one")

    mu, nu = settings.signal, settings.weak
    q_mu, q_nu, y_zero = (entry.detected / entry.matched for entry in counts)
    e_mu = signal.errors / signal.disclosed
    e_nu = weak.errors / weak.disclosed
    ratio = (nu / mu) ** 2
    lower = mu / (mu * nu - nu**2) * (
        q_nu * exp(nu) - q_mu * exp(mu) * ratio - (1 - ratio) * y_zero
    )
    y_one = float(np.clip(lower, 0, 1))
    upper = (e_nu * q_nu * exp(nu) - 0.5 * y_zero) / (nu * y_one) if y_one else 0.5
    e_one = float(np.clip(upper, 0, 0.5))
    q_one = min(q_mu, mu * exp(-mu) * y_one)
    private_yield = q_one * (1 - binary_entropy(e_one))
    remaining = max(0.0, private_yield - q_mu * reconciliation_efficiency * binary_entropy(e_mu))
    return DecoyEstimate(q_mu, q_nu, y_zero, y_one, e_one, private_yield / q_mu,
                         settings.signal_probability * 0.5 * remaining)


def _bit_vector(bits: ArrayLike) -> NDArray[np.uint8]:
    values = np.asarray(bits)
    if values.ndim != 1 or not np.all((values == 0) | (values == 1)):
        raise ValueError("expected a binary vector")
    return values.astype(np.uint8, copy=False)


@dataclass(frozen=True)
class Reconciliation:
    corrected: NDArray[np.uint8]
    parity_bits: int
    residual_errors: int


def cascade_reconcile(
    alice: ArrayLike, bob: ArrayLike, qber: float, rng: Generator, *, passes: int = 4,
) -> Reconciliation:
    """Check block parity, bisect odd blocks and revisit earlier partitions."""
    a, b = _bit_vector(alice), _bit_vector(bob)
    if a.shape != b.shape or not 0 <= qber <= 1 or passes <= 0:
        raise ValueError("Cascade requires paired bits, a valid QBER and at least one pass")
    if not a.size:
        return Reconciliation(b.copy(), 0, 0)

    differences = a ^ b
    block_size = max(1, int(0.73 / max(qber, 0.01)))
    partitions: list[list[NDArray[np.intp]]] = []
    lookup: list[NDArray[np.intp]] = []
    parity_bits = 0

    def odd(indices: NDArray[np.intp]) -> bool:
        nonlocal parity_bits
        parity_bits += 1
        return bool(np.bitwise_xor.reduce(differences[indices]))

    for current in range(passes):
        order = rng.permutation(a.size)
        partition = [order[i:i + block_size] for i in range(0, a.size, block_size)]
        by_index = np.empty(a.size, dtype=np.intp)
        by_index[order] = np.arange(a.size) // block_size
        partitions.append(partition)
        lookup.append(by_index)
        pending = deque((current, index) for index in range(len(partition)))
        while pending:
            pass_id, block = pending.popleft()
            indices = partitions[pass_id][block]
            if not odd(indices):
                continue
            while indices.size > 1:
                middle = indices.size // 2
                indices = indices[:middle] if odd(indices[:middle]) else indices[middle:]
            fixed = int(indices[0])
            differences[fixed] = 0
            for previous in range(current + 1):
                if previous != pass_id:
                    pending.appendleft((previous, int(lookup[previous][fixed])))
        block_size *= 2
    return Reconciliation(a ^ differences, parity_bits, int(np.count_nonzero(differences)))


def toeplitz_hash(bits: ArrayLike, diagonals: ArrayLike, length: int) -> NDArray[np.uint8]:
    """Multiply over GF(2), with matrix entry T[i, j] = seed[n - 1 + i - j]."""
    source, seed = _bit_vector(bits), _bit_vector(diagonals)
    if length < 0 or seed.size != max(0, source.size + length - 1):
        raise ValueError("Toeplitz seed length must equal input length + output length - 1")
    packed_source = int.from_bytes(np.packbits(source[::-1], bitorder="little"), "little")
    packed_seed = int.from_bytes(np.packbits(seed, bitorder="little"), "little")
    return np.fromiter(
        (((packed_seed >> i) & packed_source).bit_count() % 2 for i in range(length)),
        dtype=np.uint8, count=length,
    )


@dataclass(frozen=True)
class ProcessedKey:
    qber: float | None
    raw_bits: int
    public_bits: int
    parity_bits: int
    verification_bits: int
    residual_errors: int | None
    verified: bool
    alice: NDArray[np.uint8]
    bob: NDArray[np.uint8]


def postprocess(
    sifted: SiftedKey, entropy_per_bit: float, rng: Generator, *, verification_bits: int = 32,
) -> ProcessedKey:
    """Discard disclosed bits, verify reconciliation and compress the remainder."""
    if not 0 <= entropy_per_bit <= 1 or verification_bits <= 0:
        raise ValueError("provide an entropy fraction in [0, 1] and a positive tag length")
    alice, bob = sifted.alice[~sifted.disclosed], sifted.bob[~sifted.disclosed]
    qber = sifted.public_qber
    public_bits = int(np.count_nonzero(sifted.disclosed))
    empty = np.empty(0, dtype=np.uint8)
    if qber is None or not alice.size:
        return ProcessedKey(qber, alice.size, public_bits, 0, 0, None, False, empty, empty.copy())

    corrected = cascade_reconcile(alice, bob, qber, rng)
    tag_seed = rng.integers(0, 2, alice.size + verification_bits - 1, dtype=np.uint8)
    verified = np.array_equal(toeplitz_hash(alice, tag_seed, verification_bits),
                              toeplitz_hash(corrected.corrected, tag_seed, verification_bits))
    length = max(0, floor(alice.size * entropy_per_bit) - corrected.parity_bits - verification_bits)
    alice_key, bob_key = empty, empty.copy()
    if verified and length:
        seed = rng.integers(0, 2, alice.size + length - 1, dtype=np.uint8)
        alice_key = toeplitz_hash(alice, seed, length)
        bob_key = toeplitz_hash(corrected.corrected, seed, length)
    return ProcessedKey(qber, alice.size, public_bits, corrected.parity_bits, verification_bits,
                        corrected.residual_errors, bool(verified), alice_key, bob_key)
