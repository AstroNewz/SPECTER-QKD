"""Stochastic Eve models for detector and decoy-state diagnostics."""

from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray


class AttackKind(str, Enum):
    NONE = "none"
    INTERCEPT_RESEND = "intercept_resend"
    PNS = "pns"
    BLINDING = "blinding"


@dataclass(frozen=True)
class Attack:
    kind: AttackKind = AttackKind.NONE
    coverage: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", AttackKind(self.kind))
        if not 0 <= self.coverage <= 1:
            raise ValueError("attack coverage must be in [0, 1]")

    def selection(self, gates: int, rng: Generator) -> NDArray[np.bool_]:
        return rng.random(gates) < self.coverage


def intercept_resend(
    bits: NDArray[np.int8],
    bases: NDArray[np.int8],
    photons: NDArray[np.int64],
    selected: NDArray[np.bool_],
    rng: Generator,
) -> tuple[NDArray[np.int8], NDArray[np.int8], NDArray[np.int64]]:
    intercepted = selected & (photons > 0)
    eve_basis = rng.integers(0, 2, intercepted.sum(), dtype=np.int8)
    wrong_basis = eve_basis != bases[intercepted]
    prepared_bit = bits.copy()
    prepared_basis = bases.copy()
    prepared_bit[intercepted] ^= wrong_basis & (rng.random(eve_basis.size) < 0.5)
    prepared_basis[intercepted] = eve_basis
    forwarded = np.where(intercepted, 1, photons)
    return prepared_bit, prepared_basis, forwarded


def pns_forwarding(
    photons: NDArray[np.int64],
    selected: NDArray[np.bool_],
    transmittance: float,
    rng: Generator,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Keep one photon from tagged pulses and favor them in forwarding."""
    single = selected & (photons == 1)
    tagged = selected & (photons > 1)
    forwarded = photons.copy()
    forwarded[single] = rng.random(single.sum()) < 0.08
    forwarded[tagged] -= 1
    transmission = np.full(photons.size, transmittance)
    transmission[tagged] = min(1.0, 3 * transmittance)
    return forwarded, transmission


def apply_blinding_response(
    incident: NDArray[np.int8],
    settings: NDArray[np.int8],
    selected: NDArray[np.bool_],
    emitted: NDArray[np.bool_],
    ideal_bits: NDArray[np.int8],
    single_detection: float,
    rng: Generator,
) -> None:
    """Substitute a setting-selective click response on blinded gates."""
    settings = settings[selected]
    response = single_detection * np.where(settings == 0, 0.90, 0.18)
    clicks = emitted[selected] & (rng.random(settings.size) < response)
    reported = ideal_bits[selected] ^ (rng.random(settings.size) < 0.025)
    incident[selected] = np.where(clicks, reported, -1)
