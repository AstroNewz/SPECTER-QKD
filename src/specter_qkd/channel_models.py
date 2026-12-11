"""Polarization transport and gated threshold detection."""

from dataclasses import dataclass
from math import ceil, expm1, hypot, isfinite

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray


def _check_distance(km: float) -> None:
    if not isfinite(km) or km < 0:
        raise ValueError("distance must be finite and nonnegative")


@dataclass(frozen=True)
class Fiber:
    attenuation_db_per_km: float = 0.20
    coupling_loss_db: float = 1.0

    def __post_init__(self) -> None:
        losses = (self.attenuation_db_per_km, self.coupling_loss_db)
        if any(not isfinite(loss) or loss < 0 for loss in losses):
            raise ValueError("fiber losses must be finite and nonnegative")

    def transmittance(self, km: float) -> float:
        _check_distance(km)
        return 10 ** (-(self.coupling_loss_db + km * self.attenuation_db_per_km) / 10)


@dataclass(frozen=True)
class FreeSpace:
    beam_waist_m: float = 0.025
    divergence_rad: float = 20e-6
    receiver_radius_m: float = 0.15
    extinction_db_per_km: float = 0.08
    coupling_loss_db: float = 1.0

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in vars(self).values()):
            raise ValueError("free-space parameters must be finite")
        if min(self.beam_waist_m, self.receiver_radius_m) <= 0:
            raise ValueError("beam waist and aperture radius must be positive")
        if min(self.divergence_rad, self.extinction_db_per_km, self.coupling_loss_db) < 0:
            raise ValueError("divergence and losses must be nonnegative")

    def transmittance(self, km: float) -> float:
        _check_distance(km)
        spot_m = hypot(self.beam_waist_m, km * 1000 * self.divergence_rad)
        capture = -expm1(-2 * (self.receiver_radius_m / spot_m) ** 2)
        optical_loss = self.coupling_loss_db + km * self.extinction_db_per_km
        return capture * 10 ** (-optical_loss / 10)


@dataclass(frozen=True)
class ThermalProfile:
    """Slow retardance with two optional heating excursions over a trace."""

    offset_rad: float = 0.055
    wander_rad: float = 0.105
    excursion_rad: float = 0.0

    def retardance(self, gates: int, rng: Generator) -> NDArray[np.float64]:
        t = (np.arange(gates) + 0.5) / gates
        phase = rng.uniform(0, 2 * np.pi, size=2)
        retardance = self.offset_rad + self.wander_rad * (
            np.sin(2 * np.pi * t + phase[0]) + 0.35 * np.sin(6 * np.pi * t + phase[1])
        )
        if self.excursion_rad:
            centers = rng.uniform([0.20, 0.60], [0.40, 0.82])
            widths = rng.uniform(0.045, 0.082, size=2)
            heights = self.excursion_rad * rng.uniform(0.78, 1.15, size=2)
            for center, width, height in zip(centers, widths, heights):
                retardance += height * np.exp(-0.5 * ((t - center) / width) ** 2)
        return retardance


def analyzer_overlap(
    input_angle: NDArray[np.float64],
    output_angle: NDArray[np.float64],
    retardance: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Stokes overlap after a rotation about a fixed birefringence axis."""
    axis_angle = 0.62
    rotation = np.cos(2 * retardance)
    direct = np.cos(2 * (input_angle - output_angle))
    axial = np.cos(2 * input_angle - axis_angle) * np.cos(2 * output_angle - axis_angle)
    return rotation * direct + (1 - rotation) * axial


@dataclass(frozen=True)
class Detector:
    """Two gated detectors with independent nonparalyzable hold-off."""

    efficiency: float = 0.72
    dark_probability: float = 1.5e-5
    dead_time_s: float = 40e-9
    gate_hz: float = 100e6

    def __post_init__(self) -> None:
        if not (0 <= self.efficiency <= 1 and 0 <= self.dark_probability <= 1):
            raise ValueError("efficiency and dark probability must be in [0, 1]")
        if not isfinite(self.dead_time_s) or self.dead_time_s < 0:
            raise ValueError("dead time must be finite and nonnegative")
        if not isfinite(self.gate_hz) or self.gate_hz <= 0:
            raise ValueError("gate frequency must be finite and positive")

    def record(
        self,
        incident: NDArray[np.int8],
        rng: Generator,
        blinded: NDArray[np.bool_] | None = None,
        double_arrivals: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.int8]:
        """Record candidate bits, with -1 marking an empty gate."""
        zeros = incident == 0
        ones = incident == 1
        if double_arrivals is not None:
            zeros |= double_arrivals
            ones |= double_arrivals
        if self.dark_probability:
            dark_zero = rng.random(incident.size) < self.dark_probability
            dark_one = rng.random(incident.size) < self.dark_probability
            if blinded is not None:
                dark_zero &= ~blinded
                dark_one &= ~blinded
            zeros |= dark_zero
            ones |= dark_one

        holdoff = ceil(self.dead_time_s * self.gate_hz)
        if holdoff <= 1:
            recorded = np.where(zeros, 0, np.where(ones, 1, -1)).astype(np.int8)
            double_click = zeros & ones
            recorded[double_click] = rng.integers(0, 2, double_click.sum(), dtype=np.int8)
            return recorded

        recorded = np.full(incident.size, -1, dtype=np.int8)
        ready_zero = ready_one = 0
        for gate in np.flatnonzero(zeros | ones).tolist():
            click_zero = zeros[gate] and gate >= ready_zero
            click_one = ones[gate] and gate >= ready_one
            if click_zero:
                ready_zero = gate + holdoff
            if click_one:
                ready_one = gate + holdoff
            if click_zero and click_one:
                recorded[gate] = rng.integers(0, 2)
            elif click_zero or click_one:
                recorded[gate] = int(click_one)
        return recorded


@dataclass(frozen=True)
class Channel:
    path: Fiber | FreeSpace = Fiber()
    detector: Detector = Detector()
    thermal: ThermalProfile = ThermalProfile()
