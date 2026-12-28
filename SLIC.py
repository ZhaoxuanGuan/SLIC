"""SLIC: Stress Likelihood Inversion by Coulomb Failure Criticality.

Self-contained Python/Numba implementation providing:
  - Focal-mechanism catalog I/O and validation (`FocalMechanismCatalog`, `read_input_dat`)
  - Exact two-stage (5 deg -> 1 deg) and one-stage stress-tensor grid search (`invert`)
  - Shared-coarse and grouped-refinement nonparametric event bootstrapping (`bootstrap`)
  - Command-line interface (`python SLIC.py`)
"""
from __future__ import annotations

import os

for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

_cache_root = (
    os.environ.get("LOCALAPPDATA")
    or os.environ.get("TMPDIR")
    or os.environ.get("TEMP")
)
if _cache_root:
    os.environ.setdefault(
        "NUMBA_CACHE_DIR", os.path.join(_cache_root, "SLIC_numba_cache")
    )

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import math
import multiprocessing as mp
from pathlib import Path
import time
from typing import Iterable

import numpy as np
import pandas as pd
from numba import get_num_threads, njit, prange, set_num_threads

TINY = 1.0e-12

__all__ = [
    "SLICConfig",
    "FocalMechanismCatalog",
    "PreparedCatalog",
    "SLICResult",
    "BootstrapResult",
    "prepare_catalog",
    "read_input_dat",
    "invert",
    "bootstrap",
]


@dataclass(frozen=True)
class SLICConfig:
    """Configuration controlling a SLIC stress inversion run."""

    friction_mu: float = 0.6
    perturbation_draws: int = 100
    random_seed: int = 20251201
    mechanism_uncertainty_deg: float | None = None
    default_mechanism_uncertainty_deg: float = 10.0
    minimum_mechanism_uncertainty_deg: float = 0.0
    maximum_mechanism_uncertainty_deg: float = 50.0
    search_mode: str = "two_stage"
    one_stage_angle_step_deg: float = 5.0
    one_stage_phi_step: float = 0.1
    coarse_angle_step_deg: float = 5.0
    coarse_phi_step: float = 0.1
    refine_angle_half_width_deg: float = 5.0
    refine_phi_half_width: float = 0.1
    refine_angle_step_deg: float = 1.0
    refine_phi_step: float = 0.01
    grid_dtype: str = "float32"
    rounding_decimals: int = 6
    numba_threads: int = 0

    def validate(self) -> "SLICConfig":
        for name, value in asdict(self).items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        for name in (
            "perturbation_draws",
            "random_seed",
            "rounding_decimals",
            "numba_threads",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")
        if str(self.search_mode).strip().lower() not in {"one_stage", "two_stage"}:
            raise ValueError("search_mode must be 'one_stage' or 'two_stage'.")
        if float(self.friction_mu) < 0.0:
            raise ValueError("friction_mu must be nonnegative.")
        if int(self.perturbation_draws) < 1:
            raise ValueError("perturbation_draws must be at least 1.")
        if str(self.grid_dtype) not in {"float32", "float64"}:
            raise ValueError("grid_dtype must be 'float32' or 'float64'.")
        for name in (
            "one_stage_angle_step_deg",
            "one_stage_phi_step",
            "coarse_angle_step_deg",
            "coarse_phi_step",
            "refine_angle_step_deg",
            "refine_phi_step",
        ):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be positive.")
        for name in ("refine_angle_half_width_deg", "refine_phi_half_width"):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} cannot be negative.")
        lo = float(self.minimum_mechanism_uncertainty_deg)
        default = float(self.default_mechanism_uncertainty_deg)
        hi = float(self.maximum_mechanism_uncertainty_deg)
        if not 0.0 <= lo <= default <= hi <= 90.0:
            raise ValueError(
                "Uncertainty bounds must satisfy 0 <= minimum <= default <= maximum <= 90 deg."
            )
        if self.mechanism_uncertainty_deg is not None:
            val = float(self.mechanism_uncertainty_deg)
            if not lo <= val <= hi:
                raise ValueError("mechanism_uncertainty_deg is outside configured bounds.")
        return self

    def resolved_numba_threads(self) -> int:
        """Resolve ``numba_threads == 0`` automatically to 80% of available CPU cores."""
        requested = int(self.numba_threads)
        try:
            available = max(1, int(len(os.sched_getaffinity(0))))
        except (AttributeError, OSError):
            available = max(1, int(os.cpu_count() or 1))
        if requested == 0:
            return max(1, int(available * 0.80))
        return min(requested, available)

    def to_dict(self) -> dict:
        return asdict(self)


def wrap_360(angle):
    value = np.mod(angle, 360.0)
    return float(value) if np.isscalar(angle) else value


def wrap_180(angle):
    value = (np.asarray(angle) + 180.0) % 360.0 - 180.0
    return float(value) if np.isscalar(angle) else value


def strike_dip_to_normal(strike_deg: float, dip_deg: float) -> np.ndarray:
    """Upward-pointing unit fault normal in NED coordinates."""
    strike, dip = np.deg2rad([strike_deg, dip_deg])
    normal = np.array(
        [-np.sin(dip) * np.sin(strike), np.sin(dip) * np.cos(strike), -np.cos(dip)],
        dtype=np.float64,
    )
    return normal / np.linalg.norm(normal)


def strike_vector(strike_deg: float) -> np.ndarray:
    strike = math.radians(float(strike_deg))
    return np.array([math.cos(strike), math.sin(strike), 0.0], dtype=np.float64)


def dip_vector(strike_deg: float, dip_deg: float) -> np.ndarray:
    direction = np.cross(
        strike_dip_to_normal(strike_deg, dip_deg), strike_vector(strike_deg)
    )
    direction /= np.linalg.norm(direction)
    return -direction if direction[2] > 0.0 else direction


def strike_dip_rake_to_vectors(
    strike_deg: float, dip_deg: float, rake_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    normal = strike_dip_to_normal(strike_deg, dip_deg)
    rake = math.radians(float(rake_deg))
    slip = (
        math.cos(rake) * strike_vector(strike_deg)
        + math.sin(rake) * dip_vector(strike_deg, dip_deg)
    )
    return (normal, slip / np.linalg.norm(slip))


def vectors_to_sdr(
    normal_in: np.ndarray, slip_in: np.ndarray
) -> tuple[float, float, float]:
    normal = np.asarray(normal_in, dtype=np.float64).copy()
    slip = np.asarray(slip_in, dtype=np.float64).copy()
    if np.linalg.norm(normal) <= TINY or np.linalg.norm(slip) <= TINY:
        raise ValueError("Normal and slip vectors must be nonzero.")
    normal /= np.linalg.norm(normal)
    slip /= np.linalg.norm(slip)
    if normal[2] > 0.0:
        normal, slip = (-normal, -slip)
    strike = math.degrees(math.atan2(-normal[0], normal[1])) % 360.0
    dip = math.degrees(math.acos(float(np.clip(-normal[2], -1.0, 1.0))))
    rake = math.degrees(
        math.atan2(
            float(np.dot(slip, dip_vector(strike, dip))),
            float(np.dot(slip, strike_vector(strike))),
        )
    )
    return (float(strike), float(dip), float(wrap_180(rake)))


def auxiliary_plane(
    strike_deg: float, dip_deg: float, rake_deg: float
) -> tuple[float, float, float]:
    normal, slip = strike_dip_rake_to_vectors(strike_deg, dip_deg, rake_deg)
    return vectors_to_sdr(slip, normal)


def euler_basis(a1_deg: float, a2_deg: float, a3_deg: float) -> np.ndarray:
    """Principal-stress eigenvector matrix [sigma1, sigma2, sigma3] from Euler angles."""
    a1, a2, a3 = np.deg2rad([a1_deg, a2_deg, a3_deg])
    c1, s1 = (math.cos(a1), math.sin(a1))
    c2, s2 = (math.cos(a2), math.sin(a2))
    c3, s3 = (math.cos(a3), math.sin(a3))
    axis1 = np.array([c1 * c3 - s1 * c2 * s3, s1 * c3 + c1 * c2 * s3, s2 * s3])
    axis2 = np.array([-c1 * s3 - s1 * c2 * c3, -s1 * s3 + c1 * c2 * c3, s2 * c3])
    axis3 = np.array([s1 * s2, -c1 * s2, c2])
    return np.column_stack((axis1, axis2, axis3)).astype(np.float64)


def basis_phi_to_tensor(basis: np.ndarray, phi: float) -> np.ndarray:
    """Normalized reduced stress tensor with S1 = 1, S2 = 2*Phi - 1, S3 = -1."""
    basis = np.asarray(basis, dtype=np.float64)
    return basis @ np.diag([1.0, 2.0 * float(phi) - 1.0, -1.0]) @ basis.T


def vector_to_azimuth_plunge(vector: np.ndarray) -> tuple[float, float]:
    vector = np.asarray(vector, dtype=np.float64).copy().ravel()
    if np.linalg.norm(vector) <= TINY:
        return (float("nan"), float("nan"))
    if vector[2] > 0.0:
        vector = -vector
    vector /= np.linalg.norm(vector)
    plunge = math.degrees(math.asin(float(-vector[2])))
    if plunge > 89.999999:
        return (0.0, float(plunge))
    azimuth = math.degrees(math.atan2(vector[1], vector[0])) % 360.0
    if abs(plunge) < 1.0e-8 and azimuth >= 180.0:
        azimuth -= 180.0
    return (float(azimuth), float(plunge))


def canonicalize_basis(basis: np.ndarray) -> np.ndarray:
    basis = np.asarray(basis, dtype=np.float64).copy()
    for column in range(3):
        vector = basis[:, column]
        if vector[2] > 0.0:
            basis[:, column] = -vector
        elif abs(vector[2]) < TINY:
            azimuth, _ = vector_to_azimuth_plunge(vector)
            if azimuth >= 180.0:
                basis[:, column] = -vector
    if np.linalg.det(basis) < 0.0:
        basis[:, 2] *= -1.0
    return basis


def rotation_angle_deg(rotation: np.ndarray) -> float:
    value = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(value)))


def align_basis_signs(basis: np.ndarray, reference: np.ndarray) -> np.ndarray:
    options = (
        np.diag([1.0, 1.0, 1.0]),
        np.diag([-1.0, -1.0, 1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([1.0, -1.0, -1.0]),
    )
    best = np.asarray(basis, dtype=np.float64).copy()
    best_angle = float("inf")
    for signs in options:
        candidate = basis @ signs
        angle = rotation_angle_deg(candidate @ reference.T)
        if angle < best_angle:
            best_angle = angle
            best = candidate
    return best


def _degenerate_expected_kagan_deg(
    unique_axis: np.ndarray,
    unique_col: int,
    reference: np.ndarray,
    n_angles: int = 720,
) -> float:
    """Expected 3D Kagan angle averaged uniformly over rotations in the degenerate plane."""
    u = np.asarray(unique_axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    if u[2] > 0.0:
        u = -u
    elif abs(u[2]) < TINY:
        azimuth, _ = vector_to_azimuth_plunge(u)
        if azimuth >= 180.0:
            u = -u

    ref_cols = (1, 2, 0) if unique_col == 0 else (0, 1, 2)
    t1 = None
    for col in ref_cols:
        cand = reference[:, col] - np.dot(reference[:, col], u) * u
        norm_c = float(np.linalg.norm(cand))
        if norm_c > 1.0e-6:
            t1 = cand / norm_c
            break
    if t1 is None:
        fallback = (
            np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        )
        t1 = fallback - np.dot(fallback, u) * u
        t1 /= np.linalg.norm(t1)
    t2 = np.cross(u, t1)
    t2 /= np.linalg.norm(t2)

    gammas = (np.arange(n_angles, dtype=np.float64) + 0.5) * (np.pi / n_angles)
    cg = np.cos(gammas)
    sg = np.sin(gammas)
    e_a = cg[:, None] * t1[None, :] + sg[:, None] * t2[None, :]
    e_b = -sg[:, None] * t1[None, :] + cg[:, None] * t2[None, :]

    if unique_col == 0:
        d0 = np.broadcast_to(np.dot(u, reference[:, 0]), (n_angles,))
        d1 = e_a @ reference[:, 1]
        d2 = e_b @ reference[:, 2]
    else:
        d0 = e_a @ reference[:, 0]
        d1 = e_b @ reference[:, 1]
        d2 = np.broadcast_to(np.dot(u, reference[:, 2]), (n_angles,))

    max_tr = np.maximum.reduce(
        [d0 + d1 + d2, -d0 - d1 + d2, -d0 + d1 - d2, d0 - d1 - d2]
    )
    angles_deg = np.degrees(np.arccos(np.clip((max_tr - 1.0) / 2.0, -1.0, 1.0)))
    return float(np.mean(angles_deg))


def basis_rotation_angle_deg(
    basis: np.ndarray, reference: np.ndarray, *, phi_est: float | None = None
) -> float:
    """Minimum 3D Kagan rotation angle (degrees); uniform expectation at Phi = 0 or 1."""
    basis = canonicalize_basis(basis)
    reference = canonicalize_basis(reference)
    if phi_est is not None:
        phi_val = float(phi_est)
        if phi_val <= 1.0e-9:
            return _degenerate_expected_kagan_deg(basis[:, 0], 0, reference)
        if phi_val >= 1.0 - 1.0e-9:
            return _degenerate_expected_kagan_deg(basis[:, 2], 2, reference)
    aligned = align_basis_signs(basis, reference)
    return rotation_angle_deg(aligned @ reference.T)


def axis_angle_deg(axis: np.ndarray, reference: np.ndarray) -> float:
    cosine = abs(float(np.dot(axis, reference)))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def optimal_failure_point(friction_mu: float) -> tuple[float, float]:
    """Normalized optimal Coulomb traction coordinates (sigma_c, tau_c)."""
    scale = math.sqrt(1.0 + float(friction_mu) ** 2)
    return (-float(friction_mu) / scale, 1.0 / scale)


def failure_criticality(sigma_n, tau, friction_mu: float):
    """Dimensionless Coulomb failure criticality C in [0, 1]."""
    sigma_c, tau_c = optimal_failure_point(friction_mu)
    distance = np.sqrt(
        (np.asarray(sigma_n) - sigma_c) ** 2 + (np.asarray(tau) - tau_c) ** 2
    )
    distance_max = math.sqrt((1.0 - sigma_c) ** 2 + tau_c ** 2)
    return np.clip(1.0 - distance / distance_max, 0.0, 1.0)


def _array(values: Iterable, *, dtype=np.float64) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(list(values), dtype=dtype))


@dataclass(frozen=True)
class FocalMechanismCatalog:
    """Validated collection of double-couple focal mechanisms with both nodal planes."""

    s1: np.ndarray
    d1: np.ndarray
    r1: np.ndarray
    s2: np.ndarray
    d2: np.ndarray
    r2: np.ndarray
    uncertainty_deg: np.ndarray
    weights: np.ndarray
    event_id: np.ndarray

    @property
    def size(self) -> int:
        return int(self.s1.size)

    @classmethod
    def from_single_planes(
        cls,
        strike: Iterable,
        dip: Iterable,
        rake: Iterable,
        *,
        uncertainty_deg: Iterable | float | None = None,
        weights: Iterable | float | None = None,
        event_id: Iterable | None = None,
    ) -> "FocalMechanismCatalog":
        s1 = _array(strike)
        d1 = _array(dip)
        r1 = _array(rake)
        if not s1.size == d1.size == r1.size:
            raise ValueError("strike, dip, and rake must have the same length.")
        if not s1.size:
            raise ValueError("The focal-mechanism catalogue cannot be empty.")
        conjugates = np.asarray(
            [auxiliary_plane(float(s), float(d), float(r)) for s, d, r in zip(s1, d1, r1)],
            dtype=np.float64,
        )
        return cls.from_nodal_planes(
            s1, d1, r1,
            conjugates[:, 0], conjugates[:, 1], conjugates[:, 2],
            uncertainty_deg=uncertainty_deg, weights=weights, event_id=event_id,
        )

    @classmethod
    def from_nodal_planes(
        cls,
        s1: Iterable,
        d1: Iterable,
        r1: Iterable,
        s2: Iterable,
        d2: Iterable,
        r2: Iterable,
        *,
        uncertainty_deg: Iterable | float | None = None,
        weights: Iterable | float | None = None,
        event_id: Iterable | None = None,
    ) -> "FocalMechanismCatalog":
        arrays = [_array(values) for values in (s1, d1, r1, s2, d2, r2)]
        if len({a.size for a in arrays}) != 1 or not arrays[0].size:
            raise ValueError("All nodal-plane columns must have one equal, nonzero length.")
        n_events = int(arrays[0].size)

        def expand(value, default, dtype=np.float64):
            if value is None:
                return np.full(n_events, default, dtype=dtype)
            if np.isscalar(value):
                return np.full(n_events, value, dtype=dtype)
            result = np.asarray(list(value), dtype=dtype)
            if result.size != n_events:
                raise ValueError("Optional catalogue columns must match event count.")
            return np.ascontiguousarray(result)

        ids = (
            np.arange(1, n_events + 1, dtype=np.int64).astype(object)
            if event_id is None
            else np.asarray(list(event_id), dtype=object)
        )
        if ids.size != n_events:
            raise ValueError("event_id must match event count.")
        catalog = cls(
            s1=np.ascontiguousarray(wrap_360(arrays[0])),
            d1=arrays[1],
            r1=np.ascontiguousarray(wrap_180(arrays[2])),
            s2=np.ascontiguousarray(wrap_360(arrays[3])),
            d2=arrays[4],
            r2=np.ascontiguousarray(wrap_180(arrays[5])),
            uncertainty_deg=expand(uncertainty_deg, np.nan),
            weights=expand(weights, 1.0),
            event_id=np.ascontiguousarray(ids),
        )
        catalog.validate()
        return catalog

    def validate(self) -> None:
        if self.size < 1:
            raise ValueError("The focal-mechanism catalogue cannot be empty.")
        data = np.column_stack((self.s1, self.d1, self.r1, self.s2, self.d2, self.r2))
        if not np.all(np.isfinite(data)):
            raise ValueError("Nodal-plane angles must be finite.")
        if np.any((self.d1 < 0.0) | (self.d1 > 90.0)) or np.any(
            (self.d2 < 0.0) | (self.d2 > 90.0)
        ):
            raise ValueError("Dip angles must lie within [0, 90] degrees.")
        if np.any(~np.isfinite(self.weights)) or np.any(self.weights <= 0.0):
            raise ValueError("Event weights must be finite and positive.")

    def subset(self, indices: np.ndarray) -> "FocalMechanismCatalog":
        indices = np.asarray(indices, dtype=np.int64)
        return FocalMechanismCatalog(
            **{
                name: np.ascontiguousarray(getattr(self, name)[indices])
                for name in (
                    "s1", "d1", "r1", "s2", "d2", "r2",
                    "uncertainty_deg", "weights", "event_id",
                )
            }
        )


@dataclass(frozen=True)
class PreparedCatalog:
    """Precomputed float64 nodal-plane geometry arrays ready for Numba kernels."""

    n1: np.ndarray
    n2: np.ndarray
    strike1: np.ndarray
    dip1: np.ndarray
    strike2: np.ndarray
    dip2: np.ndarray
    cos_rake1: np.ndarray
    sin_rake1: np.ndarray
    cos_rake2: np.ndarray
    sin_rake2: np.ndarray
    weights: np.ndarray
    weight_sum: float
    eq6: np.ndarray
    uncertainty_deg: np.ndarray
    event_id: np.ndarray


def prepare_catalog(
    catalog: FocalMechanismCatalog, config: SLICConfig
) -> PreparedCatalog:
    config.validate()
    catalog.validate()
    eq6 = np.round(
        np.column_stack(
            (catalog.s1, catalog.d1, catalog.r1, catalog.s2, catalog.d2, catalog.r2)
        ),
        int(config.rounding_decimals),
    ).astype(np.float64)
    uncertainty = np.asarray(catalog.uncertainty_deg, dtype=np.float64).copy()
    uncertainty[~np.isfinite(uncertainty)] = config.default_mechanism_uncertainty_deg
    uncertainty = np.clip(
        uncertainty,
        config.minimum_mechanism_uncertainty_deg,
        config.maximum_mechanism_uncertainty_deg,
    )
    uncertainty = np.round(uncertainty, int(config.rounding_decimals))

    def plane_arrays(strike_deg, dip_deg, rake_deg):
        strike, dip, rake = np.deg2rad(
            np.column_stack((strike_deg, dip_deg, rake_deg))
        ).T
        cs, ss = (np.cos(strike), np.sin(strike))
        cd, sd = (np.cos(dip), np.sin(dip))
        normal = np.stack((-sd * ss, sd * cs, -cd), axis=1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        strike_v = np.stack((cs, ss, np.zeros_like(cs)), axis=1)
        dip_v = np.stack((ss * cd, -cs * cd, -sd), axis=1)
        return (normal, strike_v, dip_v, np.cos(rake), np.sin(rake))

    p1 = plane_arrays(eq6[:, 0], eq6[:, 1], eq6[:, 2])
    p2 = plane_arrays(eq6[:, 3], eq6[:, 4], eq6[:, 5])
    f64 = lambda v: np.ascontiguousarray(v, dtype=np.float64)
    weights = np.ascontiguousarray(catalog.weights, dtype=np.float64)
    weights = weights / np.max(weights)
    return PreparedCatalog(
        n1=f64(p1[0]), n2=f64(p2[0]),
        strike1=f64(p1[1]), dip1=f64(p1[2]),
        strike2=f64(p2[1]), dip2=f64(p2[2]),
        cos_rake1=f64(p1[3]), sin_rake1=f64(p1[4]),
        cos_rake2=f64(p2[3]), sin_rake2=f64(p2[4]),
        weights=weights, weight_sum=float(weights.sum()),
        eq6=np.ascontiguousarray(eq6),
        uncertainty_deg=np.ascontiguousarray(uncertainty),
        event_id=np.ascontiguousarray(catalog.event_id),
    )


def read_input_dat(path: str | Path) -> FocalMechanismCatalog:
    """Read headerless whitespace-delimited file (3, 4, 6, or 7 numeric columns)."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {path}. Pass --input <path> or place input.dat beside SLIC.py."
        )
    try:
        values = np.loadtxt(path, dtype=np.float64, comments="#", ndmin=2)
    except ValueError as exc:
        raise ValueError(
            "Input file must be a headerless whitespace-delimited numeric table "
            "with 3, 4, 6, or 7 columns."
        ) from exc
    if values.shape[0] < 1 or values.shape[1] not in (3, 4, 6, 7):
        raise ValueError(
            f"Input file must have 3, 4, 6, or 7 columns; found shape {values.shape}."
        )
    ids = np.arange(1, values.shape[0] + 1)
    if values.shape[1] == 3:
        return FocalMechanismCatalog.from_single_planes(
            values[:, 0], values[:, 1], values[:, 2], event_id=ids
        )
    if values.shape[1] == 4:
        return FocalMechanismCatalog.from_single_planes(
            values[:, 0], values[:, 1], values[:, 2],
            uncertainty_deg=values[:, 3], event_id=ids,
        )
    if values.shape[1] == 6:
        return FocalMechanismCatalog.from_nodal_planes(
            values[:, 0], values[:, 1], values[:, 2],
            values[:, 3], values[:, 4], values[:, 5], event_id=ids,
        )
    return FocalMechanismCatalog.from_nodal_planes(
        values[:, 0], values[:, 1], values[:, 2],
        values[:, 3], values[:, 4], values[:, 5],
        uncertainty_deg=values[:, 6], event_id=ids,
    )


@dataclass(frozen=True)
class SLICResult:
    """Estimated stress tensor, principal axes, and per-event diagnostics."""

    sigma1_azimuth_deg: float
    sigma1_plunge_deg: float
    sigma2_azimuth_deg: float
    sigma2_plunge_deg: float
    sigma3_azimuth_deg: float
    sigma3_plunge_deg: float
    phi: float
    objective: float
    friction_mu: float
    search_mode: str
    a1_deg: float
    a2_deg: float
    a3_deg: float
    coarse_a1_deg: float | None
    coarse_a2_deg: float | None
    coarse_a3_deg: float | None
    coarse_phi: float | None
    mechanism_uncertainty_deg: float
    uncertainty_mode: str
    perturbation_draws: int
    perturbation_seed: int
    basis: np.ndarray
    event_id: np.ndarray
    plane1_weight: np.ndarray
    plane2_weight: np.ndarray
    direction_score1: np.ndarray
    direction_score2: np.ndarray
    mean_criticality1: np.ndarray
    mean_criticality2: np.ndarray
    event_log_likelihood: np.ndarray

    def to_dict(self) -> dict:
        return {
            "sigma1_azimuth_deg": float(self.sigma1_azimuth_deg),
            "sigma1_plunge_deg": float(self.sigma1_plunge_deg),
            "sigma2_azimuth_deg": float(self.sigma2_azimuth_deg),
            "sigma2_plunge_deg": float(self.sigma2_plunge_deg),
            "sigma3_azimuth_deg": float(self.sigma3_azimuth_deg),
            "sigma3_plunge_deg": float(self.sigma3_plunge_deg),
            "Phi": float(self.phi),
            "objective": float(self.objective),
            "friction_mu": float(self.friction_mu),
            "search_mode": self.search_mode,
            "a1_deg": float(self.a1_deg),
            "a2_deg": float(self.a2_deg),
            "a3_deg": float(self.a3_deg),
            "coarse_a1_deg": None if self.coarse_a1_deg is None else float(self.coarse_a1_deg),
            "coarse_a2_deg": None if self.coarse_a2_deg is None else float(self.coarse_a2_deg),
            "coarse_a3_deg": None if self.coarse_a3_deg is None else float(self.coarse_a3_deg),
            "coarse_Phi": None if self.coarse_phi is None else float(self.coarse_phi),
            "mechanism_uncertainty_deg": float(self.mechanism_uncertainty_deg),
            "uncertainty_mode": self.uncertainty_mode,
            "perturbation_draws": int(self.perturbation_draws),
            "perturbation_seed": int(self.perturbation_seed),
        }

    def diagnostics_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "event_id": self.event_id,
                "plane1_weight": self.plane1_weight,
                "plane2_weight": self.plane2_weight,
                "direction_score1": self.direction_score1,
                "direction_score2": self.direction_score2,
                "mean_criticality1": self.mean_criticality1,
                "mean_criticality2": self.mean_criticality2,
                "event_log_likelihood": self.event_log_likelihood,
            }
        )


@dataclass(frozen=True)
class BootstrapResult:
    """Container holding optimal solution, bootstrap replicates, and summary table."""

    original: SLICResult
    runs: pd.DataFrame
    summary: pd.DataFrame


def _result_table(results: BootstrapResult) -> pd.DataFrame:
    scalar_columns = [
        "sigma1_azimuth_deg", "sigma1_plunge_deg",
        "sigma2_azimuth_deg", "sigma2_plunge_deg",
        "sigma3_azimuth_deg", "sigma3_plunge_deg",
        "Phi", "objective",
        "a1_deg", "a2_deg", "a3_deg",
        "friction_mu", "mechanism_uncertainty_deg",
        "perturbation_draws", "perturbation_seed",
    ]
    optimal = {col: results.original.to_dict()[col] for col in scalar_columns}
    optimal.update(
        result_type="optimal",
        run_id=0,
        bootstrap_unique_events=np.nan,
        bootstrap_unique_fraction=np.nan,
        rotation_from_optimal_deg=0.0,
        sigma1_axis_angle_deg=0.0,
        sigma2_axis_angle_deg=0.0,
        sigma3_axis_angle_deg=0.0,
    )
    runs = results.runs.rename(
        columns={"rotation_from_original_deg": "rotation_from_optimal_deg"}
    ).copy()
    runs.insert(0, "result_type", "bootstrap")
    ordered = [
        "result_type", "run_id", *scalar_columns,
        "bootstrap_unique_events", "bootstrap_unique_fraction",
        "rotation_from_optimal_deg",
        "sigma1_axis_angle_deg", "sigma2_axis_angle_deg", "sigma3_axis_angle_deg",
    ]
    return pd.concat([pd.DataFrame([optimal]), runs[ordered]], ignore_index=True)[ordered]


def resolve_catalog_uncertainty(
    prepared: PreparedCatalog, config: SLICConfig
) -> tuple[float, str]:
    if config.mechanism_uncertainty_deg is not None:
        return (float(config.mechanism_uncertainty_deg), "explicit configuration")
    values = np.asarray(prepared.uncertainty_deg, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size and np.allclose(finite, finite[0], rtol=0.0, atol=1.0e-9):
        return (float(finite[0]), "common catalogue value")
    return (
        float(config.default_mechanism_uncertainty_deg),
        "default because event uncertainties are not common",
    )


def make_perturbation_ensemble(
    prepared: PreparedCatalog, config: SLICConfig, *, seed: int | None = None
) -> tuple[np.ndarray, np.ndarray, float, str]:
    """Generate float64 perturbed unit normals for both conjugate nodal planes."""
    draws = int(config.perturbation_draws)
    if draws < 1:
        raise ValueError("perturbation_draws must be at least 1.")
    uncertainty_deg, uncertainty_mode = resolve_catalog_uncertainty(prepared, config)
    rng = np.random.default_rng(int(config.random_seed if seed is None else seed))
    mechanisms = prepared.eq6
    n_events = mechanisms.shape[0]

    strike0, dip0, rake0 = np.deg2rad(mechanisms[:, :3]).T
    normal0 = np.stack(
        (-np.sin(dip0) * np.sin(strike0), np.sin(dip0) * np.cos(strike0), -np.cos(dip0)),
        axis=1,
    )
    strike_v0 = np.stack((np.cos(strike0), np.sin(strike0), np.zeros(n_events)), axis=1)
    dip_v0 = np.stack(
        (np.sin(strike0) * np.cos(dip0), -np.cos(strike0) * np.cos(dip0), -np.sin(dip0)),
        axis=1,
    )
    slip0 = np.cos(rake0)[:, None] * strike_v0 + np.sin(rake0)[:, None] * dip_v0
    sign1 = np.sign(np.sum(-normal0 * -prepared.n1, axis=1))
    sign2 = np.sign(np.sum(slip0 * -prepared.n2, axis=1))
    sign1[sign1 == 0.0] = 1.0
    sign2[sign2 == 0.0] = 1.0

    normals1 = np.empty((n_events, draws, 3), dtype=np.float64)
    normals2 = np.empty((n_events, draws, 3), dtype=np.float64)
    uncertainty = np.full(n_events, uncertainty_deg, dtype=np.float64)

    for draw in range(draws):
        noise = rng.uniform(-uncertainty[:, None], uncertainty[:, None], size=(n_events, 3))
        strike = np.deg2rad(np.mod(mechanisms[:, 0] + noise[:, 0], 360.0))
        dip = np.deg2rad(np.clip(mechanisms[:, 1] + noise[:, 1], 0.0, 90.0))
        rake = np.deg2rad(np.mod(mechanisms[:, 2] + noise[:, 2] + 180.0, 360.0) - 180.0)
        normal = np.stack(
            (-np.sin(dip) * np.sin(strike), np.sin(dip) * np.cos(strike), -np.cos(dip)),
            axis=1,
        )
        strike_v = np.stack((np.cos(strike), np.sin(strike), np.zeros(n_events)), axis=1)
        dip_v = np.stack(
            (np.sin(strike) * np.cos(dip), -np.cos(strike) * np.cos(dip), -np.sin(dip)),
            axis=1,
        )
        slip = np.cos(rake)[:, None] * strike_v + np.sin(rake)[:, None] * dip_v
        normals1[:, draw, :] = sign1[:, None] * -normal
        normals2[:, draw, :] = sign2[:, None] * slip

    return (
        np.ascontiguousarray(normals1),
        np.ascontiguousarray(normals2),
        float(uncertainty_deg),
        uncertainty_mode,
    )


def _grid_dtype(config: SLICConfig):
    return np.float32 if config.grid_dtype == "float32" else np.float64


def _apply_numba_threads(config: SLICConfig) -> None:
    target = config.resolved_numba_threads()
    try:
        if get_num_threads() != target:
            set_num_threads(target)
    except (RuntimeError, ValueError):
        pass


def _inclusive_grid(start: float, stop: float, step: float, dtype) -> np.ndarray:
    step, start, stop = float(step), float(start), float(stop)
    if stop < start:
        return np.array([start], dtype=dtype)
    n_steps = int(math.floor((stop - start) / step + 1.0e-9))
    values = np.clip(start + np.arange(n_steps + 1, dtype=np.float64) * step, start, stop)
    if values.size == 0:
        values = np.array([start], dtype=np.float64)
    return values.astype(dtype)


def _periodic_grid(
    center: float, half_width: float, step: float, period: float, dtype
) -> np.ndarray:
    step, period = float(step), float(period)
    n_half = int(math.floor(float(half_width) / step + 1.0e-9))
    offsets = np.arange(-n_half, n_half + 1, dtype=np.float64) * step
    wrapped = np.mod(round(float(center), 6) + offsets, period)
    wrapped = np.where(np.isclose(wrapped, period, atol=1.0e-9), 0.0, wrapped)
    return np.unique(np.round(wrapped, 9)).astype(dtype)


def full_search_grids(
    angle_step_deg: float, phi_step: float, dtype
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exhaustive 4D grids over a1 in [0, 360), a2 in [0, 90], a3 in [0, 180)."""
    step_a = float(angle_step_deg)
    n1 = max(1, int(math.ceil(360.0 / step_a - 1.0e-9)))
    a1 = np.arange(n1, dtype=np.float64) * step_a
    a1 = a1[a1 < 360.0 - 1.0e-9]
    n3 = max(1, int(math.ceil(180.0 / step_a - 1.0e-9)))
    a3 = np.arange(n3, dtype=np.float64) * step_a
    a3 = a3[a3 < 180.0 - 1.0e-9]
    return (
        a1.astype(dtype),
        _inclusive_grid(0.0, 90.0, step_a, dtype),
        a3.astype(dtype),
        _inclusive_grid(0.0, 1.0, float(phi_step), dtype),
    )


def _clamped_grid(
    center: float, half_width: float, step: float, minimum: float, maximum: float, dtype
) -> np.ndarray:
    center_r = round(float(center), 6)
    return _inclusive_grid(
        max(float(minimum), center_r - float(half_width)),
        min(float(maximum), center_r + float(half_width)),
        float(step),
        dtype,
    )


def refinement_grids(
    coarse: tuple[float, float, float, float], config: SLICConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a1, a2, a3, phi = coarse
    dtype = _grid_dtype(config)
    return (
        _periodic_grid(a1, config.refine_angle_half_width_deg, config.refine_angle_step_deg, 360.0, dtype),
        _clamped_grid(a2, config.refine_angle_half_width_deg, config.refine_angle_step_deg, 0.0, 90.0, dtype),
        _periodic_grid(a3, config.refine_angle_half_width_deg, config.refine_angle_step_deg, 180.0, dtype),
        _clamped_grid(phi, config.refine_phi_half_width, config.refine_phi_step, 0.0, 1.0, dtype),
    )


@njit(cache=True, fastmath=True)
def _eval_orientation_event_ll(
    v11, v12, v13, v21, v22, v23, v31, v32, v33,
    phi_values, original_slip1, original_slip2,
    n1x, n1y, n1z, n2x, n2y, n2z, c_dot1, c_dot2,
    two_sigma_c, two_tau_c, tie_tol, out_ll,
    base_sn1, p1_2sq, a_dot1, ps1_2,
    base_sn2, p2_2sq, a_dot2, ps2_2,
):
    """Fill ``out_ll[event, k]`` with a float32 SIMD inner kernel and float64 accumulation."""
    n_events = original_slip1.shape[0]
    draws = n1x.shape[1]
    n_phi = phi_values.size
    inverse_draws = 1.0 / draws
    zero = np.float32(0.0)
    one = np.float32(1.0)
    half = np.float32(0.5)
    tau_eps = np.float32(1.0e-5)

    for event in range(n_events):
        s1x, s1y, s1z = original_slip1[event, 0], original_slip1[event, 1], original_slip1[event, 2]
        sv1_1 = s1x * v11 + s1y * v12 + s1z * v13
        sv1_2 = s1x * v21 + s1y * v22 + s1z * v23
        sv1_3 = s1x * v31 + s1y * v32 + s1z * v33

        s2x, s2y, s2z = original_slip2[event, 0], original_slip2[event, 1], original_slip2[event, 2]
        sv2_1 = s2x * v11 + s2y * v12 + s2z * v13
        sv2_2 = s2x * v21 + s2y * v22 + s2z * v23
        sv2_3 = s2x * v31 + s2y * v32 + s2z * v33

        for draw in range(draws):
            nx1, ny1, nz1 = n1x[event, draw], n1y[event, draw], n1z[event, draw]
            p1_1 = nx1 * v11 + ny1 * v12 + nz1 * v13
            p1_2 = nx1 * v21 + ny1 * v22 + nz1 * v23
            p1_3 = nx1 * v31 + ny1 * v32 + nz1 * v33
            p1_2sq[draw] = p1_2 * p1_2
            base_sn1[draw] = p1_1 * p1_1 - p1_3 * p1_3
            ps1_2[draw] = p1_2 * sv1_2
            a_dot1[draw] = p1_1 * sv1_1 - p1_3 * sv1_3

            nx2, ny2, nz2 = n2x[event, draw], n2y[event, draw], n2z[event, draw]
            p2_1 = nx2 * v11 + ny2 * v12 + nz2 * v13
            p2_2 = nx2 * v21 + ny2 * v22 + nz2 * v23
            p2_3 = nx2 * v31 + ny2 * v32 + nz2 * v33
            p2_2sq[draw] = p2_2 * p2_2
            base_sn2[draw] = p2_1 * p2_1 - p2_3 * p2_3
            ps2_2[draw] = p2_2 * sv2_2
            a_dot2[draw] = p2_1 * sv2_1 - p2_3 * sv2_3

        for k in range(n_phi):
            sigma2 = np.float32(2.0 * phi_values[k] - 1.0)
            s2sq_m1 = sigma2 * sigma2 - one
            w_sum = zero
            d1_sum = zero
            d2_sum = zero

            for draw in range(draws):
                p12 = p1_2sq[draw]
                sn1 = base_sn1[draw] + sigma2 * p12
                t2_1 = one + s2sq_m1 * p12
                tau1_sq = t2_1 - sn1 * sn1
                tau1 = np.sqrt(tau1_sq) if tau1_sq > zero else zero
                inv_tau1 = (one / tau1) if tau1 > tau_eps else zero
                d1_sum += (a_dot1[draw] + sigma2 * ps1_2[draw] - sn1 * c_dot1[event, draw]) * inv_tau1

                p22 = p2_2sq[draw]
                sn2 = base_sn2[draw] + sigma2 * p22
                t2_2 = one + s2sq_m1 * p22
                tau2_sq = t2_2 - sn2 * sn2
                tau2 = np.sqrt(tau2_sq) if tau2_sq > zero else zero
                inv_tau2 = (one / tau2) if tau2 > tau_eps else zero
                d2_sum += (a_dot2[draw] + sigma2 * ps2_2[draw] - sn2 * c_dot2[event, draw]) * inv_tau2

                ds1 = t2_1 - two_sigma_c * sn1 - two_tau_c * tau1
                ds2 = t2_2 - two_sigma_c * sn2 - two_tau_c * tau2
                w_sum += one if ds1 + tie_tol < ds2 else (zero if ds2 + tie_tol < ds1 else half)

            score1 = inverse_draws * float(d1_sum)
            score2 = inverse_draws * float(d2_sum)
            weight1 = float(w_sum) * inverse_draws
            if weight1 <= 1.0e-15:
                log_mixture = score2
            elif weight1 >= 1.0 - 1.0e-15:
                log_mixture = score1
            else:
                term1 = math.log(weight1) + score1
                term2 = math.log(1.0 - weight1) + score2
                maximum = max(term1, term2)
                log_mixture = maximum + math.log(
                    math.exp(term1 - maximum) + math.exp(term2 - maximum)
                )
            out_ll[event, k] = log_mixture


@njit(parallel=True, cache=True)
def _search_grid(
    a1_values, a2_values, a3_values, phi_values,
    cos_a1, sin_a1, cos_a2, sin_a2, cos_a3, sin_a3,
    original_slip1, original_slip2,
    n1x, n1y, n1z, n2x, n2y, n2z, c_dot1, c_dot2,
    event_weights, weight_sum, friction_mu, allow_symmetry_dedup,
):
    jobs = a1_values.size * a3_values.size
    values = np.full(jobs, -1.0e30, dtype=np.float64)
    parameters = np.zeros((jobs, 4), dtype=np.float64)
    scale = math.sqrt(1.0 + friction_mu * friction_mu)
    sigma_c, tau_c = -friction_mu / scale, 1.0 / scale
    two_sigma_c = np.float32(2.0 * sigma_c)
    two_tau_c = np.float32(2.0 * tau_c)
    tie_tol = np.float32(1.0e-6 * ((1.0 - sigma_c) * (1.0 - sigma_c) + tau_c * tau_c))
    n_events = event_weights.size
    draws = n1x.shape[1]
    n_phi = phi_values.size
    inv_wsum = 1.0 / weight_sum

    for job in prange(jobs):
        index1 = job // a3_values.size
        index3 = job % a3_values.size
        local_best = -1.0e300
        c1, s1 = cos_a1[index1], sin_a1[index1]
        c3, s3 = cos_a3[index3], sin_a3[index3]
        out_ll = np.empty((n_events, n_phi), dtype=np.float64)
        base_sn1 = np.empty(draws, dtype=np.float32)
        p1_2sq = np.empty(draws, dtype=np.float32)
        a_dot1 = np.empty(draws, dtype=np.float32)
        ps1_2 = np.empty(draws, dtype=np.float32)
        base_sn2 = np.empty(draws, dtype=np.float32)
        p2_2sq = np.empty(draws, dtype=np.float32)
        a_dot2 = np.empty(draws, dtype=np.float32)
        ps2_2 = np.empty(draws, dtype=np.float32)

        for index2 in range(a2_values.size):
            a2_val = a2_values[index2]
            if allow_symmetry_dedup:
                if index1 > 0 and abs(a2_val) <= 1.0e-6:
                    continue
                if a1_values[index1] >= 180.0 - 1.0e-6 and abs(a2_val - 90.0) <= 1.0e-6:
                    continue
            c2, s2 = cos_a2[index2], sin_a2[index2]
            _eval_orientation_event_ll(
                np.float32(c1 * c3 - s1 * c2 * s3), np.float32(s1 * c3 + c1 * c2 * s3), np.float32(s2 * s3),
                np.float32(-c1 * s3 - s1 * c2 * c3), np.float32(-s1 * s3 + c1 * c2 * c3), np.float32(s2 * c3),
                np.float32(s1 * s2), np.float32(-c1 * s2), np.float32(c2),
                phi_values, original_slip1, original_slip2,
                n1x, n1y, n1z, n2x, n2y, n2z, c_dot1, c_dot2,
                two_sigma_c, two_tau_c, tie_tol, out_ll,
                base_sn1, p1_2sq, a_dot1, ps1_2,
                base_sn2, p2_2sq, a_dot2, ps2_2,
            )
            best_k_val, best_k_phi = -1.0e300, 0.0
            for k in range(n_phi):
                total = 0.0
                for event in range(n_events):
                    total += out_ll[event, k] * event_weights[event]
                val = total * inv_wsum
                if val > best_k_val:
                    best_k_val, best_k_phi = val, phi_values[k]
            if best_k_val > local_best:
                local_best = best_k_val
                parameters[job, 0] = a1_values[index1]
                parameters[job, 1] = a2_values[index2]
                parameters[job, 2] = a3_values[index3]
                parameters[job, 3] = best_k_phi
        values[job] = local_best
    return (values, parameters)


@njit(parallel=True, cache=True)
def _search_grid_batch(
    a1_values, a2_values, a3_values, phi_values,
    cos_a1, sin_a1, cos_a2, sin_a2, cos_a3, sin_a3,
    original_slip1, original_slip2,
    n1x, n1y, n1z, n2x, n2y, n2z, c_dot1, c_dot2,
    batch_weights, batch_inv_sums, friction_mu, allow_symmetry_dedup,
):
    """Evaluate all weight vectors in one shared pass over a 4D stress grid."""
    jobs = a1_values.size * a3_values.size
    n_batch, n_events = batch_weights.shape[0], batch_weights.shape[1]
    draws = n1x.shape[1]
    n_phi = phi_values.size
    values = np.full((jobs, n_batch), -1.0e30, dtype=np.float64)
    parameters = np.zeros((jobs, n_batch, 4), dtype=np.float64)
    scale = math.sqrt(1.0 + friction_mu * friction_mu)
    sigma_c, tau_c = -friction_mu / scale, 1.0 / scale
    two_sigma_c = np.float32(2.0 * sigma_c)
    two_tau_c = np.float32(2.0 * tau_c)
    tie_tol = np.float32(1.0e-6 * ((1.0 - sigma_c) * (1.0 - sigma_c) + tau_c * tau_c))

    for job in prange(jobs):
        index1 = job // a3_values.size
        index3 = job % a3_values.size
        c1, s1 = cos_a1[index1], sin_a1[index1]
        c3, s3 = cos_a3[index3], sin_a3[index3]
        local_best = np.full(n_batch, -1.0e300, dtype=np.float64)
        out_ll = np.empty((n_events, n_phi), dtype=np.float64)
        base_sn1 = np.empty(draws, dtype=np.float32)
        p1_2sq = np.empty(draws, dtype=np.float32)
        a_dot1 = np.empty(draws, dtype=np.float32)
        ps1_2 = np.empty(draws, dtype=np.float32)
        base_sn2 = np.empty(draws, dtype=np.float32)
        p2_2sq = np.empty(draws, dtype=np.float32)
        a_dot2 = np.empty(draws, dtype=np.float32)
        ps2_2 = np.empty(draws, dtype=np.float32)

        for index2 in range(a2_values.size):
            a2_val = a2_values[index2]
            if allow_symmetry_dedup:
                if index1 > 0 and abs(a2_val) <= 1.0e-6:
                    continue
                if a1_values[index1] >= 180.0 - 1.0e-6 and abs(a2_val - 90.0) <= 1.0e-6:
                    continue
            c2, s2 = cos_a2[index2], sin_a2[index2]
            _eval_orientation_event_ll(
                np.float32(c1 * c3 - s1 * c2 * s3), np.float32(s1 * c3 + c1 * c2 * s3), np.float32(s2 * s3),
                np.float32(-c1 * s3 - s1 * c2 * c3), np.float32(-s1 * s3 + c1 * c2 * c3), np.float32(s2 * c3),
                np.float32(s1 * s2), np.float32(-c1 * s2), np.float32(c2),
                phi_values, original_slip1, original_slip2,
                n1x, n1y, n1z, n2x, n2y, n2z, c_dot1, c_dot2,
                two_sigma_c, two_tau_c, tie_tol, out_ll,
                base_sn1, p1_2sq, a_dot1, ps1_2,
                base_sn2, p2_2sq, a_dot2, ps2_2,
            )
            for b in range(n_batch):
                inv_w = batch_inv_sums[b]
                best_k_val, best_k_phi = -1.0e300, 0.0
                for k in range(n_phi):
                    total = 0.0
                    for event in range(n_events):
                        wb = batch_weights[b, event]
                        if wb > 0.0:
                            total += out_ll[event, k] * wb
                    val = total * inv_w
                    if val > best_k_val:
                        best_k_val, best_k_phi = val, phi_values[k]
                if best_k_val > local_best[b]:
                    local_best[b] = best_k_val
                    parameters[job, b, 0] = a1_values[index1]
                    parameters[job, b, 1] = a2_values[index2]
                    parameters[job, b, 2] = a3_values[index3]
                    parameters[job, b, 3] = best_k_phi
        for b in range(n_batch):
            values[job, b] = local_best[b]
    return (values, parameters)


def _observed_slips(prepared: PreparedCatalog) -> tuple[np.ndarray, np.ndarray]:
    slip1 = prepared.cos_rake1[:, None] * prepared.strike1 + prepared.sin_rake1[:, None] * prepared.dip1
    slip2 = prepared.cos_rake2[:, None] * prepared.strike2 + prepared.sin_rake2[:, None] * prepared.dip2
    return (np.ascontiguousarray(slip1, dtype=np.float64), np.ascontiguousarray(slip2, dtype=np.float64))


def _prepare_kernel_inputs(
    slip1: np.ndarray,
    slip2: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Pack perturbed normals into float32 SoA layout and precompute orientation-invariant n.s."""
    n1x_64 = n1[:, :, 0]
    n1y_64 = n1[:, :, 1]
    n1z_64 = n1[:, :, 2]
    n2x_64 = n2[:, :, 0]
    n2y_64 = n2[:, :, 1]
    n2z_64 = n2[:, :, 2]
    c_dot1 = np.ascontiguousarray(
        n1x_64 * slip1[:, 0:1] + n1y_64 * slip1[:, 1:2] + n1z_64 * slip1[:, 2:3], dtype=np.float32
    )
    c_dot2 = np.ascontiguousarray(
        n2x_64 * slip2[:, 0:1] + n2y_64 * slip2[:, 1:2] + n2z_64 * slip2[:, 2:3], dtype=np.float32
    )
    return (
        np.ascontiguousarray(n1x_64, dtype=np.float32),
        np.ascontiguousarray(n1y_64, dtype=np.float32),
        np.ascontiguousarray(n1z_64, dtype=np.float32),
        np.ascontiguousarray(n2x_64, dtype=np.float32),
        np.ascontiguousarray(n2y_64, dtype=np.float32),
        np.ascontiguousarray(n2z_64, dtype=np.float32),
        c_dot1,
        c_dot2,
    )


def _slice_kernel_inputs(
    kernel_inputs: tuple[np.ndarray, ...], active: np.ndarray
) -> tuple[np.ndarray, ...]:
    return tuple(np.ascontiguousarray(arr[active]) for arr in kernel_inputs)


def _angle_trig(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rad = np.deg2rad(np.asarray(values, dtype=np.float64))
    return (np.cos(rad), np.sin(rad))


def _invert_grid(
    grids: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    prepared: PreparedCatalog,
    perturbations: tuple[np.ndarray, np.ndarray],
    friction_mu: float,
    *,
    allow_symmetry_dedup: bool = False,
    event_weights: np.ndarray | None = None,
    slip_vectors: tuple[np.ndarray, np.ndarray] | None = None,
    kernel_inputs: tuple[np.ndarray, ...] | None = None,
) -> tuple[float, float, float, float, float]:
    a1, a2, a3, phi = grids
    slip1, slip2 = _observed_slips(prepared) if slip_vectors is None else slip_vectors
    if kernel_inputs is None:
        kernel_inputs = _prepare_kernel_inputs(slip1, slip2, perturbations[0], perturbations[1])
    slip1_f32 = np.ascontiguousarray(slip1, dtype=np.float32)
    slip2_f32 = np.ascontiguousarray(slip2, dtype=np.float32)
    weights = prepared.weights if event_weights is None else np.ascontiguousarray(event_weights, dtype=np.float64)
    cos_a1, sin_a1 = _angle_trig(a1)
    cos_a2, sin_a2 = _angle_trig(a2)
    cos_a3, sin_a3 = _angle_trig(a3)
    values, parameters = _search_grid(
        a1, a2, a3, phi.astype(np.float64),
        cos_a1, sin_a1, cos_a2, sin_a2, cos_a3, sin_a3,
        slip1_f32, slip2_f32, *kernel_inputs,
        weights, float(weights.sum()), float(friction_mu), bool(allow_symmetry_dedup),
    )
    idx = int(np.argmax(values))
    return (
        float(parameters[idx, 0]), float(parameters[idx, 1]),
        float(parameters[idx, 2]), float(parameters[idx, 3]), float(values[idx]),
    )


def _invert_grid_batch(
    grids: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    prepared: PreparedCatalog,
    perturbations: tuple[np.ndarray, np.ndarray],
    batch_weights: np.ndarray,
    friction_mu: float,
    *,
    allow_symmetry_dedup: bool = False,
    slip_vectors: tuple[np.ndarray, np.ndarray] | None = None,
    kernel_inputs: tuple[np.ndarray, ...] | None = None,
) -> list[tuple[float, float, float, float, float]]:
    a1, a2, a3, phi = grids
    slip1, slip2 = _observed_slips(prepared) if slip_vectors is None else slip_vectors
    if kernel_inputs is None:
        kernel_inputs = _prepare_kernel_inputs(slip1, slip2, perturbations[0], perturbations[1])
    slip1_f32 = np.ascontiguousarray(slip1, dtype=np.float32)
    slip2_f32 = np.ascontiguousarray(slip2, dtype=np.float32)
    weights_2d = np.ascontiguousarray(batch_weights, dtype=np.float64)
    inv_sums = np.ascontiguousarray(1.0 / weights_2d.sum(axis=1), dtype=np.float64)
    cos_a1, sin_a1 = _angle_trig(a1)
    cos_a2, sin_a2 = _angle_trig(a2)
    cos_a3, sin_a3 = _angle_trig(a3)
    values, parameters = _search_grid_batch(
        a1, a2, a3, phi.astype(np.float64),
        cos_a1, sin_a1, cos_a2, sin_a2, cos_a3, sin_a3,
        slip1_f32, slip2_f32, *kernel_inputs,
        weights_2d, inv_sums, float(friction_mu), bool(allow_symmetry_dedup),
    )
    out = []
    for b in range(weights_2d.shape[0]):
        idx = int(np.argmax(values[:, b]))
        out.append((
            float(parameters[idx, b, 0]), float(parameters[idx, b, 1]),
            float(parameters[idx, b, 2]), float(parameters[idx, b, 3]), float(values[idx, b]),
        ))
    return out


def _traction_for_normals(
    normals: np.ndarray, tensor: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    traction = np.einsum("...j,ij->...i", normals, tensor)
    sigma_n = np.sum(normals * traction, axis=-1)
    shear = traction - sigma_n[..., None] * normals
    tau = np.linalg.norm(shear, axis=-1)
    unit_shear = np.zeros_like(shear)
    mask = tau > 1.0e-9
    unit_shear[mask] = shear[mask] / tau[mask][:, None]
    return (sigma_n, tau, unit_shear)


def _diagnostics(
    prepared: PreparedCatalog,
    perturbations: tuple[np.ndarray, np.ndarray],
    basis: np.ndarray,
    phi: float,
    friction_mu: float,
) -> dict[str, np.ndarray]:
    tensor = basis_phi_to_tensor(basis, phi)
    sigma1, tau1, unit1 = _traction_for_normals(perturbations[0], tensor)
    sigma2, tau2, unit2 = _traction_for_normals(perturbations[1], tensor)
    crit1 = failure_criticality(sigma1, tau1, friction_mu)
    crit2 = failure_criticality(sigma2, tau2, friction_mu)
    ties = np.isclose(crit1, crit2, rtol=0.0, atol=1.0e-12)
    wins1 = np.where(ties, 0.5, (crit1 > crit2).astype(np.float64))
    weight1 = wins1.mean(axis=1)
    weight2 = 1.0 - weight1
    slip1, slip2 = _observed_slips(prepared)
    score1 = np.sum(unit1.mean(axis=1) * slip1, axis=1)
    score2 = np.sum(unit2.mean(axis=1) * slip2, axis=1)
    ll = np.empty(prepared.weights.size, dtype=np.float64)
    for idx, (w1, w2, g1, g2) in enumerate(zip(weight1, weight2, score1, score2)):
        if w1 <= 1.0e-15:
            ll[idx] = g2
        elif w2 <= 1.0e-15:
            ll[idx] = g1
        else:
            ll[idx] = np.logaddexp(math.log(w1) + g1, math.log(w2) + g2)
    return {
        "weight1": weight1, "weight2": weight2,
        "score1": score1, "score2": score2,
        "criticality1": crit1.mean(axis=1), "criticality2": crit2.mean(axis=1),
        "log_likelihood": ll,
    }


def _build_result(
    result: tuple[float, float, float, float, float],
    coarse_result: tuple[float, float, float, float, float] | None,
    prepared: PreparedCatalog,
    perturbations: tuple[np.ndarray, np.ndarray],
    config: SLICConfig,
    friction_mu: float,
    uncertainty_deg: float,
    uncertainty_mode: str,
    perturbation_seed: int,
    *,
    include_diagnostics: bool = True,
) -> SLICResult:
    a1, a2, a3, phi_grid, objective = result
    basis = canonicalize_basis(euler_basis(a1, a2, a3))
    phi = float(np.clip(phi_grid, 0.0, 1.0))
    axes = [vector_to_azimuth_plunge(basis[:, j]) for j in range(3)]
    if include_diagnostics:
        diag = _diagnostics(prepared, perturbations, basis, phi, friction_mu)
    else:
        empty = np.empty(0, dtype=np.float64)
        diag = {
            k: empty for k in (
                "weight1", "weight2", "score1", "score2",
                "criticality1", "criticality2", "log_likelihood",
            )
        }
    return SLICResult(
        sigma1_azimuth_deg=axes[0][0], sigma1_plunge_deg=axes[0][1],
        sigma2_azimuth_deg=axes[1][0], sigma2_plunge_deg=axes[1][1],
        sigma3_azimuth_deg=axes[2][0], sigma3_plunge_deg=axes[2][1],
        phi=phi, objective=objective, friction_mu=float(friction_mu),
        search_mode=str(config.search_mode).strip().lower(),
        a1_deg=a1, a2_deg=a2, a3_deg=a3,
        coarse_a1_deg=None if coarse_result is None else coarse_result[0],
        coarse_a2_deg=None if coarse_result is None else coarse_result[1],
        coarse_a3_deg=None if coarse_result is None else coarse_result[2],
        coarse_phi=None if coarse_result is None else coarse_result[3],
        mechanism_uncertainty_deg=uncertainty_deg,
        uncertainty_mode=uncertainty_mode,
        perturbation_draws=int(config.perturbation_draws),
        perturbation_seed=int(perturbation_seed),
        basis=basis, event_id=prepared.event_id,
        plane1_weight=diag["weight1"], plane2_weight=diag["weight2"],
        direction_score1=diag["score1"], direction_score2=diag["score2"],
        mean_criticality1=diag["criticality1"], mean_criticality2=diag["criticality2"],
        event_log_likelihood=diag["log_likelihood"],
    )


def invert(
    catalog: FocalMechanismCatalog, config: SLICConfig | None = None
) -> SLICResult:
    """Estimate the optimal reduced stress tensor for a focal-mechanism catalogue."""
    config = (config or SLICConfig()).validate()
    _apply_numba_threads(config)
    prepared = prepare_catalog(catalog, config)
    seed = int(config.random_seed)
    n1, n2, unc_deg, unc_mode = make_perturbation_ensemble(prepared, config, seed=seed)
    perturbations = (n1, n2)
    slip1, slip2 = _observed_slips(prepared)
    kernel_inputs = _prepare_kernel_inputs(slip1, slip2, n1, n2)
    dtype = _grid_dtype(config)
    mode = str(config.search_mode).strip().lower()
    mu = float(config.friction_mu)

    if mode == "one_stage":
        coarse_res = None
        best_res = _invert_grid(
            full_search_grids(config.one_stage_angle_step_deg, config.one_stage_phi_step, dtype),
            prepared, perturbations, mu, allow_symmetry_dedup=True,
            slip_vectors=(slip1, slip2), kernel_inputs=kernel_inputs,
        )
    else:
        coarse_res = _invert_grid(
            full_search_grids(config.coarse_angle_step_deg, config.coarse_phi_step, dtype),
            prepared, perturbations, mu, allow_symmetry_dedup=True,
            slip_vectors=(slip1, slip2), kernel_inputs=kernel_inputs,
        )
        fine_res = _invert_grid(
            refinement_grids(coarse_res[:4], config),
            prepared, perturbations, mu, allow_symmetry_dedup=False,
            slip_vectors=(slip1, slip2), kernel_inputs=kernel_inputs,
        )
        best_res = coarse_res if coarse_res[4] > fine_res[4] else fine_res

    return _build_result(
        best_res, coarse_res, prepared, perturbations,
        config, mu, unc_deg, unc_mode, seed, include_diagnostics=True,
    )


def _bootstrap_indices(n_events: int, repeats: int, random_seed: int) -> list[np.ndarray]:
    out = []
    for run_id in range(1, repeats + 1):
        rng = np.random.default_rng(np.random.SeedSequence([int(random_seed), 1, int(run_id)]))
        out.append(rng.integers(0, n_events, size=n_events))
    return out


def _refine_group_worker(payload):
    (
        row_ids, center, group_weights, active_s1, active_s2,
        active_kinputs, prepared, config, mu,
    ) = payload
    _apply_numba_threads(config)
    grids = refinement_grids(center, config)
    if len(row_ids) == 1:
        fine_list = [
            _invert_grid(
                grids, prepared, (np.empty(0), np.empty(0)), mu,
                allow_symmetry_dedup=False, event_weights=group_weights[0],
                slip_vectors=(active_s1, active_s2), kernel_inputs=active_kinputs,
            )
        ]
    else:
        fine_list = _invert_grid_batch(
            grids, prepared, (np.empty(0), np.empty(0)), group_weights, mu,
            allow_symmetry_dedup=False,
            slip_vectors=(active_s1, active_s2), kernel_inputs=active_kinputs,
        )
    return list(zip(row_ids, fine_list))


def _summarize_bootstrap(runs: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "sigma1_azimuth_deg", "sigma1_plunge_deg",
        "sigma2_azimuth_deg", "sigma2_plunge_deg",
        "sigma3_azimuth_deg", "sigma3_plunge_deg",
        "Phi", "objective", "rotation_from_original_deg",
        "sigma1_axis_angle_deg", "sigma2_axis_angle_deg", "sigma3_axis_angle_deg",
    ]
    rows = []
    for col in columns:
        vals = pd.to_numeric(runs[col], errors="coerce").dropna().to_numpy()
        if not vals.size:
            continue
        rows.append(
            {
                "quantity": col,
                "mean": float(np.mean(vals)),
                "standard_deviation": float(np.std(vals, ddof=1) if vals.size > 1 else 0.0),
                "median": float(np.median(vals)),
                "q025": float(np.quantile(vals, 0.025)),
                "q975": float(np.quantile(vals, 0.975)),
                "n": int(vals.size),
            }
        )
    return pd.DataFrame(rows)


def bootstrap(
    catalog: FocalMechanismCatalog,
    config: SLICConfig | None = None,
    *,
    repeats: int = 100,
    workers: int = 1,
    progress=None,
    cancelled=None,
    original: SLICResult | None = None,
) -> BootstrapResult:
    """Estimate parameter uncertainties via shared-coarse and grouped-refinement bootstrapping."""
    config = (config or SLICConfig()).validate()
    repeats, workers = int(repeats), int(workers)
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")
    if workers < 1:
        raise ValueError("workers must be at least 1.")

    def checkpoint(done: int) -> None:
        if cancelled is not None and cancelled():
            raise InterruptedError("Calculation cancelled.")
        if progress is not None:
            progress(done, repeats + 1)

    checkpoint(0)
    _apply_numba_threads(config)
    prepared = prepare_catalog(catalog, config)
    seed = int(config.random_seed)
    if original is not None and (
        not np.array_equal(original.event_id, catalog.event_id)
        or original.perturbation_seed != seed
    ):
        raise ValueError("The supplied inversion belongs to a different catalogue or seed.")

    n1, n2, unc_deg, unc_mode = make_perturbation_ensemble(prepared, config, seed=seed)
    perturbations = (n1, n2)
    slip1, slip2 = _observed_slips(prepared)
    kernel_inputs = _prepare_kernel_inputs(slip1, slip2, n1, n2)
    mu = float(config.friction_mu)
    dtype = _grid_dtype(config)
    mode = str(config.search_mode).strip().lower()

    index_sets = _bootstrap_indices(catalog.size, repeats, seed)
    unique_counts = [int(np.unique(idx).size) for idx in index_sets]

    include_orig = original is None
    offset = 1 if include_orig else 0
    batch_weights = np.zeros((repeats + offset, catalog.size), dtype=np.float64)
    if include_orig:
        batch_weights[0, :] = prepared.weights
    for i, idx in enumerate(index_sets):
        batch_weights[offset + i, :] = np.bincount(idx, minlength=catalog.size) * prepared.weights

    step_a = config.one_stage_angle_step_deg if mode == "one_stage" else config.coarse_angle_step_deg
    step_phi = config.one_stage_phi_step if mode == "one_stage" else config.coarse_phi_step
    coarse_all = _invert_grid_batch(
        full_search_grids(step_a, step_phi, dtype),
        prepared, perturbations, batch_weights, mu, allow_symmetry_dedup=True,
        slip_vectors=(slip1, slip2), kernel_inputs=kernel_inputs,
    )

    chosen_all: list[tuple[float, float, float, float, float]] = list(coarse_all)
    if mode == "two_stage":
        # Group original + replicates that share an identical coarse center so each unique
        # refinement box is evaluated once across all matching weight vectors.
        groups: dict[tuple[float, float, float, float], list[int]] = {}
        for row_idx, coarse in enumerate(coarse_all):
            key = (
                round(coarse[0], 6), round(coarse[1], 6),
                round(coarse[2], 6), round(coarse[3], 6),
            )
            groups.setdefault(key, []).append(row_idx)

        def build_group_payload(
            center: tuple[float, float, float, float],
            row_ids: list[int],
            worker_cfg: SLICConfig,
        ):
            gw = batch_weights[row_ids, :]
            active = np.flatnonzero(gw.sum(axis=0) > 0.0)
            return (
                row_ids, center,
                np.ascontiguousarray(gw[:, active], dtype=np.float64),
                np.ascontiguousarray(slip1[active], dtype=np.float64),
                np.ascontiguousarray(slip2[active], dtype=np.float64),
                _slice_kernel_inputs(kernel_inputs, active),
                prepared, worker_cfg, mu,
            )

        completed = 0
        if workers == 1 or len(groups) == 1:
            for center, row_ids in groups.items():
                for row_idx, fine_res in _refine_group_worker(
                    build_group_payload(center, row_ids, config)
                ):
                    coarse_res = coarse_all[row_idx]
                    chosen_all[row_idx] = coarse_res if coarse_res[4] > fine_res[4] else fine_res
                completed += len(row_ids)
                checkpoint(min(completed, repeats + 1))
        else:
            eff_workers = min(workers, len(groups))
            tpw = max(1, config.resolved_numba_threads() // eff_workers)
            worker_cfg = replace(config, numba_threads=tpw)
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=eff_workers, mp_context=ctx) as ex:
                futures = [
                    ex.submit(_refine_group_worker, build_group_payload(center, row_ids, worker_cfg))
                    for center, row_ids in groups.items()
                ]
                for fut in as_completed(futures):
                    res_pairs = fut.result()
                    for row_idx, fine_res in res_pairs:
                        coarse_res = coarse_all[row_idx]
                        chosen_all[row_idx] = coarse_res if coarse_res[4] > fine_res[4] else fine_res
                    completed += len(res_pairs)
                    checkpoint(min(completed, repeats + 1))

    if include_orig:
        original = _build_result(
            chosen_all[0], None if mode == "one_stage" else coarse_all[0],
            prepared, perturbations, config, mu, unc_deg, unc_mode, seed,
            include_diagnostics=True,
        )

    rows = []
    for run_id in range(1, repeats + 1):
        row_idx = offset + run_id - 1
        res = _build_result(
            chosen_all[row_idx], None if mode == "one_stage" else coarse_all[row_idx],
            prepared, perturbations, config, mu, unc_deg, unc_mode, seed,
            include_diagnostics=False,
        )
        row = {"run_id": int(run_id)}
        row.update(res.to_dict())
        row.update(
            bootstrap_unique_events=int(unique_counts[run_id - 1]),
            bootstrap_unique_fraction=float(unique_counts[run_id - 1] / catalog.size),
            rotation_from_original_deg=basis_rotation_angle_deg(
                res.basis, original.basis, phi_est=res.phi
            ),
            sigma1_axis_angle_deg=axis_angle_deg(res.basis[:, 0], original.basis[:, 0]),
            sigma2_axis_angle_deg=axis_angle_deg(res.basis[:, 1], original.basis[:, 1]),
            sigma3_axis_angle_deg=axis_angle_deg(res.basis[:, 2], original.basis[:, 2]),
        )
        rows.append(row)
        if mode == "one_stage":
            checkpoint(run_id + 1)
    runs = pd.DataFrame(rows)
    return BootstrapResult(original=original, runs=runs, summary=_summarize_bootstrap(runs))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Invert focal mechanisms with SLIC (Stress Likelihood Inversion by "
            "Coulomb Failure Criticality) and nonparametric event bootstrapping."
        )
    )
    parser.add_argument("--uncertainty-deg", type=float, default=None, help="Uniform angular perturbation half-width in degrees (default: 10).")
    parser.add_argument("--friction-mu", type=float, default=0.6, help="Static friction coefficient mu (default: 0.6).")
    parser.add_argument("--draws", type=int, default=100, help="Monte Carlo perturbation draws per event (default: 100).")
    parser.add_argument("--seed", type=int, default=20251201, help="Random seed for reproducible perturbations and bootstraps.")
    parser.add_argument("--search-mode", choices=("two_stage", "one_stage"), default="two_stage", help="Search strategy (default: two_stage).")
    parser.add_argument("--numba-threads", type=int, default=0, help="Numba CPU threads (0 = auto 80%% of available cores, 1 = serial; default: 0).")
    parser.add_argument("--bootstrap", type=int, default=100, help="Nonparametric bootstrap replicates (0 = skip bootstrap; default: 100).")
    parser.add_argument("--workers", type=int, default=1, help="Worker processes for Stage-2 bootstrap refinement (default: 1).")
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parent / "input.dat", help="Path to headerless focal-mechanism file (3, 4, 6, or 7 cols).")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "output", help="Output directory for CSV result tables (default: ./output).")
    return parser


def print_solution(solution: SLICResult, elapsed_sec: float | None = None) -> None:
    print("\nBest-fitting stress state")
    print("-------------------------")
    print(f"S1: azimuth {solution.sigma1_azimuth_deg:.2f} deg, plunge {solution.sigma1_plunge_deg:.2f} deg")
    print(f"S2: azimuth {solution.sigma2_azimuth_deg:.2f} deg, plunge {solution.sigma2_plunge_deg:.2f} deg")
    print(f"S3: azimuth {solution.sigma3_azimuth_deg:.2f} deg, plunge {solution.sigma3_plunge_deg:.2f} deg")
    print(f"Phi: {solution.phi:.3f}")
    print(f"Objective: {solution.objective:.6f} (mode={solution.search_mode})")
    if elapsed_sec is not None:
        print(f"Elapsed time: {elapsed_sec:.2f} s")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.bootstrap < 0:
        raise ValueError("--bootstrap must be >= 0.")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1.")
    if args.numba_threads < 0:
        raise ValueError("--numba-threads must be >= 0.")

    started = time.perf_counter()
    config = SLICConfig(
        friction_mu=args.friction_mu,
        perturbation_draws=args.draws,
        random_seed=args.seed,
        mechanism_uncertainty_deg=args.uncertainty_deg,
        search_mode=args.search_mode,
        numba_threads=args.numba_threads,
    ).validate()
    catalog = read_input_dat(args.input)
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.bootstrap > 0:
        results = bootstrap(catalog, config, repeats=args.bootstrap, workers=args.workers)
        solution = results.original
        _result_table(results).to_csv(output_dir / "SLIC_results.csv", index=False)
        results.summary.to_csv(output_dir / "SLIC_summary.csv", index=False)
    else:
        solution = invert(catalog, config)
        row = {"result_type": "optimal", "run_id": 0}
        row.update(solution.to_dict())
        pd.DataFrame([row]).to_csv(output_dir / "SLIC_results.csv", index=False)

    print_solution(solution, elapsed_sec=time.perf_counter() - started)
    print(f"\nResults written to: {output_dir}")
    default_dir = Path(__file__).resolve().parent
    if output_dir == (default_dir / "output") and args.input.resolve() == (default_dir / "input.dat"):
        print("Run `python plot_slic.py` to generate diagnostic figures.")
    else:
        print(f"Run `python plot_slic.py --input {args.input} --results {output_dir}` to generate figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
