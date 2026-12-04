# -*- coding: utf-8 -*-
"""
TimEE VARX prior for synthetic time-series classification.

This module reproduces the class-conditional data-generating process from:

    Küken, J., Hoo, S. B., Mráz, M., Hutter, F., and Purucker, L. (2026).
    TimEE: End-to-end Time Series Classification via In-Context Learning.
    arXiv:2607.07500.

Endogenous variables follow a vector autoregression with exogenous inputs
(Lütkepohl, 2005):

    y_t = sum_{k=1}^{p} A_k y_{t-k} + sum_{j=0}^{s} B_j x_{t-j} + ε_t,
    ε_t ~ N(0, Σ).

Class identity is not assigned after the fact. It is part of the generative
process, through one of two mechanisms (Section 3.2 and Figure 2):

* **Structural variation.** One shared dependency graph is drawn. Each class
  keeps a nested subgraph of that graph (class-specific edge dropout). Every
  class is driven by the same exogenous trajectories, so the label reflects
  which edges are present.
* **Signal variation.** One VARX system is shared by every class. A base
  exogenous pattern is drawn per sample and replayed at a class-specific
  speed ``ω``. Speeds are taken from contiguous buckets of ``[ω_min, ω_max]``.
"""

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from s2generator.augmentation import spike_injection, time_series_mixup
from s2generator.excitation import Excitation
from s2generator.symbol.params.series_params import SeriesParams
from s2generator.utils import gaussian_smoothing, z_score_normalization

__all__ = [
    "VARXSystem",
    "VARXPipeline",
]


# An edge is one free coefficient in some A_k or B_j.
# ("A", lag_index, row, col) or ("B", lag_index, row, col), lag_index 0-based.
EdgeKey = Tuple[str, int, int, int]


_NONLINEARITIES = ("tanh", "sin", "relu", "abs")
_SPIKE_KERNELS = ("gaussian", "triangular", "rectangular")


def _require_int(value: object, name: str, minimum: int) -> int:
    """Cast a strictly integral value and reject booleans and non-integers."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _require_range(
    bounds: Tuple[float, float], name: str, minimum: float = 0.0
) -> Tuple[float, float]:
    """Validate a closed numeric interval ``[low, high]``."""
    if len(bounds) != 2:
        raise ValueError(f"{name} must be a pair (low, high).")
    low = float(bounds[0])
    high = float(bounds[1])
    if low < minimum or high < low:
        raise ValueError(
            f"{name} must satisfy {minimum} <= low <= high, got {(low, high)}."
        )
    return low, high


def _companion_matrix(coefficients: Sequence[np.ndarray]) -> np.ndarray:
    """Build the VAR companion matrix of ``(A_1, ..., A_p)``.

    The process is (asymptotically) stationary when every eigenvalue of this
    matrix lies inside the unit circle (Lütkepohl, 2005).
    """
    order = len(coefficients)
    dimension = int(coefficients[0].shape[0])
    size = dimension * order
    companion = np.zeros((size, size), dtype=np.float64)
    for lag, matrix in enumerate(coefficients):
        companion[:dimension, lag * dimension : (lag + 1) * dimension] = matrix
    if order > 1:
        eye = np.eye(dimension * (order - 1), dtype=np.float64)
        companion[dimension:, : dimension * (order - 1)] = eye
    return companion


def _spectral_radius(coefficients: Sequence[np.ndarray]) -> float:
    """Spectral radius of the VAR companion matrix."""
    if not coefficients:
        return 0.0
    eigenvalues = np.linalg.eigvals(_companion_matrix(coefficients))
    if eigenvalues.size == 0:
        return 0.0
    radius = float(np.max(np.abs(eigenvalues)))
    if not np.isfinite(radius):
        return float("inf")
    return radius


def _stabilize(coefficients: Sequence[np.ndarray], rho_max: float) -> List[np.ndarray]:
    """Scale autoregressive blocks so the companion radius is at most ``rho_max``.

    The ray from the sampled coefficients toward zero is searched by geometric
    back-off. Spectral radius along that ray is not monotone, so the first
    feasible scale is kept rather than a binary search.
    """
    current = [np.array(matrix, dtype=np.float64, copy=True) for matrix in coefficients]
    radius = _spectral_radius(current)
    if radius <= rho_max:
        return current

    scale = min(1.0, float(rho_max) / max(radius, 1e-12))
    for _ in range(40):
        trial = [matrix * scale for matrix in current]
        trial_radius = _spectral_radius(trial)
        if trial_radius <= rho_max:
            return trial
        scale *= 0.7
        if scale < 1e-8:
            break
    return [np.zeros_like(matrix) for matrix in current]


def _dropout_counts(
    n_edges: int, num_classes: int, max_edge_dropout: float
) -> List[int]:
    """Number of base edges removed from each class. Class 0 loses none.

    Counts index nested prefixes of one edge order. They increase strictly
    whenever at least one edge can be kept and every class can still receive
    a distinct subgraph.
    """
    if num_classes <= 1:
        return [0]
    droppable = max(int(n_edges) - 1, 0)
    if droppable == 0:
        return [0] * num_classes

    fraction_cap = max(1, int(np.floor(n_edges * float(max_edge_dropout))))
    if droppable >= num_classes - 1:
        last = min(droppable, max(fraction_cap, num_classes - 1))
        counts = np.rint(np.linspace(0, last, num_classes)).astype(int)
        for index in range(1, num_classes):
            if counts[index] <= counts[index - 1]:
                counts[index] = counts[index - 1] + 1
        if int(counts[-1]) > droppable:
            counts = np.arange(num_classes, dtype=int)
        return [int(value) for value in counts]
    return [min(index, droppable) for index in range(num_classes)]


def _apply_nonlinearity(values: np.ndarray, name: str) -> np.ndarray:
    """Pointwise map used by Appendix C.2."""
    if name == "tanh":
        return np.tanh(values)
    if name == "sin":
        return np.sin(values)
    if name == "relu":
        return np.maximum(values, 0.0)
    if name == "abs":
        return np.abs(values)
    raise ValueError(f"nonlinearity must be one of {_NONLINEARITIES}, got {name!r}.")


def _convex_mix(parts: Sequence[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Convex combination of equally shaped ``(T, d)`` series.

    The two-series case delegates to :func:`time_series_mixup`.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if len(parts) == 2:
        mixed = np.empty_like(parts[0], dtype=np.float64)
        alpha = float(weights[0])
        for channel in range(parts[0].shape[1]):
            mixed[:, channel] = time_series_mixup(
                parts[0][:, channel], parts[1][:, channel], alpha=alpha
            )
        return mixed

    mixed = np.zeros_like(parts[0], dtype=np.float64)
    for weight, part in zip(weights, parts):
        mixed = mixed + float(weight) * part
    return mixed


def _coerce_series(
    series: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Return a ``(N, T, d)`` view and the rank of the original array.

    ``(T,)`` is one univariate series, ``(N, T)`` is a univariate batch, and
    ``(N, T, d)`` is the layout returned by the two sampling routines.
    """
    array = np.asarray(series, dtype=np.float64)
    if array.ndim == 1:
        return array[None, :, None], 1
    if array.ndim == 2:
        return array[:, :, None], 2
    if array.ndim == 3:
        if array.shape[0] < 1 or array.shape[1] < 1 or array.shape[2] < 1:
            raise ValueError(f"series batch has an empty axis: shape {array.shape}.")
        return array, 3
    raise ValueError(
        "series must have shape (T,), (N, T), or (N, T, d), " f"got ndim {array.ndim}."
    )


def _restore_series(array: np.ndarray, rank: int) -> np.ndarray:
    """Invert :func:`_coerce_series` for elementwise augmentations."""
    if rank == 1:
        return array[0, :, 0]
    if rank == 2:
        return array[:, :, 0]
    return array


class VARXSystem(object):
    """One parameterized VARX system ``(A_1..A_p, B_0..B_s, Σ)``.

    ``Σ`` is diagonal. ``noise_std[i]`` is the innovation standard deviation
    of endogenous component ``i``. Masks record which coefficients are live
    edges; structural variation turns those edges off without resampling the
    surviving weights.
    """

    def __init__(
        self,
        autoregressive: Sequence[np.ndarray],
        exogenous: Sequence[np.ndarray],
        noise_std: np.ndarray,
        mask_autoregressive: Optional[Sequence[np.ndarray]] = None,
        mask_exogenous: Optional[Sequence[np.ndarray]] = None,
    ) -> None:
        if len(autoregressive) < 1:
            raise ValueError("A VARX system needs at least one autoregressive lag.")
        if len(exogenous) < 1:
            raise ValueError("A VARX system needs B_0 (exogenous lag 0).")

        self.A = [
            np.array(matrix, dtype=np.float64, copy=True) for matrix in autoregressive
        ]
        self.B = [np.array(matrix, dtype=np.float64, copy=True) for matrix in exogenous]
        dimension = int(self.A[0].shape[0])
        exogenous_dim = int(self.B[0].shape[1])

        for lag, matrix in enumerate(self.A):
            if matrix.shape != (dimension, dimension):
                raise ValueError(
                    f"A_{lag + 1} has shape {matrix.shape}, expected {(dimension, dimension)}."
                )
        for lag, matrix in enumerate(self.B):
            if matrix.shape != (dimension, exogenous_dim):
                raise ValueError(
                    f"B_{lag} has shape {matrix.shape}, expected {(dimension, exogenous_dim)}."
                )

        self.noise_std = np.asarray(noise_std, dtype=np.float64).reshape(-1).copy()
        if self.noise_std.shape != (dimension,):
            raise ValueError(
                f"noise_std must have shape {(dimension,)}, got {self.noise_std.shape}."
            )
        if np.any(self.noise_std < 0):
            raise ValueError("noise_std must be non-negative.")

        if mask_autoregressive is None:
            self.mask_A = [np.abs(matrix) > 0 for matrix in self.A]
        else:
            self.mask_A = [
                np.array(mask, dtype=bool, copy=True) for mask in mask_autoregressive
            ]
        if mask_exogenous is None:
            self.mask_B = [np.abs(matrix) > 0 for matrix in self.B]
        else:
            self.mask_B = [
                np.array(mask, dtype=bool, copy=True) for mask in mask_exogenous
            ]

        for mask, matrix in zip(self.mask_A, self.A):
            if mask.shape != matrix.shape:
                raise ValueError("Autoregressive masks must match A_k.")
            matrix *= mask
        for mask, matrix in zip(self.mask_B, self.B):
            if mask.shape != matrix.shape:
                raise ValueError("Exogenous masks must match B_j.")
            matrix *= mask

    def __str__(self) -> str:
        return (
            f"VARXSystem(d={self.d}, q={self.q}, p={self.p}, s={self.s}, "
            f"edges={self.n_edges}, rho={self.spectral_radius:.3f})"
        )

    def __repr__(self) -> str:
        return self.__str__()

    @property
    def p(self) -> int:
        """Autoregressive order."""
        return len(self.A)

    @property
    def s(self) -> int:
        """Highest exogenous lag. ``B`` always includes the contemporaneous term."""
        return len(self.B) - 1

    @property
    def d(self) -> int:
        """Number of endogenous variables."""
        return int(self.A[0].shape[0])

    @property
    def q(self) -> int:
        """Number of exogenous variables."""
        return int(self.B[0].shape[1])

    @property
    def noise_cov(self) -> np.ndarray:
        """Diagonal innovation covariance ``Σ``."""
        return np.diag(self.noise_std**2)

    @property
    def spectral_radius(self) -> float:
        """Companion spectral radius of ``(A_1, ..., A_p)``."""
        return _spectral_radius(self.A)

    @property
    def n_edges(self) -> int:
        """Number of nonzero coefficients across ``A`` and ``B``."""
        total = sum(int(mask.sum()) for mask in self.mask_A)
        total += sum(int(mask.sum()) for mask in self.mask_B)
        return total

    def active_edges(self) -> List[EdgeKey]:
        """Live edges in ``(A lags, then B lags)`` order."""
        edges: List[EdgeKey] = []
        for lag, mask in enumerate(self.mask_A):
            rows, cols = np.nonzero(mask)
            for row, col in zip(rows.tolist(), cols.tolist()):
                edges.append(("A", lag, int(row), int(col)))
        for lag, mask in enumerate(self.mask_B):
            rows, cols = np.nonzero(mask)
            for row, col in zip(rows.tolist(), cols.tolist()):
                edges.append(("B", lag, int(row), int(col)))
        return edges

    def copy(self) -> "VARXSystem":
        """Deep copy of coefficients, masks, and noise scales."""
        return VARXSystem(
            self.A,
            self.B,
            self.noise_std,
            mask_autoregressive=self.mask_A,
            mask_exogenous=self.mask_B,
        )

    def with_edges_removed(self, dropped: Sequence[EdgeKey]) -> "VARXSystem":
        """Return a copy in which ``dropped`` edges have coefficient 0.

        Surviving coefficients are unchanged. This is the edge-dropout step
        of structural variation.
        """
        system = self.copy()
        for kind, lag, row, col in dropped:
            if kind == "A":
                system.A[lag][row, col] = 0.0
                system.mask_A[lag][row, col] = False
            elif kind == "B":
                system.B[lag][row, col] = 0.0
                system.mask_B[lag][row, col] = False
            else:
                raise ValueError(f"Unknown edge kind {kind!r}.")
        return system

    def stabilized(self, rho_max: float) -> "VARXSystem":
        """Return a copy whose autoregressive blocks are inside ``rho_max``."""
        scaled = _stabilize(self.A, rho_max=rho_max)
        return VARXSystem(
            scaled,
            self.B,
            self.noise_std,
            mask_autoregressive=self.mask_A,
            mask_exogenous=self.mask_B,
        )

    def unroll(
        self,
        exogenous: np.ndarray,
        rng: np.random.RandomState,
        burn_in: int = 0,
    ) -> np.ndarray:
        """Unroll the VARX recursion on one exogenous trajectory.

        :param exogenous: Exogenous series ``x_{1:T}`` of shape ``(T, q)``.
        :param rng: Random source for the innovations ``ε_t``.
        :param burn_in: Length of a periodic warm-start prefix that is
            discarded. ``0`` starts from the zero pre-sample used by the
            paper's recursion.
        :return: Endogenous series ``y_{1:T}`` of shape ``(T, d)``.
        """
        covariates = np.asarray(exogenous, dtype=np.float64)
        if covariates.ndim != 2 or covariates.shape[1] != self.q:
            raise ValueError(
                f"exogenous must have shape (T, {self.q}), got {covariates.shape}."
            )
        burn_in = _require_int(burn_in, "burn_in", minimum=0)
        if burn_in > 0:
            repeats = int(np.ceil(burn_in / covariates.shape[0]))
            prefix = np.vstack([covariates] * repeats)[:burn_in]
            covariates = np.vstack([prefix, covariates])

        horizon = int(covariates.shape[0])
        response = np.zeros((horizon, self.d), dtype=np.float64)
        innovations = rng.normal(0.0, 1.0, size=(horizon, self.d)) * self.noise_std

        for time in range(horizon):
            state = innovations[time].copy()
            for lag, matrix in enumerate(self.A):
                previous = time - (lag + 1)
                if previous >= 0:
                    state = state + matrix @ response[previous]
            for lag, matrix in enumerate(self.B):
                previous = time - lag
                if previous >= 0:
                    state = state + matrix @ covariates[previous]
            response[time] = state

        if burn_in > 0:
            response = response[burn_in:]
        return response


class VARXPipeline(object):
    """Sample labeled datasets from the TimEE VARX prior.

    :param p_min: Smallest autoregressive order (inclusive).
    :param p_max: Largest autoregressive order (inclusive).
    :param s_min: Smallest exogenous order (inclusive). ``0`` keeps only ``B_0``.
    :param s_max: Largest exogenous order (inclusive).
    :param q_min: Smallest exogenous dimension when it is not specified.
    :param q_max: Largest exogenous dimension when it is not specified.
    :param edge_keep_prob: Probability that a sampled coefficient is kept.
    :param max_edge_dropout: Largest fraction of base edges removed from the
        most sparsified class. Classes stay distinct when enough edges exist,
        even if that uses a slightly larger fraction.
    :param rho_max: Upper bound on the autoregressive companion radius.
    :param coeff_scale: Gaussian scale of a fresh coefficient, before the
        ``1/sqrt(dimension)`` and lag-decay factors.
    :param noise_std_range: Inclusive range of each innovation standard deviation.
        ``(0, 0)`` turns the recursion deterministic.
    :param omega_min: Slowest exogenous playback speed.
    :param omega_max: Fastest exogenous playback speed.
    :param burn_in: Default warm-start length discarded by both samplers.
    :param sigma_range: Gaussian-filter bandwidths for smoothing augmentation.
    :param spike_num_range: Inclusive range for the number of point spikes.
    :param spike_amp_range: Inclusive range for a spike amplitude.
    :param mixup_k_max: Largest number of series in one convex combination.
    :param mixup_alpha: Dirichlet concentration. ``1`` is uniform on the simplex.
    :param mixup_threshold: A mix keeps the label of its heaviest component
        when that weight reaches this value.
    :param mixup_noise_std: Isotropic noise added after a mixup.
    :param mixup_max_trials: Dirichlet redraws used to meet ``mixup_threshold``.
    :param aug_prob: Per-transform probability used by ``kind="random"``.
    :param excitation: Exogenous-signal generator. The default is an
        :class:`Excitation` over mixture, ARMA, and intrinsic-mode draws.
    :param dtype: Floating dtype of returned batches.
    """

    def __init__(
        self,
        p_min: int = 1,
        p_max: int = 6,
        s_min: int = 0,
        s_max: int = 6,
        q_min: int = 1,
        q_max: int = 3,
        edge_keep_prob: float = 0.65,
        max_edge_dropout: float = 0.55,
        rho_max: float = 0.9,
        coeff_scale: float = 0.5,
        noise_std_range: Tuple[float, float] = (0.05, 0.15),
        omega_min: float = 0.5,
        omega_max: float = 2.5,
        burn_in: int = 32,
        sigma_range: Tuple[float, float] = (0.5, 2.0),
        spike_num_range: Tuple[int, int] = (1, 5),
        spike_amp_range: Tuple[float, float] = (0.5, 2.0),
        mixup_k_max: int = 4,
        mixup_alpha: float = 1.0,
        mixup_threshold: float = 0.5,
        mixup_noise_std: float = 0.05,
        mixup_max_trials: int = 20,
        aug_prob: float = 0.5,
        excitation: Optional[Excitation] = None,
        dtype: np.dtype = np.float64,
    ) -> None:
        self.p_min = _require_int(p_min, "p_min", minimum=1)
        self.p_max = _require_int(p_max, "p_max", minimum=1)
        self.s_min = _require_int(s_min, "s_min", minimum=0)
        self.s_max = _require_int(s_max, "s_max", minimum=0)
        self.q_min = _require_int(q_min, "q_min", minimum=1)
        self.q_max = _require_int(q_max, "q_max", minimum=1)
        if self.p_min > self.p_max:
            raise ValueError(
                f"p_min ({self.p_min}) cannot exceed p_max ({self.p_max})."
            )
        if self.s_min > self.s_max:
            raise ValueError(
                f"s_min ({self.s_min}) cannot exceed s_max ({self.s_max})."
            )
        if self.q_min > self.q_max:
            raise ValueError(
                f"q_min ({self.q_min}) cannot exceed q_max ({self.q_max})."
            )

        self.edge_keep_prob = float(edge_keep_prob)
        self.max_edge_dropout = float(max_edge_dropout)
        self.rho_max = float(rho_max)
        self.coeff_scale = float(coeff_scale)
        if not 0.0 < self.edge_keep_prob <= 1.0:
            raise ValueError("edge_keep_prob must lie in (0, 1].")
        if not 0.0 < self.max_edge_dropout <= 1.0:
            raise ValueError("max_edge_dropout must lie in (0, 1].")
        if not 0.0 < self.rho_max < 1.0:
            raise ValueError("rho_max must lie in (0, 1).")
        if self.coeff_scale <= 0.0:
            raise ValueError("coeff_scale must be positive.")

        self.noise_std_range = _require_range(noise_std_range, "noise_std_range")
        if float(omega_min) <= 0.0 or float(omega_max) < float(omega_min):
            raise ValueError("Require 0 < omega_min <= omega_max.")
        self.omega_min = float(omega_min)
        self.omega_max = float(omega_max)
        self.burn_in = _require_int(burn_in, "burn_in", minimum=0)

        self.sigma_range = _require_range(sigma_range, "sigma_range", minimum=0.0)
        self.spike_num_range = (
            _require_int(spike_num_range[0], "spike_num_range.low", minimum=0),
            _require_int(spike_num_range[1], "spike_num_range.high", minimum=0),
        )
        if self.spike_num_range[0] > self.spike_num_range[1]:
            raise ValueError("spike_num_range must satisfy low <= high.")
        self.spike_amp_range = _require_range(
            spike_amp_range, "spike_amp_range", minimum=0.0
        )
        self.mixup_k_max = _require_int(mixup_k_max, "mixup_k_max", minimum=1)
        self.mixup_alpha = float(mixup_alpha)
        self.mixup_threshold = float(mixup_threshold)
        self.mixup_noise_std = float(mixup_noise_std)
        self.mixup_max_trials = _require_int(
            mixup_max_trials, "mixup_max_trials", minimum=1
        )
        self.aug_prob = float(aug_prob)
        if self.mixup_alpha <= 0.0:
            raise ValueError("mixup_alpha must be positive.")
        if not 0.0 < self.mixup_threshold <= 1.0:
            raise ValueError("mixup_threshold must lie in (0, 1].")
        if self.mixup_noise_std < 0.0:
            raise ValueError("mixup_noise_std must be non-negative.")
        if not 0.0 < self.aug_prob <= 1.0:
            raise ValueError("aug_prob must lie in (0, 1].")

        self.dtype = dtype
        self.excitation = (
            excitation if excitation is not None else self._default_excitation()
        )

    def __str__(self) -> str:
        return (
            f"VARXPipeline(p=[{self.p_min}, {self.p_max}], "
            f"s=[{self.s_min}, {self.s_max}], rho_max={self.rho_max})"
        )

    def _default_excitation(self) -> Excitation:
        """Fast exogenous generator over three mechanisms in ``excitation``.

        KernelSynth and ForecastPFN stay available through a caller-supplied
        :class:`Excitation`. They are left at probability 0 here because a
        Gaussian-process draw dominates the cost of unrolling the VARX.
        """
        params = SeriesParams(
            mixed_distribution=0.40,
            autoregressive_moving_average=0.40,
            forecast_pfn=0.0,
            kernel_synth=0.0,
            intrinsic_mode_function=0.20,
            max_kernels=2,
            max_choice_imfs=3,
            dtype=np.float64,
        )
        return Excitation(series_params=params)

    def _resolve_rng(
        self,
        rng: Optional[np.random.RandomState],
        seed: Optional[int],
    ) -> np.random.RandomState:
        if rng is not None and seed is not None:
            raise ValueError("Pass only one of rng and seed.")
        if rng is not None:
            if not isinstance(rng, np.random.RandomState):
                raise TypeError("rng must be numpy.random.RandomState or None.")
            return rng
        return np.random.RandomState(seed)

    def _resolve_order(
        self,
        rng: np.random.RandomState,
        value: Optional[int],
        low: int,
        high: int,
        name: str,
    ) -> int:
        if value is None:
            return int(rng.randint(low, high + 1))
        resolved = _require_int(value, name, minimum=0 if name == "s" else 1)
        return resolved

    def _resolve_exogenous_dim(
        self, rng: np.random.RandomState, num_exogenous: Optional[int]
    ) -> int:
        if num_exogenous is None:
            return int(rng.randint(self.q_min, self.q_max + 1))
        return _require_int(num_exogenous, "num_exogenous", minimum=1)

    def _sample_noise_std(
        self, rng: np.random.RandomState, dimension: int
    ) -> np.ndarray:
        low, high = self.noise_std_range
        if high == low:
            return np.full(dimension, low, dtype=np.float64)
        return rng.uniform(low, high, size=dimension)

    def _sample_sparse_block(
        self,
        rng: np.random.RandomState,
        shape: Tuple[int, int],
        scale: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        values = rng.normal(0.0, scale, size=shape)
        mask = rng.rand(*shape) < self.edge_keep_prob
        values *= mask
        return values, mask

    def _ensure_support(
        self,
        rng: np.random.RandomState,
        autoregressive: List[np.ndarray],
        mask_autoregressive: List[np.ndarray],
        exogenous: List[np.ndarray],
        mask_exogenous: List[np.ndarray],
        min_edges: int,
    ) -> None:
        """Turn on extra coefficients until the graph can separate classes.

        At least one autoregressive edge and one exogenous edge are kept, so
        the recursion is a VARX rather than a static map or a closed VAR.
        """

        def _activate(
            values: np.ndarray, mask: np.ndarray, needed: int, scale: float
        ) -> int:
            active = int(mask.sum())
            if active >= needed:
                return active
            free = np.argwhere(~mask)
            if free.size == 0:
                return active
            order = np.arange(free.shape[0])
            rng.shuffle(order)
            for position in order:
                if active >= needed:
                    break
                row, col = (int(free[position, 0]), int(free[position, 1]))
                values[row, col] = float(rng.normal(0.0, scale))
                mask[row, col] = True
                active += 1
            return active

        coefficient_scale = self.coeff_scale / np.sqrt(autoregressive[0].shape[0])
        if not any(bool(mask.any()) for mask in mask_autoregressive):
            _activate(autoregressive[0], mask_autoregressive[0], 1, coefficient_scale)
        if not any(bool(mask.any()) for mask in mask_exogenous):
            _activate(
                exogenous[0],
                mask_exogenous[0],
                1,
                self.coeff_scale / np.sqrt(exogenous[0].shape[1]),
            )

        def _total() -> int:
            autoregressive_edges = sum(int(mask.sum()) for mask in mask_autoregressive)
            exogenous_edges = sum(int(mask.sum()) for mask in mask_exogenous)
            return autoregressive_edges + exogenous_edges

        guard = 0
        while _total() < min_edges and guard < min_edges + 2:
            guard += 1
            before = _total()
            _activate(
                exogenous[0],
                mask_exogenous[0],
                int(mask_exogenous[0].sum()) + 1,
                self.coeff_scale / np.sqrt(max(exogenous[0].shape[1], 1)),
            )
            _activate(
                autoregressive[0],
                mask_autoregressive[0],
                int(mask_autoregressive[0].sum()) + 1,
                coefficient_scale,
            )
            if _total() == before:
                break

    def _sample_base_system(
        self,
        rng: np.random.RandomState,
        num_variables: int,
        num_exogenous: int,
        min_edges: int,
        p: Optional[int] = None,
        s: Optional[int] = None,
    ) -> VARXSystem:
        """Draw one sparse stationary VARX and initialize ``A``, ``B``, and ``Σ``."""
        order_p = self._resolve_order(rng, p, self.p_min, self.p_max, "p")
        order_s = self._resolve_order(rng, s, self.s_min, self.s_max, "s")
        autoregressive: List[np.ndarray] = []
        mask_autoregressive: List[np.ndarray] = []
        for lag in range(order_p):
            scale = self.coeff_scale / np.sqrt(num_variables) / float(lag + 1)
            values, mask = self._sample_sparse_block(
                rng, (num_variables, num_variables), scale
            )
            autoregressive.append(values)
            mask_autoregressive.append(mask)

        exogenous: List[np.ndarray] = []
        mask_exogenous: List[np.ndarray] = []
        for lag in range(order_s + 1):
            scale = self.coeff_scale / np.sqrt(num_exogenous) / float(lag + 1)
            values, mask = self._sample_sparse_block(
                rng, (num_variables, num_exogenous), scale
            )
            exogenous.append(values)
            mask_exogenous.append(mask)

        self._ensure_support(
            rng,
            autoregressive,
            mask_autoregressive,
            exogenous,
            mask_exogenous,
            min_edges=min_edges,
        )
        autoregressive = _stabilize(autoregressive, rho_max=self.rho_max)
        for matrix, mask in zip(autoregressive, mask_autoregressive):
            mask &= np.abs(matrix) > 0.0
        noise_std = self._sample_noise_std(rng, num_variables)
        return VARXSystem(
            autoregressive,
            exogenous,
            noise_std,
            mask_autoregressive=mask_autoregressive,
            mask_exogenous=mask_exogenous,
        )

    def _systems_by_edge_dropout(
        self,
        rng: np.random.RandomState,
        base: VARXSystem,
        num_systems: int,
    ) -> List[VARXSystem]:
        """Class systems as nested subgraphs of ``base`` (Figure 2, left)."""
        edges = base.active_edges()
        exogenous_edges = [edge for edge in edges if edge[0] == "B"]
        other_edges = [edge for edge in edges if edge[0] != "B"]
        rng.shuffle(other_edges)
        if exogenous_edges:
            rng.shuffle(exogenous_edges)
            # The first removed edge loads an exogenous channel, so classes
            # differ in how x_t enters y_t and not only in a dormant lag.
            rest = other_edges + exogenous_edges[1:]
            rng.shuffle(rest)
            order = [exogenous_edges[0]] + rest
        else:
            rng.shuffle(other_edges)
            order = other_edges

        counts = _dropout_counts(len(order), num_systems, self.max_edge_dropout)
        systems: List[VARXSystem] = []
        for n_drop in counts:
            if n_drop <= 0:
                systems.append(base.copy())
                continue
            reduced = base.with_edges_removed(order[:n_drop])
            systems.append(reduced.stabilized(self.rho_max))
        return systems

    def create_systems(
        self,
        rng: np.random.RandomState,
        num_variables: int,
        num_exogenous: int,
        num_systems: int = 1,
        edge_dropout: bool = False,
        p: Optional[int] = None,
        s: Optional[int] = None,
    ) -> List[VARXSystem]:
        """Create VARX systems and initialize their coefficient matrices.

        Independent systems (``edge_dropout=False``) each receive their own
        lag orders, sparse ``A_k``, ``B_j``, and diagonal ``Σ``. With
        ``edge_dropout=True`` one base system is initialized and the returned
        list is the class-specific edge-dropout family used by structural
        variation. Entry 0 is the full graph.

        :param rng: Random source.
        :param num_variables: Endogenous dimension ``d``.
        :param num_exogenous: Exogenous dimension ``q``.
        :param num_systems: How many systems to return.
        :param edge_dropout: Derive every system from one shared graph.
        :param p: Fixed autoregressive order. ``None`` samples it.
        :param s: Fixed exogenous order. ``None`` samples it.
        :return: Initialized systems, length ``num_systems``.
        """
        if not isinstance(rng, np.random.RandomState):
            raise TypeError("rng must be numpy.random.RandomState.")
        num_variables = _require_int(num_variables, "num_variables", minimum=1)
        num_exogenous = _require_int(num_exogenous, "num_exogenous", minimum=1)
        num_systems = _require_int(num_systems, "num_systems", minimum=1)

        if not edge_dropout:
            return [
                self._sample_base_system(
                    rng,
                    num_variables,
                    num_exogenous,
                    min_edges=2,
                    p=p,
                    s=s,
                )
                for _ in range(num_systems)
            ]

        # Enough live edges that nested dropout can separate the classes
        # while still leaving the full graph connected to x_t.
        min_edges = max(2, num_systems)
        base = self._sample_base_system(
            rng,
            num_variables,
            num_exogenous,
            min_edges=min_edges,
            p=p,
            s=s,
        )
        return self._systems_by_edge_dropout(rng, base, num_systems)

    def sample_exogenous_signal(
        self,
        rng: np.random.RandomState,
        seq_length: int,
        num_exogenous: int,
        normalize: bool = True,
    ) -> np.ndarray:
        """Sample one exogenous trajectory ``x_{1:T}`` of shape ``(T, q)``.

        The paper leaves the law of ``x_t`` unspecified. Each channel is drawn
        from :class:`s2generator.excitation.Excitation` (mixture distributions,
        ARMA, or intrinsic-mode functions under the default weights) and, by
        default, standardized to zero mean and unit variance so the scale of
        ``B_j`` stays meaningful.

        :param rng: Random source shared with the excitation generator.
        :param seq_length: Number of time steps ``T``.
        :param num_exogenous: Channel count ``q``.
        :param normalize: Standardize each channel.
        :return: Array of shape ``(seq_length, num_exogenous)``.
        """
        if not isinstance(rng, np.random.RandomState):
            raise TypeError("rng must be numpy.random.RandomState.")
        seq_length = _require_int(seq_length, "seq_length", minimum=2)
        num_exogenous = _require_int(num_exogenous, "num_exogenous", minimum=1)

        signal = self.excitation.generate(
            rng=rng,
            seq_length=seq_length,
            num_channels=num_exogenous,
            normalization=None,
        )
        signal = np.asarray(signal, dtype=np.float64)
        if signal.shape != (seq_length, num_exogenous):
            signal = np.reshape(signal, (seq_length, num_exogenous))
        signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)

        if not normalize:
            return signal

        for channel in range(num_exogenous):
            column = signal[:, channel]
            center = float(np.mean(column))
            spread = float(np.std(column))
            if not np.isfinite(spread) or spread < 1e-8:
                column = rng.normal(0.0, 1.0, size=seq_length)
                center = float(np.mean(column))
                spread = float(np.std(column))
            signal[:, channel] = (column - center) / spread
        return signal

    @staticmethod
    def warp_exogenous_signal(exogenous: np.ndarray, omega: float) -> np.ndarray:
        """Replay ``exogenous`` at playback speed ``omega``.

        ``omega = 1`` returns the series unchanged. ``omega = 2`` plays the
        same pattern twice over the original window (a faster exogenous
        signal). ``omega = 0.5`` stretches the first half of the pattern across
        the window. Channels share one speed, matching Figure 2 (right).

        :param exogenous: Base signal of shape ``(T, q)`` or ``(T,)``.
        :param omega: Positive playback speed.
        :return: Warped signal with the same shape as ``exogenous``.
        """
        signal = np.asarray(exogenous, dtype=np.float64)
        squeezed = signal.ndim == 1
        if squeezed:
            signal = signal[:, None]
        if signal.ndim != 2:
            raise ValueError(
                f"exogenous must have shape (T, q) or (T,), got {signal.shape}."
            )
        speed = float(omega)
        if speed <= 0.0:
            raise ValueError(f"omega must be positive, got {speed}.")

        length = int(signal.shape[0])
        if length < 2:
            raise ValueError("Warping needs at least two time steps.")
        if speed == 1.0:
            warped = signal.copy()
        else:
            position = np.mod(
                np.arange(length, dtype=np.float64) * speed, float(length)
            )
            left = np.floor(position).astype(int)
            left = np.clip(left, 0, length - 1)
            fraction = position - left
            right = (left + 1) % length
            warped = (1.0 - fraction)[:, None] * signal[left] + fraction[
                :, None
            ] * signal[right]

        if squeezed:
            return warped[:, 0]
        return warped

    def partition_omega_range(self, num_classes: int) -> List[Tuple[float, float]]:
        """Split ``[omega_min, omega_max]`` into ``num_classes`` contiguous buckets.

        Bucket ``c`` is the speed interval of class ``c``. The last bucket ends
        at ``omega_max``.
        """
        num_classes = _require_int(num_classes, "num_classes", minimum=1)
        edges = np.linspace(self.omega_min, self.omega_max, num_classes + 1)
        return [
            (float(edges[index]), float(edges[index + 1]))
            for index in range(num_classes)
        ]

    def _stack_dataset(
        self,
        series: List[np.ndarray],
        labels: List[int],
        exogenous_rows: List[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch = np.stack(series, axis=0).astype(self.dtype, copy=False)
        label_array = np.asarray(labels, dtype=np.int64)
        covariates = np.stack(exogenous_rows, axis=0).astype(self.dtype, copy=False)
        return batch, label_array, covariates

    def invoke_structural_variation(
        self,
        num_classes: int,
        num_variables: int,
        num_samples: int,
        seq_length: int = 256,
        num_exogenous: Optional[int] = None,
        rng: Optional[np.random.RandomState] = None,
        seed: Optional[int] = None,
        burn_in: Optional[int] = None,
        return_metadata: bool = False,
    ) -> Union[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, Dict[str, object]],
    ]:
        """Generate a dataset whose labels are structural regimes.

        One base VARX graph is initialized in :meth:`create_systems`. Class
        ``c`` is the graph with a nested subset of those edges removed
        (Appendix C.1: "class-specific edge dropout applied to a shared base
        dependency graph"). Sample ``i`` of every class is driven by the same
        exogenous trajectory ``x^{(i)}``, so the label is carried by the
        dependency structure rather than by a different input.

        Rows are stored class-major: index ``c * num_samples + i`` is sample
        ``i`` of class ``c`` and uses exogenous row ``i``.

        :param num_classes: Number of labels ``C``.
        :param num_variables: Endogenous dimension ``d``.
        :param num_samples: Series per class.
        :param seq_length: Length ``T`` of each returned series.
        :param num_exogenous: Exogenous dimension. ``None`` samples it.
        :param rng: Random source. Mutually exclusive with ``seed``.
        :param seed: Seed used when ``rng`` is omitted.
        :param burn_in: Warm-start length. ``None`` uses the pipeline default.
        :param return_metadata: Also return systems, exogenous inputs, and
            edge counts.
        :return: ``series`` of shape ``(C * n, T, d)`` and integer ``labels``.
            With ``return_metadata``, a third dict is returned.
        """
        num_classes = _require_int(num_classes, "num_classes", minimum=1)
        num_variables = _require_int(num_variables, "num_variables", minimum=1)
        num_samples = _require_int(num_samples, "num_samples", minimum=1)
        seq_length = _require_int(seq_length, "seq_length", minimum=2)
        random = self._resolve_rng(rng, seed)
        horizon_burn = (
            self.burn_in if burn_in is None else _require_int(burn_in, "burn_in", 0)
        )
        exogenous_dim = self._resolve_exogenous_dim(random, num_exogenous)

        systems = self.create_systems(
            random,
            num_variables=num_variables,
            num_exogenous=exogenous_dim,
            num_systems=num_classes,
            edge_dropout=True,
        )
        base_exogenous = np.stack(
            [
                self.sample_exogenous_signal(random, seq_length, exogenous_dim)
                for _ in range(num_samples)
            ],
            axis=0,
        )

        series: List[np.ndarray] = []
        labels: List[int] = []
        exogenous_rows: List[np.ndarray] = []
        for class_index, system in enumerate(systems):
            for sample_index in range(num_samples):
                covariates = base_exogenous[sample_index]
                response = system.unroll(covariates, random, burn_in=horizon_burn)
                series.append(response)
                labels.append(class_index)
                exogenous_rows.append(covariates)

        batch, label_array, covariates = self._stack_dataset(
            series, labels, exogenous_rows
        )
        if not return_metadata:
            return batch, label_array

        metadata: Dict[str, object] = {
            "mechanism": "structural",
            "systems": systems,
            "base_exogenous": base_exogenous.astype(self.dtype, copy=False),
            "exogenous": covariates,
            "edge_counts": [system.n_edges for system in systems],
            "burn_in": horizon_burn,
            "num_exogenous": exogenous_dim,
        }
        return batch, label_array, metadata

    def invoke_signal_variation(
        self,
        num_classes: int,
        num_variables: int,
        num_samples: int,
        seq_length: int = 256,
        num_exogenous: Optional[int] = None,
        rng: Optional[np.random.RandomState] = None,
        seed: Optional[int] = None,
        burn_in: Optional[int] = None,
        return_metadata: bool = False,
    ) -> Union[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, Dict[str, object]],
    ]:
        """Generate a dataset whose labels are exogenous playback speeds.

        One VARX system is initialized and shared by every class (Section 3.2:
        "the underlying dependency structure remains fixed"). For each sample
        index a single base exogenous pattern is drawn. Class ``c`` replays
        that pattern at a speed drawn from its bucket of
        ``[omega_min, omega_max]``, which is the warping mechanism in
        Figure 2 (right) and Algorithm 2.

        The duplicated class loop and the per-class coefficient draw in the
        printed Algorithm 2 are not reproduced; both contradict the section
        text and the figure.

        :return: ``series`` of shape ``(C * n, T, d)`` and integer ``labels``.
            Metadata, when requested, includes the shared system, the base
            patterns, the warped inputs, the sampled speeds, and the buckets.
        """
        num_classes = _require_int(num_classes, "num_classes", minimum=1)
        num_variables = _require_int(num_variables, "num_variables", minimum=1)
        num_samples = _require_int(num_samples, "num_samples", minimum=1)
        seq_length = _require_int(seq_length, "seq_length", minimum=2)
        random = self._resolve_rng(rng, seed)
        horizon_burn = (
            self.burn_in if burn_in is None else _require_int(burn_in, "burn_in", 0)
        )
        exogenous_dim = self._resolve_exogenous_dim(random, num_exogenous)

        system = self.create_systems(
            random,
            num_variables=num_variables,
            num_exogenous=exogenous_dim,
            num_systems=1,
            edge_dropout=False,
        )[0]
        buckets = self.partition_omega_range(num_classes)
        base_exogenous = np.stack(
            [
                self.sample_exogenous_signal(random, seq_length, exogenous_dim)
                for _ in range(num_samples)
            ],
            axis=0,
        )

        series: List[np.ndarray] = []
        labels: List[int] = []
        exogenous_rows: List[np.ndarray] = []
        omegas: List[float] = []
        for class_index, (low, high) in enumerate(buckets):
            for sample_index in range(num_samples):
                speed = float(low if high <= low else random.uniform(low, high))
                covariates = self.warp_exogenous_signal(
                    base_exogenous[sample_index], speed
                )
                response = system.unroll(covariates, random, burn_in=horizon_burn)
                series.append(response)
                labels.append(class_index)
                exogenous_rows.append(covariates)
                omegas.append(speed)

        batch, label_array, covariates = self._stack_dataset(
            series, labels, exogenous_rows
        )
        if not return_metadata:
            return batch, label_array

        metadata: Dict[str, object] = {
            "mechanism": "signal",
            "systems": [system],
            "base_exogenous": base_exogenous.astype(self.dtype, copy=False),
            "exogenous": covariates,
            "omegas": np.asarray(omegas, dtype=np.float64),
            "buckets": buckets,
            "edge_counts": [system.n_edges],
            "burn_in": horizon_burn,
            "num_exogenous": exogenous_dim,
        }
        return batch, label_array, metadata

    def _smooth(self, batch: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
        """Appendix C.2: Gaussian filter with a bandwidth drawn per series."""
        smoothed = np.empty_like(batch)
        low, high = self.sigma_range
        for index in range(batch.shape[0]):
            sigma = float(low if high <= low else rng.uniform(low, high))
            sigma = max(sigma, 1e-6)
            for channel in range(batch.shape[2]):
                smoothed[index, :, channel] = gaussian_smoothing(
                    batch[index, :, channel], sigma=sigma
                )
        return smoothed

    def _inject_point_spikes(
        self, batch: np.ndarray, rng: np.random.RandomState
    ) -> np.ndarray:
        """Appendix C.2: ``y'_t = y_t + s`` at ``n_s`` uniform time indices.

        The same amplitude is added to every endogenous channel, matching the
        vector update ``y_t + s · 1``.
        """
        spiked = batch.copy()
        n_low, n_high = self.spike_num_range
        amp_low, amp_high = self.spike_amp_range
        length = spiked.shape[1]
        for index in range(spiked.shape[0]):
            n_spikes = int(rng.randint(n_low, n_high + 1))
            n_spikes = min(n_spikes, length)
            if n_spikes <= 0:
                continue
            positions = rng.choice(length, size=n_spikes, replace=False)
            if amp_high <= amp_low:
                amplitudes = np.full(n_spikes, amp_low, dtype=np.float64)
            else:
                amplitudes = rng.uniform(amp_low, amp_high, size=n_spikes)
            for position, amplitude in zip(positions.tolist(), amplitudes.tolist()):
                spiked[index, int(position), :] += float(amplitude)
        return spiked

    def _inject_kernel_spikes(
        self,
        batch: np.ndarray,
        rng: np.random.RandomState,
        kernel: str,
    ) -> np.ndarray:
        """TiRex-style localized spikes from :func:`spike_injection`, per channel."""
        if kernel not in _SPIKE_KERNELS:
            raise ValueError(
                f"spike_kernel must be one of {_SPIKE_KERNELS}, got {kernel!r}."
            )
        spiked = batch.copy()
        n_low, n_high = self.spike_num_range
        for index in range(spiked.shape[0]):
            n_spikes = int(rng.randint(n_low, n_high + 1))
            for channel in range(spiked.shape[2]):
                spiked[index, :, channel] = spike_injection(
                    spiked[index, :, channel],
                    num_spikes=n_spikes,
                    amplitude_range=self.spike_amp_range,
                    kernel=kernel,
                    rng=rng,
                )
        return spiked

    def _nonlinear(
        self,
        batch: np.ndarray,
        rng: np.random.RandomState,
        nonlinearity: Optional[str],
    ) -> np.ndarray:
        """Appendix C.2: one of ``tanh``, ``sin``, ``ReLU``, ``|·|`` per series."""
        transformed = np.empty_like(batch)
        for index in range(batch.shape[0]):
            name = nonlinearity
            if name is None:
                name = str(rng.choice(list(_NONLINEARITIES)))
            transformed[index] = _apply_nonlinearity(batch[index], name)
        return transformed

    def _resize(self, series: np.ndarray, target_length: int) -> np.ndarray:
        """Linear resize of a ``(T, d)`` series onto ``target_length`` steps."""
        length, dimension = series.shape
        if length == target_length:
            return series.copy()
        source = np.linspace(0.0, 1.0, length)
        grid = np.linspace(0.0, 1.0, target_length)
        resized = np.empty((target_length, dimension), dtype=np.float64)
        for channel in range(dimension):
            resized[:, channel] = np.interp(grid, source, series[:, channel])
        return resized

    def _normalize_series(self, series: np.ndarray) -> np.ndarray:
        """Per-channel z-score. A constant or non-finite channel is left as-is."""
        normalized = z_score_normalization(series)
        if normalized is None:
            return series.copy()
        normalized = np.asarray(normalized, dtype=np.float64)
        if normalized.shape != series.shape or not np.all(np.isfinite(normalized)):
            fallback = series.copy()
            for channel in range(series.shape[1]):
                column = series[:, channel]
                spread = float(np.std(column))
                if np.isfinite(spread) and spread >= 1e-8:
                    fallback[:, channel] = (column - float(np.mean(column))) / spread
            return fallback
        return normalized

    def _mixup(
        self,
        batch: np.ndarray,
        labels: np.ndarray,
        rng: np.random.RandomState,
        target_length: Optional[int],
        num_mixes: Optional[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Appendix C.3 / Algorithm 3, adapted to a rectangular batch.

        Each mix resamples ``k ~ U{1, ..., K_max}`` normalized series, forms
        Dirichlet weights, and assigns the label of the heaviest component
        when its weight reaches ``mixup_threshold``.
        """
        n_samples = int(batch.shape[0])
        length = (
            int(target_length) if target_length is not None else int(batch.shape[1])
        )
        if length < 1:
            raise ValueError("target_length must be positive.")
        mixes = (
            n_samples if num_mixes is None else _require_int(num_mixes, "num_mixes", 1)
        )
        label_array = np.asarray(labels)
        if label_array.shape[0] != n_samples:
            raise ValueError(
                f"labels length {label_array.shape[0]} does not match batch size {n_samples}."
            )

        prepared = [
            self._resize(self._normalize_series(batch[index]), length)
            for index in range(n_samples)
        ]
        mixed = np.empty((mixes, length, batch.shape[2]), dtype=np.float64)
        mixed_labels = np.empty(mixes, dtype=label_array.dtype)

        for index in range(mixes):
            k = int(rng.randint(1, self.mixup_k_max + 1))
            replace = k > n_samples
            chosen = rng.choice(n_samples, size=k, replace=replace)
            weights = np.ones(k, dtype=np.float64)
            if k > 1:
                concentration = np.full(k, self.mixup_alpha, dtype=np.float64)
                for _ in range(self.mixup_max_trials):
                    weights = rng.dirichlet(concentration)
                    if float(weights.max()) + 1e-12 >= self.mixup_threshold:
                        break
            parts = [prepared[int(item)] for item in chosen]
            combined = _convex_mix(parts, weights)
            if self.mixup_noise_std > 0.0:
                combined = combined + rng.normal(
                    0.0, self.mixup_noise_std, size=combined.shape
                )
            dominant = int(np.argmax(weights))
            mixed[index] = combined
            mixed_labels[index] = label_array[int(chosen[dominant])]
        return mixed, mixed_labels

    def augmentation(
        self,
        series: np.ndarray,
        labels: Optional[np.ndarray] = None,
        rng: Optional[np.random.RandomState] = None,
        seed: Optional[int] = None,
        kind: str = "random",
        nonlinearity: Optional[str] = None,
        spike_kernel: Optional[str] = None,
        target_length: Optional[int] = None,
        num_mixes: Optional[int] = None,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Apply the TimEE augmentations from Appendix C.2 and C.3.

        Series-level transforms, in the order listed in the paper, are:

        1. Gaussian smoothing (:func:`s2generator.utils.gaussian_smoothing`),
           bandwidth ``σ ~ U(σ_min, σ_max)`` drawn independently per series.
        2. Spike injection. The default is the paper's point update
           ``y'_t = y_t + s · 1``. Passing ``spike_kernel`` switches to the
           localized kernels in :func:`s2generator.augmentation.spike_injection`.
        3. A pointwise nonlinearity drawn from ``{tanh, sin, relu, abs}``.

        ``kind="mixup"`` runs Algorithm 3: z-score, resize, Dirichlet convex
        combination, and a hard pseudo-label from the largest weight.
        Two-series mixes go through :func:`time_series_mixup`.

        :param series: ``(N, T, d)``, ``(N, T)``, or ``(T,)``.
        :param labels: Required for mixup. Returned unchanged for the other kinds.
        :param kind: ``"smooth"``, ``"spike"``, ``"nonlinear"``, ``"all"``,
            ``"random"``, or ``"mixup"``.
        :param nonlinearity: Force one nonlinearity instead of sampling it.
        :param spike_kernel: ``"gaussian"``, ``"triangular"``, or ``"rectangular"``.
        :param target_length: Output length of each mixed series.
        :param num_mixes: How many mixed series to draw. Defaults to ``N``.
        :return: The augmented batch. Labels are returned as well when they
            were passed in, and always for mixup.
        """
        if nonlinearity is not None and nonlinearity not in _NONLINEARITIES:
            raise ValueError(
                f"nonlinearity must be one of {_NONLINEARITIES}, got {nonlinearity!r}."
            )
        known = {"smooth", "spike", "nonlinear", "all", "random", "mixup"}
        if kind not in known:
            raise ValueError(f"kind must be one of {sorted(known)}, got {kind!r}.")

        random = self._resolve_rng(rng, seed)
        batch, rank = _coerce_series(series)

        if kind == "mixup":
            if labels is None:
                raise ValueError(
                    "mixup requires labels so a pseudo-label can be assigned."
                )
            mixed, mixed_labels = self._mixup(
                batch,
                np.asarray(labels),
                random,
                target_length=target_length,
                num_mixes=num_mixes,
            )
            mixed = mixed.astype(self.dtype, copy=False)
            if rank == 2:
                mixed = mixed[:, :, 0]
            return mixed, np.asarray(mixed_labels)

        transformed = batch
        if kind == "random":
            transformed = self._augment_random(
                batch, random, nonlinearity, spike_kernel
            )
        elif kind == "smooth":
            transformed = self._smooth(batch, random)
        elif kind == "spike":
            transformed = self._spike(batch, random, spike_kernel)
        elif kind == "nonlinear":
            transformed = self._nonlinear(batch, random, nonlinearity)
        elif kind == "all":
            transformed = self._smooth(batch, random)
            transformed = self._spike(transformed, random, spike_kernel)
            transformed = self._nonlinear(transformed, random, nonlinearity)

        restored = _restore_series(transformed, rank).astype(self.dtype, copy=False)
        if labels is None:
            return restored
        return restored, np.asarray(labels)

    def _spike(
        self,
        batch: np.ndarray,
        rng: np.random.RandomState,
        spike_kernel: Optional[str],
    ) -> np.ndarray:
        if spike_kernel is None:
            return self._inject_point_spikes(batch, rng)
        return self._inject_kernel_spikes(batch, rng, spike_kernel)

    def _augment_random(
        self,
        batch: np.ndarray,
        rng: np.random.RandomState,
        nonlinearity: Optional[str],
        spike_kernel: Optional[str],
    ) -> np.ndarray:
        """Apply each series-level transform independently with ``aug_prob``."""
        output = batch.copy()
        for index in range(batch.shape[0]):
            piece = batch[index : index + 1]
            applied = False
            if float(rng.rand()) < self.aug_prob:
                piece = self._smooth(piece, rng)
                applied = True
            if float(rng.rand()) < self.aug_prob:
                piece = self._spike(piece, rng, spike_kernel)
                applied = True
            if float(rng.rand()) < self.aug_prob:
                piece = self._nonlinear(piece, rng, nonlinearity)
                applied = True
            if not applied:
                branch = int(rng.randint(0, 3))
                if branch == 0:
                    piece = self._smooth(piece, rng)
                elif branch == 1:
                    piece = self._spike(piece, rng, spike_kernel)
                else:
                    piece = self._nonlinear(piece, rng, nonlinearity)
            output[index] = piece[0]
        return output
