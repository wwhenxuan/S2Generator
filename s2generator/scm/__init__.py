# -*- coding: utf-8 -*-
"""
Synthetic Multivariate Coupling (SCM) module for dataset construction.

This module implements the dataset construction methods from four papers:

1. **Synthetic multivariate coupling pipeline** (TiRex-2, Podest et al., 2026)
   - Identity / pass-through coupling
   - Functional coupling (deterministic covariate transformations)
   - Linear mixing (shared latent factors)
   - Cointegration (shared stochastic trends)
   - Linear structural causal models (lagged DAG-based dependencies)
   - Nonlinear structural causal models (with modulation gates)
   - Post-processing (time warping, masking, discretization, etc.)

2. **CAUKER: Causal-Kernel Generation** (Xie et al., 2025)
   - GP kernel bank with 36 composite kernel variants
   - Mean function bank (zero, linear, exponential, sparse anomalies)
   - Activation function bank (linear, ReLU, sigmoid, sin, modulo, Leaky ReLU)
   - Random DAG generation with topological SCM propagation
   - 5-step pipeline: kernel sampling → composition → GP generation →
     activation sampling → causal graph propagation

3. **SCM prior pipeline** (TabPFN-3, Prior Labs Team, 2026, Section 2.5)
   - Expanded DAG generation algorithms (chain, fork, collider, random,
     scale-free, bipartite)
   - Rich combiner mechanisms (linear, MLP, polynomial, multiplicative,
     periodic, maxmin)
   - IID Gaussian noise for exogenous (root) nodes
   - Extended activation bank with high-frequency oscillators
   - Categorical variables (quantile binning of feature columns)
   - Many-class target (quantile binning of a target node)
   - Post-processing (outliers, missing values, scale-shift)

4. **TimEE VARX prior** (Küken et al., 2026)
   - VARX / ARX recursion with sparse stationary coefficient matrices
   - Structural variation: class-specific edge dropout on one shared graph,
     driven by the same exogenous trajectories
   - Signal variation: one shared VARX, class identity from the playback
     speed of the exogenous signal
   - Appendix C.2–C.3 augmentations (smoothing, spikes, nonlinear maps, mixup)

The module provides both individual coupling mechanisms and unified pipeline
interfaces (`CouplingPipeline`, `CaukerPipeline`, `SCMPriorPipeline`,
`VARXPipeline`) for end-to-end dataset construction.

References:
    - Podest, P., et al. (2026). TiRex-2: Generalizing TiRex to Multivariate
      Data and Streaming. arXiv:2607.01204v1.
    - Xie, S., et al. (2025). CAUKER: Classification Time Series Foundation
      Models Can Be Pretrained on Synthetic Data Only. arXiv:2508.02879v3.
    - Prior Labs Team (2026). TabPFN-3: Technical Report.
      arXiv:2605.13986v2.
    - Küken, J., Hoo, S. B., Mráz, M., Hutter, F., and Purucker, L. (2026).
      TimEE: End-to-end Time Series Classification via In-Context Learning.
      arXiv:2607.07500.

Created on 2026/08/12
@author: Ruizhe Wang
@email: changewam6@gmail.com
@url: https://github.com/wwhenxuan/S2Generator
"""

__all__ = [
    # Base class
    "BaseCoupling",
    # Coupling mechanisms (TiRex-2)
    "IdentityCoupling",
    "UnivariatePassThrough",
    "FunctionalCoupling",
    "LinearMixing",
    "Cointegration",
    "LinearSCM",
    "NonlinearSCM",
    # Post-processing (TiRex-2)
    "PostProcessor",
    "variate_permutation",
    "smooth_time_warping",
    "patch_masking",
    "partial_future_observability",
    "value_discretization",
    "time_discretization",
    # CAUKER pipeline
    "CaukerPipeline",
    # SCM prior pipeline (TabPFN-3)
    "SCMPriorPipeline",
    # TimEE VARX prior
    "VARXPipeline",
    "VARXSystem",
    # Unified interfaces
    "CouplingPipeline",
]

# --- Optional coupling mechanisms (Identity / LinearSCM / ...) ---
try:
    from s2generator.scm.coupling import (
        BaseCoupling,
        IdentityCoupling,
        UnivariatePassThrough,
        FunctionalCoupling,
        LinearMixing,
        Cointegration,
        LinearSCM,
        NonlinearSCM,
        PostProcessor,
        variate_permutation,
        smooth_time_warping,
        patch_masking,
        partial_future_observability,
        value_discretization,
        time_discretization,
        CouplingPipeline,
    )
except ImportError:
    BaseCoupling = None  # type: ignore[assignment]
    IdentityCoupling = None  # type: ignore[assignment]
    UnivariatePassThrough = None  # type: ignore[assignment]
    FunctionalCoupling = None  # type: ignore[assignment]
    LinearMixing = None  # type: ignore[assignment]
    Cointegration = None  # type: ignore[assignment]
    LinearSCM = None  # type: ignore[assignment]
    NonlinearSCM = None  # type: ignore[assignment]
    PostProcessor = None  # type: ignore[assignment]
    variate_permutation = None  # type: ignore[assignment]
    smooth_time_warping = None  # type: ignore[assignment]
    patch_masking = None  # type: ignore[assignment]
    partial_future_observability = None  # type: ignore[assignment]
    value_discretization = None  # type: ignore[assignment]
    time_discretization = None  # type: ignore[assignment]
    CouplingPipeline = None  # type: ignore[assignment]

# --- CAUKER pipeline (Xie et al., 2025) ---
from s2generator.scm.cauker import CaukerPipeline

# --- SCM prior pipeline (TabPFN-3) ---
from s2generator.scm.scm_prior import SCMPriorPipeline

# --- TimEE VARX prior (Küken et al., 2026) ---
from s2generator.scm.varx import VARXPipeline, VARXSystem
