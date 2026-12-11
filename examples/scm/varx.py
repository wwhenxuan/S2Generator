r"""
TimEE: classification series from a VARX prior
===============================================

`TimEE <https://arxiv.org/abs/2607.07500>`_ (Küken et al., 2026) builds time-series classification tasks with a vector autoregression with exogenous inputs (VARX; Lütkepohl, 2005).
The endogenous series obeys

.. math::

   y_t = \sum_{k=1}^{p} A_k y_{t-k} + \sum_{j=0}^{s} B_j x_{t-j} + \varepsilon_t,
   \qquad \varepsilon_t \sim \mathcal{N}(0, \Sigma).

Class identity is part of the generative process, not a label attached afterwards.
Figure 2 of the paper uses two mechanisms:

* **Structural variation.** Every class is driven by the same exogenous trajectories :math:`x`.
  Classes differ by the dependency graph: nested edge dropout on one shared sparse graph.
  Class 0 keeps every edge; later classes drop successively more.
* **Signal variation.** Every class shares one VARX.
  Each sample draws one base exogenous signal and replays it at a speed taken from that class's bucket of :math:`[\omega_{\min}, \omega_{\max}]`.
  :math:`\omega = 1` is the original signal; :math:`\omega = 2` plays the same pattern twice inside the window.

Appendix Algorithms 1–2 disagree with that text: coefficients are redrawn inside the class loop, and Algorithm 2 nests a second class loop.
This example follows Section 3.2, Figure 2, and the appendix prose.
Structural variation is edge dropout on a shared graph, and signal variation is a playback speed under a fixed :math:`(A_k, B_j)`.

The paper does not specify the law of :math:`x_t`.
By default each channel is drawn from :mod:`s2generator.excitation` (a mixture distribution, ARMA, or an intrinsic mode function) and then standardized.

Reference: Küken, J., Hoo, S. B., Mráz, M., Hutter, F., and Purucker, L. (2026). *TimEE: End-to-end Time Series Classification via In-Context Learning*. arXiv:2607.07500.
"""

import numpy as np
import matplotlib.pyplot as plt

from s2generator.scm import VARXPipeline

COLORS = ["#2c7fb8", "#e6550d", "#31a354"]
EXOGENOUS_COLOR = "#4a4a4a"
MIX_COLOR = "#6a51a3"


def _style_axis(ax, ylabel):
    """Quiet axes: no top or right spine, a light horizontal grid, shared limits."""
    ax.set_ylabel(ylabel, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#bdbdbd")
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.grid(axis="y", color="#f0f0f0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, labelsize=8, colors="#555555")
    ax.set_xlim(0, seq_length - 1)


def _annotate(ax, text, color):
    """Right-aligned note that stays out of the lower-left of the trace."""
    ax.text(
        0.012,
        0.90,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=color,
    )


# Lag orders stay near the paper's figure (at most 3) so dropped edges are easy to see.
# create_systems initializes A_k, B_j, and a diagonal Sigma, and keeps the
# autoregressive companion radius at or below rho_max so the recursion does not diverge.
pipe = VARXPipeline(
    p_min=1,
    p_max=3,
    s_min=0,
    s_max=2,
    omega_min=0.5,
    omega_max=2.5,
    burn_in=48,
    coeff_scale=0.8,
    noise_std_range=(0.02, 0.05),
    sigma_range=(2.0, 2.0),
    spike_num_range=(3, 3),
    spike_amp_range=(1.2, 1.2),
)
print(pipe)

# %%
# 1. Structural variation
# -----------------------
#
# The same exogenous path is fed through three nested subgraphs.
# Rows are stored class-major: row ``c * num_samples + i`` is sample ``i`` of class ``c``, and it uses the same exogenous input as sample ``i`` of class 0.

num_classes, num_samples, seq_length = 3, 4, 200
series, labels, meta = pipe.invoke_structural_variation(
    num_classes=num_classes,
    num_variables=2,
    num_samples=num_samples,
    seq_length=seq_length,
    num_exogenous=1,
    seed=5,
    return_metadata=True,
)

print("series", series.shape, "labels", labels.tolist())
for system in meta["systems"]:
    print(system)

# One sample index must share its exogenous input across classes.
shared = [
    np.max(np.abs(meta["exogenous"][c * num_samples] - meta["base_exogenous"][0]))
    for c in range(num_classes)
]
print(
    "max |x_class - x_base| for sample 0:",
    [float(value) for value in shared],
)

fig, axes = plt.subplots(4, 1, figsize=(10.2, 7.0), sharex=True)
axes[0].plot(meta["base_exogenous"][0, :, 0], color=EXOGENOUS_COLOR, lw=1.15)
_style_axis(axes[0], "exogenous")
axes[0].set_title(
    "Structural variation: one exogenous path, nested edge dropout",
    loc="left",
    fontsize=12,
    pad=8,
)
axes[0].plot([], [], color="#333333", lw=1.35, label="channel 0")
axes[0].plot([], [], color="#333333", lw=1.05, ls="--", label="channel 1")
axes[0].legend(frameon=False, ncol=2, loc="lower right")

for class_index, system in enumerate(meta["systems"]):
    row = class_index * num_samples
    ax = axes[class_index + 1]
    color = COLORS[class_index]
    ax.plot(series[row, :, 0], color=color, lw=1.35)
    ax.plot(series[row, :, 1], color=color, lw=1.05, ls="--")
    _style_axis(ax, f"class {class_index}")
    _annotate(ax, f"{system.n_edges} edges", color)

axes[-1].set_xlabel("time", fontsize=9)
fig.tight_layout()
plt.show()

# %%
# What the figure shows
# ---------------------
#
# Class 0 keeps every edge, so the endogenous series follows the swings of the exogenous input.
# After classes 1 and 2 drop edges, the same :math:`x` no longer enters :math:`y` in the same way: some channels lose amplitude, and some almost stop reproducing that path.

# %%
# 2. Signal variation
# -------------------
#
# Only one VARX is initialized.
# The three classes play one base exogenous signal at different speeds, taken from disjoint intervals.
# The plot uses sample 0 of each class; those three series come from that single base signal.

signal, signal_labels, signal_meta = pipe.invoke_signal_variation(
    num_classes=num_classes,
    num_variables=1,
    num_samples=num_samples,
    seq_length=seq_length,
    num_exogenous=1,
    seed=0,
    return_metadata=True,
)

print("series", signal.shape)
print(signal_meta["systems"][0])
print("speed buckets", signal_meta["buckets"])
sample0_omega = signal_meta["omegas"][::num_samples]
print("playback speed of sample 0 in each class:", np.round(sample0_omega, 3))

fig, axes = plt.subplots(num_classes + 1, 1, figsize=(10.2, 7.2), sharex=True)
for class_index, speed in enumerate(sample0_omega):
    row = class_index * num_samples
    color = COLORS[class_index]
    axes[0].plot(signal_meta["exogenous"][row, :, 0], color=color, lw=1.15)
    axes[class_index + 1].plot(signal[row, :, 0], color=color, lw=1.2)
    _style_axis(axes[class_index + 1], f"class {class_index}")
    _annotate(axes[class_index + 1], f"ω = {speed:.2f}", color)

_style_axis(axes[0], "warped x")
axes[0].set_title(
    "Signal variation: one VARX, class-specific playback speed",
    loc="left",
    fontsize=12,
    pad=8,
)
axes[-1].set_xlabel("time", fontsize=9)
fig.tight_layout()
plt.show()

# %%
# Playback speed
# --------------
#
# A smaller :math:`\omega` stretches the base signal.
# A larger :math:`\omega` fits more swings into the same window.
# Because :math:`B_j` is left unchanged, that speed difference shows up in the endogenous series, and the classes no longer share one :math:`y`.

# %%
# 3. Augmentations from the paper
# -------------------------------
#
# Appendix C.2 applies three transforms to a single series: Gaussian smoothing with a sampled bandwidth (:func:`s2generator.utils.gaussian_smoothing`), point spikes :math:`y_t + s \cdot 1`, and a pointwise nonlinearity drawn from :math:`\{\tanh, \sin, \mathrm{ReLU}, |\cdot|\}`.
# Appendix C.3 then mixes series with Dirichlet weights.
# A two-series mix goes through :func:`s2generator.augmentation.time_series_mixup`, and the pseudo-label is the class with the largest weight.
#
# The single-series transforms use channel 0 of class 0 from the structural batch.
# The mix combines that series with class 2.

demo = series[0:1, :, 0:1]
smooth = pipe.augmentation(demo, kind="smooth", seed=0)
spikes = pipe.augmentation(demo, kind="spike", seed=1)
folded = pipe.augmentation(demo, kind="nonlinear", nonlinearity="relu", seed=0)

left = series[0, :, 0]
right = series[2 * num_samples, :, 0]
left_n = (left - left.mean()) / left.std()
right_n = (right - right.mean()) / right.std()
mixed_series, mixed_label = pipe.augmentation(
    np.stack([left_n, right_n], axis=0),
    labels=np.array([0, 2]),
    kind="mixup",
    num_mixes=1,
    seed=2,
)
print("mixup pseudo-label:", int(mixed_label[0]))

original = demo[0, :, 0]
transforms = [
    (smooth[0, :, 0], "Gaussian smooth, σ = 2", COLORS[0]),
    (spikes[0, :, 0], "point spikes", COLORS[1]),
    (folded[0, :, 0], "ReLU", COLORS[2]),
]

fig, axes = plt.subplots(5, 1, figsize=(10.2, 8.4), sharex=True)
axes[0].plot(original, color=EXOGENOUS_COLOR, lw=1.2)
_style_axis(axes[0], "value")
axes[0].set_title(
    "Appendix C.2–C.3 augmentations",
    loc="left",
    fontsize=12,
    pad=8,
)
_annotate(axes[0], "original", EXOGENOUS_COLOR)

for ax, (values, name, color) in zip(axes[1:4], transforms):
    ax.plot(original, color="#c8c8c8", lw=0.9, zorder=1)
    ax.plot(values, color=color, lw=1.25, zorder=2)
    _style_axis(ax, "value")
    _annotate(ax, name, color)

axes[4].plot(left_n, color=COLORS[0], lw=0.95, alpha=0.45, label="class 0")
axes[4].plot(right_n, color=COLORS[2], lw=0.95, alpha=0.45, label="class 2")
axes[4].plot(mixed_series[0], color=MIX_COLOR, lw=1.45, label="mix")
_style_axis(axes[4], "value")
mix_legend = axes[4].legend(
    frameon=True,
    ncol=3,
    loc="upper left",
    fontsize=8,
    title=f"mixup, pseudo-label {int(mixed_label[0])}",
)
mix_legend.get_frame().set_facecolor("white")
mix_legend.get_frame().set_edgecolor("#e4e4e4")
mix_legend.get_frame().set_linewidth(0.5)
mix_legend.get_title().set_fontsize(8)
mix_legend.get_title().set_color(MIX_COLOR)
axes[-1].set_xlabel("time", fontsize=9)
fig.tight_layout()
plt.show()
