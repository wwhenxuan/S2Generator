# -*- coding: utf-8 -*-
"""
Tests for the TimEE VARX prior (Küken et al., 2026, arXiv:2607.07500).

Created on 2026/12/04
@author: Whenxuan Wang
@email: wwhenxuan@gmail.com
"""

import unittest

import numpy as np

from s2generator.augmentation import time_series_mixup
from s2generator.scm.varx import (
    VARXPipeline,
    VARXSystem,
    _convex_mix,
    _dropout_counts,
)


def _pipeline(**overrides) -> VARXPipeline:
    """A small, deterministic pipeline used by the sampling tests."""
    config = dict(
        p_min=1,
        p_max=3,
        s_min=0,
        s_max=2,
        edge_keep_prob=0.7,
        max_edge_dropout=0.5,
        rho_max=0.9,
        coeff_scale=0.6,
        noise_std_range=(0.0, 0.0),
        omega_min=0.5,
        omega_max=2.5,
        burn_in=0,
        sigma_range=(1.5, 1.5),
        spike_num_range=(2, 2),
        spike_amp_range=(1.5, 1.5),
        mixup_k_max=2,
        mixup_noise_std=0.0,
        mixup_threshold=0.5,
    )
    config.update(overrides)
    return VARXPipeline(**config)


class TestVARXSystem(unittest.TestCase):
    """Coefficient initialization and the VARX recursion."""

    def test_unroll_matches_scalar_arx(self):
        """y_t = 0.5 y_{t-1} + x_t with a zero pre-sample."""
        system = VARXSystem(
            autoregressive=[np.array([[0.5]])],
            exogenous=[np.array([[1.0]])],
            noise_std=np.array([0.0]),
        )
        covariates = np.ones((8, 1))
        response = system.unroll(covariates, np.random.RandomState(0), burn_in=0)

        expected = np.zeros(8)
        for time in range(8):
            previous = 0.0 if time == 0 else expected[time - 1]
            expected[time] = 0.5 * previous + 1.0
        np.testing.assert_allclose(response[:, 0], expected)
        self.assertAlmostEqual(system.spectral_radius, 0.5)

    def test_exogenous_lag_uses_past_input(self):
        """With B_0 = 0 and B_1 = 1, y_t equals x_{t-1}."""
        system = VARXSystem(
            autoregressive=[np.zeros((1, 1))],
            exogenous=[np.zeros((1, 1)), np.array([[1.0]])],
            noise_std=np.array([0.0]),
        )
        covariates = np.arange(5, dtype=float)[:, None]
        response = system.unroll(covariates, np.random.RandomState(0), burn_in=0)
        expected = np.array([0.0, 0.0, 1.0, 2.0, 3.0])
        np.testing.assert_allclose(response[:, 0], expected)
        self.assertEqual(system.s, 1)

    def test_removing_exogenous_edge_changes_the_path(self):
        """Edge dropout zeros that coefficient and leaves the others alone."""
        system = VARXSystem(
            autoregressive=[np.array([[0.4]])],
            exogenous=[np.array([[1.25]])],
            noise_std=np.array([0.0]),
        )
        reduced = system.with_edges_removed([("B", 0, 0, 0)])
        covariates = np.ones((6, 1))
        rng = np.random.RandomState(1)
        full = system.unroll(covariates, rng, burn_in=0)
        dropped = reduced.unroll(covariates, np.random.RandomState(1), burn_in=0)

        self.assertFalse(reduced.mask_B[0][0, 0])
        self.assertEqual(reduced.A[0][0, 0], system.A[0][0, 0])
        np.testing.assert_allclose(dropped, 0.0)
        self.assertFalse(np.allclose(full, dropped))

    def test_create_systems_is_sparse_and_stationary(self):
        """Sampled companion radii stay inside rho_max and shapes match."""
        pipe = _pipeline(noise_std_range=(0.05, 0.1))
        rng = np.random.RandomState(7)
        systems = pipe.create_systems(
            rng, num_variables=3, num_exogenous=2, num_systems=6
        )
        self.assertEqual(len(systems), 6)
        for system in systems:
            self.assertEqual(system.d, 3)
            self.assertEqual(system.q, 2)
            self.assertGreaterEqual(system.p, 1)
            self.assertLessEqual(system.spectral_radius, pipe.rho_max + 1e-8)
            self.assertGreater(system.n_edges, 0)
            self.assertTrue(np.all(np.isfinite(system.A[0])))
            self.assertTrue(np.all(np.isfinite(system.B[0])))

    def test_edge_dropout_builds_nested_subgraphs(self):
        """Class 0 is the full graph; later classes are proper subgraphs."""
        pipe = _pipeline()
        rng = np.random.RandomState(3)
        systems = pipe.create_systems(
            rng,
            num_variables=2,
            num_exogenous=1,
            num_systems=3,
            edge_dropout=True,
        )
        edge_sets = [set(system.active_edges()) for system in systems]
        self.assertTrue(edge_sets[2] < edge_sets[1] < edge_sets[0])
        for system in systems:
            self.assertLessEqual(system.spectral_radius, pipe.rho_max + 1e-8)

    def test_dropout_counts_are_strict_when_edges_allow_it(self):
        """Each class drops a different nested prefix when enough edges exist."""
        counts = _dropout_counts(n_edges=8, num_classes=4, max_edge_dropout=0.5)
        self.assertEqual(counts[0], 0)
        self.assertEqual(len(counts), 4)
        self.assertTrue(all(right > left for left, right in zip(counts, counts[1:])))
        self.assertLessEqual(counts[-1], 7)


class TestExogenousSignal(unittest.TestCase):
    """Exogenous sampling and the playback-speed warp."""

    def test_sample_exogenous_is_standardized(self):
        """Each channel has zero mean and unit variance."""
        pipe = _pipeline()
        signal = pipe.sample_exogenous_signal(
            np.random.RandomState(4), seq_length=64, num_exogenous=3
        )
        self.assertEqual(signal.shape, (64, 3))
        np.testing.assert_allclose(signal.mean(axis=0), 0.0, atol=1e-8)
        np.testing.assert_allclose(signal.std(axis=0), 1.0, atol=1e-8)
        self.assertTrue(np.all(np.isfinite(signal)))

    def test_unit_speed_is_identity(self):
        """omega = 1 does not move the pattern."""
        signal = np.arange(12, dtype=float).reshape(12, 1)
        warped = VARXPipeline.warp_exogenous_signal(signal, omega=1.0)
        np.testing.assert_allclose(warped, signal)

    def test_double_speed_doubles_a_sine(self):
        """Playing one cycle at speed 2 yields two cycles of the same sine."""
        length = 128
        angle = np.linspace(0.0, 2.0 * np.pi, length, endpoint=False)
        base = np.sin(angle)
        warped = VARXPipeline.warp_exogenous_signal(base, omega=2.0)
        np.testing.assert_allclose(warped, np.sin(2.0 * angle), atol=1e-8)

    def test_half_speed_stretches_the_pattern(self):
        """Speed 1/2 reads the first half of the series across the window."""
        base = np.arange(8, dtype=float)
        warped = VARXPipeline.warp_exogenous_signal(base, omega=0.5)
        np.testing.assert_allclose(warped, np.arange(8) * 0.5)

    def test_omega_buckets_partition_the_interval(self):
        """Buckets are contiguous and cover [omega_min, omega_max]."""
        pipe = _pipeline(omega_min=0.4, omega_max=2.8)
        buckets = pipe.partition_omega_range(4)
        self.assertEqual(len(buckets), 4)
        self.assertAlmostEqual(buckets[0][0], 0.4)
        self.assertAlmostEqual(buckets[-1][1], 2.8)
        for left, right in zip(buckets, buckets[1:]):
            self.assertAlmostEqual(left[1], right[0])


class TestStructuralVariation(unittest.TestCase):
    """Shared exogenous input, class-specific graphs."""

    def test_dataset_layout_and_shared_input(self):
        """Same x^{(i)} drives every class, and the graphs are nested."""
        pipe = _pipeline(burn_in=5)
        series, labels, meta = pipe.invoke_structural_variation(
            num_classes=3,
            num_variables=2,
            num_samples=4,
            seq_length=24,
            num_exogenous=1,
            seed=11,
            burn_in=5,
            return_metadata=True,
        )
        self.assertEqual(series.shape, (12, 24, 2))
        self.assertEqual(labels.tolist(), [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
        self.assertEqual(meta["mechanism"], "structural")
        self.assertEqual(len(meta["systems"]), 3)
        self.assertEqual(meta["exogenous"].shape, (12, 24, 1))
        for sample in range(4):
            for class_index in range(3):
                row = class_index * 4 + sample
                np.testing.assert_allclose(
                    meta["exogenous"][row], meta["base_exogenous"][sample]
                )
        edge_sets = [set(system.active_edges()) for system in meta["systems"]]
        self.assertTrue(edge_sets[2] < edge_sets[1] < edge_sets[0])

    def test_same_input_and_different_graph_changes_the_series(self):
        """With zero noise, class identity is exactly the edge set."""
        pipe = _pipeline()
        series, labels, meta = pipe.invoke_structural_variation(
            num_classes=2,
            num_variables=2,
            num_samples=3,
            seq_length=20,
            num_exogenous=1,
            seed=5,
            burn_in=0,
            return_metadata=True,
        )
        rng = np.random.RandomState(0)
        for class_index, system in enumerate(meta["systems"]):
            for sample in range(3):
                row = class_index * 3 + sample
                replay = system.unroll(meta["exogenous"][row], rng, burn_in=0)
                np.testing.assert_allclose(replay, series[row], atol=1e-8)
        self.assertFalse(np.allclose(series[0], series[3]))
        self.assertTrue(np.all(np.isfinite(series)))

    def test_structural_sampling_is_deterministic(self):
        """One seed reproduces the batch, including exogenous draws."""
        pipe = _pipeline(noise_std_range=(0.02, 0.08))
        first, first_labels = pipe.invoke_structural_variation(
            num_classes=2, num_variables=2, num_samples=2, seq_length=18, seed=9
        )
        second, second_labels = pipe.invoke_structural_variation(
            num_classes=2, num_variables=2, num_samples=2, seq_length=18, seed=9
        )
        np.testing.assert_allclose(first, second)
        np.testing.assert_array_equal(first_labels, second_labels)

    def test_univariate_arx_is_a_special_case(self):
        """d = 1 still returns a labeled batch of shape (C * n, T, 1)."""
        pipe = _pipeline()
        series, labels = pipe.invoke_structural_variation(
            num_classes=2, num_variables=1, num_samples=2, seq_length=16, seed=1
        )
        self.assertEqual(series.shape, (4, 16, 1))
        self.assertEqual(set(labels.tolist()), {0, 1})


class TestSignalVariation(unittest.TestCase):
    """One VARX, class identity from the exogenous playback speed."""

    def test_one_system_and_speeds_fall_in_class_buckets(self):
        """Structure is shared; omega of class c lies in bucket c."""
        pipe = _pipeline()
        series, labels, meta = pipe.invoke_signal_variation(
            num_classes=3,
            num_variables=2,
            num_samples=4,
            seq_length=32,
            num_exogenous=1,
            seed=6,
            return_metadata=True,
        )
        self.assertEqual(series.shape, (12, 32, 2))
        self.assertEqual(len(meta["systems"]), 1)
        self.assertEqual(meta["mechanism"], "signal")
        self.assertEqual(labels.tolist(), [c for c in range(3) for _ in range(4)])
        omegas = meta["omegas"]
        for class_index, (low, high) in enumerate(meta["buckets"]):
            chunk = omegas[class_index * 4 : (class_index + 1) * 4]
            self.assertTrue(np.all(chunk >= low - 1e-12))
            self.assertTrue(np.all(chunk <= high + 1e-12))

    def test_classes_share_the_base_pattern_and_replay_it(self):
        """Sample i of every class is a speed change of the same base signal."""
        pipe = _pipeline()
        series, _, meta = pipe.invoke_signal_variation(
            num_classes=2,
            num_variables=1,
            num_samples=3,
            seq_length=24,
            num_exogenous=1,
            seed=8,
            burn_in=0,
            return_metadata=True,
        )
        base = meta["base_exogenous"]
        self.assertEqual(base.shape, (3, 24, 1))
        for sample in range(3):
            for class_index in range(2):
                row = class_index * 3 + sample
                warped = VARXPipeline.warp_exogenous_signal(
                    base[sample], meta["omegas"][row]
                )
                np.testing.assert_allclose(warped, meta["exogenous"][row], atol=1e-8)
        # The two classes do not replay the pattern at the same speed.
        self.assertFalse(np.allclose(meta["exogenous"][0], meta["exogenous"][3]))
        replay = meta["systems"][0].unroll(
            meta["exogenous"][0], np.random.RandomState(0), burn_in=0
        )
        np.testing.assert_allclose(replay, series[0], atol=1e-8)
        self.assertFalse(np.allclose(series[0], series[3]))

    def test_signal_sampling_is_deterministic(self):
        """Repeating the seed repeats speeds and endogenous series."""
        pipe = _pipeline(noise_std_range=(0.01, 0.04), burn_in=4)
        first, first_labels, first_meta = pipe.invoke_signal_variation(
            num_classes=2,
            num_variables=2,
            num_samples=2,
            seq_length=20,
            seed=13,
            return_metadata=True,
        )
        second, second_labels, second_meta = pipe.invoke_signal_variation(
            num_classes=2,
            num_variables=2,
            num_samples=2,
            seq_length=20,
            seed=13,
            return_metadata=True,
        )
        np.testing.assert_allclose(first, second)
        np.testing.assert_array_equal(first_labels, second_labels)
        np.testing.assert_allclose(first_meta["omegas"], second_meta["omegas"])


class TestAugmentation(unittest.TestCase):
    """Appendix C.2 transforms and Appendix C.3 mixup."""

    def setUp(self):
        self.pipe = _pipeline()
        self.rng = np.random.RandomState(0)
        self.batch = self.rng.normal(size=(6, 30, 2))
        self.labels = np.array([0, 0, 1, 1, 2, 2])

    def test_smoothing_reduces_roughness(self):
        """A Gaussian filter lowers the mean absolute first difference."""
        smoothed = self.pipe.augmentation(self.batch, kind="smooth", seed=0)
        self.assertEqual(smoothed.shape, self.batch.shape)

        def roughness(values: np.ndarray) -> float:
            return float(np.mean(np.abs(np.diff(values, axis=1))))

        self.assertLess(roughness(smoothed), roughness(self.batch))

    def test_point_spikes_touch_the_requested_number_of_times(self):
        """A point spike adds the same amplitude on every channel."""
        raw = np.zeros((1, 30, 2))
        spiked = self.pipe.augmentation(raw, kind="spike", seed=2)
        changed = np.where(np.any(np.abs(spiked[0]) > 0, axis=1))[0]
        self.assertEqual(len(changed), 2)
        np.testing.assert_allclose(spiked[0, changed], 1.5)

    def test_kernel_spikes_stay_finite(self):
        """The existing kernel spike injector can replace the point spike."""
        raw = np.zeros((2, 40, 1))
        spiked = self.pipe.augmentation(
            raw, kind="spike", spike_kernel="gaussian", seed=3
        )
        self.assertEqual(spiked.shape, raw.shape)
        self.assertTrue(np.all(np.isfinite(spiked)))
        self.assertTrue(np.any(spiked != 0))

    def test_nonlinear_maps(self):
        """ReLU is nonnegative and sin stays inside [-1, 1]."""
        relu = self.pipe.augmentation(
            self.batch, kind="nonlinear", nonlinearity="relu", seed=0
        )
        sine = self.pipe.augmentation(
            self.batch, kind="nonlinear", nonlinearity="sin", seed=0
        )
        absolute = self.pipe.augmentation(
            self.batch, kind="nonlinear", nonlinearity="abs", seed=0
        )
        self.assertTrue(np.all(relu >= 0.0))
        self.assertTrue(np.all(np.abs(sine) <= 1.0 + 1e-8))
        self.assertTrue(np.all(absolute >= 0.0))

    def test_two_series_mix_matches_time_series_mixup(self):
        """k = 2 is the library mixup, including the Dirichlet weight."""
        left = np.array([[0.0], [2.0], [4.0]])
        right = np.array([[2.0], [0.0], [-2.0]])
        weights = np.array([0.25, 0.75])
        mixed = _convex_mix([left, right], weights)
        expected = time_series_mixup(left[:, 0], right[:, 0], alpha=0.25)
        np.testing.assert_allclose(mixed[:, 0], expected)

    def test_mixup_preserves_a_hard_label_from_the_batch(self):
        """Mixed rows keep the batch shape and a label that already exists."""
        mixed, mixed_labels = self.pipe.augmentation(
            self.batch,
            labels=self.labels,
            kind="mixup",
            num_mixes=5,
            seed=4,
        )
        self.assertEqual(mixed.shape, (5, 30, 2))
        self.assertEqual(mixed_labels.shape, (5,))
        self.assertTrue(set(mixed_labels.tolist()).issubset({0, 1, 2}))
        self.assertTrue(np.all(np.isfinite(mixed)))

    def test_random_augmentation_keeps_shape_and_labels(self):
        """A random series-level pass does not relabel the batch."""
        augmented, labels = self.pipe.augmentation(
            self.batch, labels=self.labels, kind="random", seed=1
        )
        self.assertEqual(augmented.shape, self.batch.shape)
        np.testing.assert_array_equal(labels, self.labels)
        self.assertFalse(np.allclose(augmented, self.batch))

    def test_rejects_unknown_kind_and_bad_sizes(self):
        """Illegal augmentation names and empty class counts are rejected."""
        with self.assertRaises(ValueError):
            self.pipe.augmentation(self.batch, kind="jitter")
        with self.assertRaises(ValueError):
            self.pipe.invoke_structural_variation(
                num_classes=0, num_variables=1, num_samples=1
            )
        with self.assertRaises(ValueError):
            VARXPipeline(p_min=4, p_max=2)
        with self.assertRaises(ValueError):
            self.pipe.augmentation(self.batch, kind="mixup")


if __name__ == "__main__":
    unittest.main()
