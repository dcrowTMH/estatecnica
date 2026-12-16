import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

from estatecnica.tabular import kmeans_cluster_summary, make_kmeans

from estatecnica.tabular.plotting import (
    plot_binary_calibration,
    plot_binary_roc_pr,
    plot_binary_threshold_scores,
    plot_cluster_scatter,
    plot_cluster_silhouette,
    plot_cluster_sizes,
    plot_confusion_matrix,
    plot_kmeans_cluster_scores,
    plot_knn_neighbor_scores,
)


class TabularPlottingTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_selection_plots_return_axes(self):
        knn = pd.DataFrame(
            {
                "n_neighbors": [1, 3],
                "train_mean": [1.0, 0.9],
                "validation_mean": [0.8, 0.85],
                "validation_std": [0.05, 0.03],
            }
        )
        clusters = pd.DataFrame(
            {"n_clusters": [1, 2], "inertia": [10.0, 3.0], "silhouette": [float("nan"), 0.6]}
        )

        self.assertIsNotNone(plot_knn_neighbor_scores(knn, show=False))
        self.assertEqual(len(plot_kmeans_cluster_scores(clusters, show=False)), 2)

    def test_threshold_plot_returns_axis(self):
        scores = pd.DataFrame(
            {
                "threshold": [0.3, 0.7],
                "precision": [0.5, 0.8],
                "recall": [0.9, 0.4],
                "f1": [0.64, 0.53],
                "balanced_accuracy": [0.7, 0.6],
            }
        )
        self.assertIsNotNone(plot_binary_threshold_scores(scores, show=False))

    def test_confusion_matrix_supports_multiclass_and_normalization(self):
        truth = ["a", "a", "b", "b", "c", "c"]
        predicted = ["a", "b", "b", "b", "c", "a"]
        raw = plot_confusion_matrix(truth, predicted, show=False)
        normalized = plot_confusion_matrix(
            truth, predicted, normalize="true", show=False
        )

        self.assertEqual(raw.images[0].get_array().shape, (3, 3))
        np.testing.assert_allclose(
            normalized.images[0].get_array().sum(axis=1), [1, 1, 1]
        )

    def test_binary_curves_accept_scores_and_calibration_uses_probabilities(self):
        truth = ["no", "yes", "no", "yes", "no", "yes"]
        decision_scores = [-2.0, 1.0, -0.5, 2.0, 0.4, 0.8]
        roc_ax, pr_ax = plot_binary_roc_pr(
            truth, decision_scores, positive_label="yes", show=False
        )
        calibration_axes = plot_binary_calibration(
            truth, [0.1, 0.8, 0.2, 0.9, 0.4, 0.7],
            positive_label="yes", n_bins=3, show=False
        )

        self.assertTrue(roc_ax.lines)
        self.assertTrue(pr_ax.lines)
        self.assertEqual(len(calibration_axes), 2)
        with self.assertRaisesRegex(ValueError, "probabilities"):
            plot_binary_calibration(truth, decision_scores, positive_label="yes", show=False)

    def test_cluster_diagnostics_return_axes_and_sample_silhouette(self):
        values, _ = make_blobs(n_samples=45, centers=3, cluster_std=0.4, random_state=5)
        X = pd.DataFrame(values, columns=["height", "width"])
        model = make_kmeans(3).fit(X)
        summary = kmeans_cluster_summary(model, X)
        centers = summary[["center_height", "center_width"]].to_numpy()

        self.assertIsNotNone(plot_cluster_sizes(summary, show=False))
        silhouette_ax = plot_cluster_silhouette(
            model, X, max_samples=18, random_state=1, show=False
        )
        self.assertIn("18 of 45", silhouette_ax.get_title())
        scatter_ax = plot_cluster_scatter(
            X, model.predict(X), centers=centers, show=False
        )
        self.assertEqual(scatter_ax.get_xlabel(), "height")
        with self.assertRaisesRegex(ValueError, "exactly two"):
            plot_cluster_scatter(np.zeros((5, 3)), np.zeros(5), show=False)
