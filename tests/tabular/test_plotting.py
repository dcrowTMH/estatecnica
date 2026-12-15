import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from estatecnica.tabular.plotting import (
    plot_binary_threshold_scores,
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
