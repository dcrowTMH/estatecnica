import unittest

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

from estatecnica.tabular import kmeans_cluster_scores, kmeans_cluster_summary, make_kmeans


class ClusteringTests(unittest.TestCase):
    def test_kmeans_is_reproducible_and_scales_features(self):
        X, _ = make_blobs(n_samples=45, centers=3, cluster_std=0.4, random_state=5)
        first = make_kmeans(3).fit(X)
        second = make_kmeans(3).fit(X)

        np.testing.assert_array_equal(first.predict(X), second.predict(X))
        np.testing.assert_allclose(first.named_steps["scaler"].mean_, X.mean(axis=0))
        self.assertEqual(first.named_steps["kmeans"].cluster_centers_.shape, (3, 2))

    def test_cluster_scores_handles_undefined_silhouette(self):
        X, _ = make_blobs(n_samples=30, centers=3, cluster_std=0.3, random_state=3)
        scores = kmeans_cluster_scores(X, [1, 2, 3])

        self.assertEqual(scores["n_clusters"].tolist(), [1, 2, 3])
        self.assertTrue(np.isnan(scores.loc[0, "silhouette"]))
        self.assertTrue(np.isfinite(scores.loc[2, "silhouette"]))
        self.assertGreater(scores.loc[0, "inertia"], scores.loc[2, "inertia"])

    def test_invalid_cluster_counts(self):
        with self.assertRaises(ValueError):
            make_kmeans(0)
        with self.assertRaisesRegex(ValueError, "exceed"):
            kmeans_cluster_scores([[0, 0], [1, 1]], [3])

    def test_cluster_summary_uses_original_feature_units(self):
        values, _ = make_blobs(n_samples=30, centers=3, cluster_std=0.3, random_state=4)
        X = pd.DataFrame(values, columns=["height", "width"])
        model = make_kmeans(3).fit(X)
        summary = kmeans_cluster_summary(model, X)
        expected_centers = model.named_steps["scaler"].inverse_transform(
            model.named_steps["kmeans"].cluster_centers_
        )

        self.assertEqual(summary["size"].sum(), len(X))
        self.assertAlmostEqual(summary["proportion"].sum(), 1.0)
        np.testing.assert_allclose(
            summary[["center_height", "center_width"]].to_numpy(), expected_centers
        )
