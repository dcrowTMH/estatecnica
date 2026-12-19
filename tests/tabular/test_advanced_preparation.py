"""Train-fitted power transforms, PCA, and mixed-type preprocessing."""

import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from estatecnica.tabular import (
    Log1pTransformer, make_pca_pipeline, make_power_transformer,
    make_tabular_preprocessor, pca_summary, plot_pca_biplot,
    plot_pca_variance, plot_transform_comparison, skewness_report,
)


class AdvancedPreparationTests(unittest.TestCase):
    def test_power_transform_and_log_round_trip(self):
        frame = pd.DataFrame({"positive": [1., 2., 4., 8., 16.]},
                             index=list("abcde"))
        power = make_power_transformer("box-cox").fit(frame)
        transformed = power.transform(frame)
        self.assertEqual(transformed.index.tolist(), frame.index.tolist())
        self.assertEqual(transformed.columns.tolist(), ["positive"])
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            power.transform(pd.DataFrame({"positive": [0., 1.]}))
        with self.assertRaisesRegex(ValueError, "Yeo–Johnson"):
            make_power_transformer("box-cox").fit(pd.DataFrame({"x": [0., 1., 2.]}))
        mixed_sign = pd.DataFrame({"x": [-2., -1., 0., 1., 3.]})
        self.assertTrue(np.isfinite(make_power_transformer().fit_transform(mixed_sign)).all().all())
        log = Log1pTransformer().fit(pd.DataFrame({"x": [0., 1., 3.]}))
        pd.testing.assert_frame_equal(log.inverse_transform(log.transform(
            pd.DataFrame({"x": [0., 1., 3.]}))), pd.DataFrame({"x": [0., 1., 3.]}),
            check_dtype=False)
        self.assertTrue(skewness_report(frame).loc["positive", "strictly_positive"])

    def test_pca_summary_and_train_only_transform(self):
        frame = pd.DataFrame({"small": [1., 2., 3., 4., 5.],
                              "large": [100., 190., 310., 390., 510.],
                              "other": [2., 5., 3., 6., 4.]}, index=list("abcde"))
        pipeline = make_pca_pipeline(n_components=2).fit(frame)
        summary = pca_summary(pipeline, frame)
        self.assertEqual(summary.scores.columns.tolist(), ["PC1", "PC2"])
        self.assertEqual(summary.loadings.index.tolist(), frame.columns.tolist())
        self.assertEqual(summary.scores.index.tolist(), frame.index.tolist())
        self.assertTrue(summary.cumulative_variance.is_monotonic_increasing)
        self.assertTrue((summary.reconstruction_error >= 0).all())
        self.assertTrue((summary.hotelling_t2 >= 0).all())
        whitened = pca_summary(make_pca_pipeline(n_components=2, whiten=True).fit(frame),
                               frame)
        self.assertTrue(np.isfinite(whitened.hotelling_t2).all())
        later = frame.iloc[:2].copy()
        later.index = ["future1", "future2"]
        self.assertEqual(pipeline.transform(later).index.tolist(), later.index.tolist())
        with self.assertRaisesRegex(ValueError, "columns must match"):
            pipeline.transform(later[["large", "small", "other"]])
        self.assertEqual(clone(make_pca_pipeline(n_components=2)).named_steps["pca"].n_components, 2)

    def test_mixed_preprocessor_handles_unseen_categories(self):
        train = pd.DataFrame({"age": [20., None, 40., 50.],
                              "city": ["A", "B", "A", None]}, index=[1, 2, 3, 4])
        later = pd.DataFrame({"age": [None, 60.], "city": ["C", "A"]},
                             index=[5, 6])
        preprocessor = make_tabular_preprocessor(["age"], ["city"]).fit(train)
        transformed = preprocessor.transform(later)
        self.assertEqual(transformed.index.tolist(), [5, 6])
        self.assertIn("city_A", transformed)
        self.assertNotIn("city_C", transformed)
        self.assertEqual(transformed.loc[5, ["city_A", "city_B"]].sum(), 0)
        self.assertAlmostEqual(transformed.loc[5, "age"], 0.22941573387056174)
        model = Pipeline([("prepare", make_tabular_preprocessor(["age"], ["city"])),
                          ("model", LogisticRegression())])
        model.fit(train, [0, 0, 1, 1])
        self.assertEqual(len(model.predict(later)), 2)

    def test_plots_return_axes_without_display(self):
        frame = pd.DataFrame({"a": [1., 2., 3., 4., 5.],
                              "b": [3., 1., 4., 2., 5.],
                              "c": [2., 5., 1., 4., 3.]})
        summary = pca_summary(make_pca_pipeline(n_components=2).fit(frame), frame)
        self.assertTrue(plot_pca_variance(summary, show=False).has_data())
        self.assertTrue(plot_pca_biplot(summary, show=False).has_data())
        axes = plot_transform_comparison([1., 2., 4., 8., 16.], show=False)
        self.assertEqual(axes.shape, (2, 2))
        plt.close("all")


if __name__ == "__main__":
    unittest.main()
