"""Missing-data diagnostics and train-fitted imputer contracts."""

import unittest
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from estatecnica.tabular import (
    GroupImputer, add_missing_indicators, compare_imputation_pipelines,
    complete_case_report,
    make_iterative_imputer, make_knn_imputer, make_simple_imputer,
    make_tabular_imputer, missing_correlation, missing_summary,
    plot_missing_correlation, plot_missing_matrix, plot_missing_summary,
)


class MissingDataTests(unittest.TestCase):
    def test_summary_indicators_and_complete_case_impact(self):
        frame = pd.DataFrame({"age": [20., np.nan, 40., 50.],
                              "income": [10., 20., np.nan, 40.],
                              "city": ["A", "B", "B", "A"]},
                             index=["a", "b", "c", "d"])
        summary = missing_summary(frame)
        self.assertEqual(frame.columns.name, None)
        self.assertEqual(summary.loc["age", "missing_count"], 1)
        self.assertAlmostEqual(summary.loc["income", "missing_fraction"], 0.25)
        self.assertTrue(np.isnan(missing_correlation(frame).loc["city", "city"]))
        flags = add_missing_indicators(frame, ["age"])
        self.assertEqual(flags.index.tolist(), frame.index.tolist())
        self.assertTrue(flags.loc["b", "age_missing"])
        self.assertTrue(pd.isna(flags.loc["b", "age"]))
        report = complete_case_report(frame)
        self.assertEqual((report.total_rows, report.retained_rows, report.dropped_rows),
                         (4, 2, 2))
        self.assertEqual(report.feature_shift.index.tolist(), ["age", "income"])
        with_target = complete_case_report(frame, [1., 2., np.nan, 4.])
        self.assertEqual(with_target.retained_rows, 2)

    def test_imputers_fit_only_training_rows(self):
        train = pd.DataFrame({"x": [1., np.nan, 3.], "city": ["A", None, "A"]},
                             index=[10, 11, 12])
        validation = pd.DataFrame({"x": [np.nan, 1000.], "city": [None, "B"]},
                                  index=[20, 21])
        simple = make_simple_imputer("median").fit(train[["x"]])
        self.assertEqual(simple.transform(validation[["x"]]).loc[20, "x"], 2)
        mixed = make_tabular_imputer(["x"], ["city"]).fit(train)
        result = mixed.transform(validation)
        self.assertEqual(result.index.tolist(), [20, 21])
        self.assertEqual(result.loc[20, "city"], "A")
        self.assertEqual(result.loc[20, "x"], 2)
        self.assertEqual(clone(mixed).fit(train).transform(validation).loc[20, "x"], 2)

    def test_group_imputer_unseen_group_and_indicators(self):
        train = pd.DataFrame({"group": ["A", "A", "B", "B"],
                              "value": [1., np.nan, 9., 11.]}, index=[1, 2, 3, 4])
        later = pd.DataFrame({"group": ["A", "C", None],
                              "value": [np.nan, np.nan, 4.]}, index=[5, 6, 7])
        imputer = GroupImputer("group", add_indicator=True).fit(train)
        result = imputer.transform(later)
        self.assertEqual(result.loc[5, "value"], 1)
        self.assertEqual(result.loc[6, "value"], 9)
        self.assertTrue(result.loc[6, "value_missing"])
        self.assertEqual(result.columns.tolist(), imputer.get_feature_names_out().tolist())
        self.assertEqual(clone(imputer).fit(train).transform(later).loc[6, "value"], 9)

    def test_knn_returns_original_units_and_works_in_cv_pipeline(self):
        frame = pd.DataFrame({"x": [1., np.nan, 3., 4., 5., 6.],
                              "large": [100., 200., 300., np.nan, 500., 600.]})
        knn = make_knn_imputer(n_neighbors=2, add_indicator=True).fit(frame.iloc[:4])
        transformed = knn.transform(frame.iloc[4:])
        self.assertEqual(transformed.index.tolist(), [4, 5])
        self.assertGreater(transformed.loc[4, "large"], 100)
        self.assertEqual(transformed.loc[4, "large"], 500)
        self.assertIn("x_missing", transformed)
        y = [0, 0, 0, 1, 1, 1]
        model = Pipeline([("impute", make_knn_imputer(n_neighbors=2)),
                          ("model", LogisticRegression())])
        scores = cross_val_score(model, frame, y,
                                 cv=StratifiedKFold(n_splits=2, shuffle=True,
                                                    random_state=3))
        self.assertEqual(len(scores), 2)

    def test_iterative_builder_and_plotting(self):
        frame = pd.DataFrame({"x": [1., 2., np.nan, 4.],
                              "y": [2., np.nan, 6., 8.]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            iterative = make_iterative_imputer(max_iter=2).fit(frame)
        transformed = iterative.transform(frame)
        self.assertEqual(transformed.columns.tolist(), frame.columns.tolist())
        self.assertFalse(transformed.isna().any().any())
        axes = (plot_missing_summary(missing_summary(frame), show=False),
                plot_missing_matrix(frame, show=False),
                plot_missing_correlation(missing_correlation(frame), show=False))
        self.assertTrue(all(axis.has_data() for axis in axes))
        plt.close("all")

    def test_compare_imputation_pipelines_keeps_folds_isolated(self):
        frame = pd.DataFrame({"x": [1., np.nan, 3., 4., 5., np.nan, 7., 8.],
                              "z": [2., 3., 4., 5., 6., 7., 8., 9.]})
        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        result = compare_imputation_pipelines(
            {"median": make_simple_imputer("median"), "knn": make_knn_imputer(2),
             "native": "passthrough"},
            HistGradientBoostingClassifier(min_samples_leaf=1, random_state=3),
            frame, labels, cv=2)
        self.assertTrue((result.status == "ok").all())
        self.assertTrue(result.score_mean.between(0, 1).all())
        with self.assertRaisesRegex(ValueError, "group-aware"):
            compare_imputation_pipelines({"median": make_simple_imputer()},
                                         LogisticRegression(), frame, labels,
                                         groups=[1, 1, 2, 2, 3, 3, 4, 4])


if __name__ == "__main__":
    unittest.main()
