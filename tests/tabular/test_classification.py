import unittest

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

from estatecnica.tabular import (
    HardMarginSVM,
    binary_probability_metrics,
    binary_threshold_scores,
    classification_metrics,
    compare_classifiers,
    knn_neighbor_scores,
    make_hard_margin_svm,
    make_knn_classifier,
    make_logistic_classifier,
    make_svm_classifier,
)


class ClassificationTests(unittest.TestCase):
    def test_linear_hard_margin_satisfies_constraints(self):
        X, y = make_blobs(
            n_samples=24, centers=[(-3, -3), (3, 3)], cluster_std=0.3, random_state=5
        )
        model = HardMarginSVM().fit(X, y)

        np.testing.assert_array_equal(model.predict(X), y)
        self.assertGreaterEqual(model.min_training_margin_, 1 - 1e-5)
        self.assertEqual(model.coef_.shape, (2,))

    def test_rbf_hard_margin_solves_xor(self):
        X = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=float)
        y = np.array([0, 1, 1, 0])
        model = HardMarginSVM(kernel="rbf").fit(X, y)

        np.testing.assert_array_equal(model.predict(X), y)
        self.assertGreaterEqual(model.min_training_margin_, 1 - 1e-5)

    def test_multiclass_hard_margin_uses_pairwise_models(self):
        X, y = make_blobs(n_samples=36, centers=3, cluster_std=0.3, random_state=3)
        model = make_hard_margin_svm(kernel="linear").fit(X, y)

        np.testing.assert_array_equal(model.predict(X), y)
        self.assertEqual(len(model.named_steps["hard_margin_svm"].estimators_), 3)

    def test_hard_margin_rejects_infeasible_data(self):
        X = np.array([[0, 0], [0, 0], [1, 1], [-1, -1]], dtype=float)
        y = np.array([0, 1, 0, 1])
        for kernel in ("linear", "rbf"):
            with self.subTest(kernel=kernel), self.assertRaisesRegex(ValueError, "separable"):
                HardMarginSVM(kernel=kernel).fit(X, y)

    def test_knn_and_soft_svm_scale_using_training_data(self):
        X, y = make_blobs(n_samples=45, centers=3, cluster_std=0.4, random_state=7)
        X = pd.DataFrame(X, columns=["x1", "x2"])
        y = pd.Series(y)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=42
        )

        for model in (make_knn_classifier(3), make_svm_classifier(C=0.5)):
            model.fit(X_train, y_train)
            np.testing.assert_allclose(model.named_steps["scaler"].mean_, X_train.mean())
            predictions = model.predict(X_test)
            self.assertEqual(len(predictions), len(y_test))
            metrics = classification_metrics(y_test, predictions)
            self.assertEqual(metrics["confusion_matrix"].shape, (3, 3))
            self.assertGreaterEqual(metrics["accuracy"], 0.0)

    def test_knn_neighbor_scores_returns_validation_curve(self):
        X, y = make_blobs(n_samples=36, centers=3, cluster_std=0.5, random_state=9)
        scores = knn_neighbor_scores(X, y, [1, 3, 5], cv=3)

        self.assertEqual(scores["n_neighbors"].tolist(), [1, 3, 5])
        self.assertTrue(scores["validation_mean"].between(0, 1).all())
        self.assertEqual(len(scores), 3)

    def test_invalid_classification_settings(self):
        with self.assertRaises(ValueError):
            make_knn_classifier(0)
        with self.assertRaises(ValueError):
            make_svm_classifier(C=0)
        with self.assertRaises(ValueError):
            HardMarginSVM(kernel="poly").fit([[0], [1]], [0, 1])

    def test_logistic_probabilities_follow_class_order(self):
        X, labels = make_blobs(
            n_samples=40, centers=[(-2, -2), (2, 2)], cluster_std=0.6, random_state=2
        )
        y = np.where(labels == 1, "yes", "no")
        model = make_logistic_classifier().fit(X, y)
        yes_column = list(model.classes_).index("yes")
        probabilities = model.predict_proba(X)[:, yes_column]
        metrics = binary_probability_metrics(y, probabilities, positive_label="yes")

        self.assertEqual(model.classes_.tolist(), ["no", "yes"])
        self.assertGreater(metrics["roc_auc"], 0.9)
        self.assertGreater(metrics["average_precision"], 0.9)
        self.assertGreaterEqual(metrics["log_loss"], 0.0)
        no_column = list(model.classes_).index("no")
        no_metrics = binary_probability_metrics(
            y, model.predict_proba(X)[:, no_column], positive_label="no"
        )
        self.assertGreater(no_metrics["roc_auc"], 0.9)

    def test_threshold_scores_show_precision_recall_tradeoff(self):
        y = np.array([0, 1, 1, 0])
        probabilities = np.array([0.1, 0.4, 0.6, 0.9])
        scores = binary_threshold_scores(y, probabilities, [0.3, 0.7], positive_label=1)

        self.assertEqual(scores["threshold"].tolist(), [0.3, 0.7])
        self.assertGreater(scores.loc[0, "recall"], scores.loc[1, "recall"])
        with self.assertRaisesRegex(ValueError, "probabilities"):
            binary_probability_metrics(y, [0.1, 0.4, 1.2, 0.9], positive_label=1)

    def test_comparison_reports_infeasible_hard_margin(self):
        X = np.zeros((12, 2))
        y = np.array([0] * 6 + [1] * 6)
        models = {
            "hard": make_hard_margin_svm(),
            "logistic": make_logistic_classifier(),
        }
        scores = compare_classifiers(models, X, y, cv=3).set_index("model")

        self.assertEqual(scores.loc["hard", "status"], "failed")
        self.assertIn("separable", scores.loc["hard", "error"])
        self.assertTrue(np.isnan(scores.loc["hard", "balanced_accuracy_mean"]))
        self.assertEqual(scores.loc["logistic", "status"], "ok")
