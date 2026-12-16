import unittest

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import GroupKFold

from estatecnica.tabular import (
    compare_classifiers_on_validation,
    compare_classifiers,
    cross_validate_classifier,
    knn_neighbor_scores,
    make_knn_classifier,
    make_logistic_classifier,
    split_classification_data,
    stratified_folds,
)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        values, labels = make_classification(
            n_samples=120, n_features=4, n_informative=3, n_redundant=0,
            weights=[0.75, 0.25], random_state=7,
        )
        self.X = pd.DataFrame(values, index=np.arange(1000, 1120))
        self.y = pd.Series(labels, index=self.X.index)

    def test_three_way_split_is_reproducible_stratified_and_aligned(self):
        split = split_classification_data(self.X, self.y, 0.2, 0.2)
        again = split_classification_data(self.X, self.y, 0.2, 0.2)
        self.assertEqual((len(split.X_train), len(split.X_validation), len(split.X_test)), (72, 24, 24))
        for features, targets in ((split.X_train, split.y_train),
                                  (split.X_validation, split.y_validation),
                                  (split.X_test, split.y_test)):
            self.assertTrue(features.index.equals(targets.index))
            self.assertAlmostEqual(targets.mean(), self.y.mean(), delta=0.05)
        self.assertTrue(split.X_train.index.equals(again.X_train.index))
        self.assertEqual(len(set(split.X_train.index) & set(split.X_test.index)), 0)

    def test_two_way_split_and_small_class_error(self):
        split = split_classification_data(self.X, self.y)
        self.assertIsNone(split.X_validation)
        self.assertIsNone(split.y_validation)
        with self.assertRaisesRegex(ValueError, "more rows per class"):
            split_classification_data(np.arange(6).reshape(-1, 1), [0, 0, 0, 0, 0, 1])

    def test_fold_scores_and_validation_comparison(self):
        split = split_classification_data(self.X, self.y, validation_size=0.2)
        fold_scores = cross_validate_classifier(
            make_logistic_classifier(), split.X_train, split.y_train, cv=3
        )
        self.assertEqual(fold_scores["fold"].tolist(), [1, 2, 3])
        self.assertTrue((fold_scores.n_train + fold_scores.n_validation == 72).all())
        self.assertTrue(fold_scores.balanced_accuracy.between(0, 1).all())
        model = make_logistic_classifier()
        comparison = compare_classifiers_on_validation(
            {"logistic": model, "knn": make_knn_classifier(3)},
            split.X_train, split.y_train, split.X_validation, split.y_validation,
        )
        self.assertEqual(comparison.status.tolist(), ["ok", "ok"])
        self.assertFalse(hasattr(model, "classes_"))
        self.assertTrue(comparison.balanced_accuracy.between(0, 1).all())

    def test_folds_reject_undersized_class(self):
        with self.assertRaisesRegex(ValueError, "at least cv"):
            stratified_folds(np.zeros((6, 2)), [0, 0, 0, 0, 1, 1], cv=3)

    def test_pandas_indices_must_align(self):
        shifted = self.y.copy()
        shifted.index = shifted.index + 1
        with self.assertRaisesRegex(ValueError, "indices must match"):
            split_classification_data(self.X, shifted)
        with self.assertRaisesRegex(ValueError, "indices must match"):
            cross_validate_classifier(make_logistic_classifier(), self.X, shifted)

    def test_custom_group_folds_and_scoring(self):
        groups = np.repeat(np.arange(30), 4)
        splitter = GroupKFold(n_splits=3)
        scores = cross_validate_classifier(
            make_logistic_classifier(), self.X, self.y, cv=splitter,
            groups=groups, scoring={"accuracy": "accuracy"},
        )
        self.assertEqual(scores.columns.tolist(),
                         ["fold", "n_train", "n_validation", "accuracy"])
        self.assertTrue(scores.accuracy.between(0, 1).all())
        comparison = compare_classifiers(
            {"logistic": make_logistic_classifier()}, self.X, self.y,
            cv=splitter, groups=groups, scoring="accuracy",
        )
        self.assertEqual(comparison.loc[0, "status"], "ok")
        self.assertIn("accuracy_mean", comparison.columns)
        neighbor_scores = knn_neighbor_scores(
            self.X, self.y, [3], cv=splitter, groups=groups
        )
        self.assertEqual(len(neighbor_scores), 1)
        with self.assertRaisesRegex(ValueError, "group-aware"):
            cross_validate_classifier(make_logistic_classifier(), self.X, self.y, groups=groups)


if __name__ == "__main__":
    unittest.main()
