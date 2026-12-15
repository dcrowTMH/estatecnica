"""Classification pipelines, including an educational hard-margin SVM."""

from __future__ import annotations

from typing import Union

import numpy as np
from scipy.optimize import linprog, minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsOneClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted


class HardMarginSVM(ClassifierMixin, BaseEstimator):
    """Binary hard-margin SVM solved in the dual with linear or RBF kernels.

    The dual has nonnegative multipliers and no upper bound (no soft-margin C).
    Fitting requires separability in the selected kernel feature space. The
    numerical optimizer checks the training margins to ``max(1e-5, 10 * tol)``.
    This estimator uses a dense kernel matrix and suits small datasets.
    """

    def __init__(
        self,
        kernel: str = "linear",
        gamma: Union[str, float] = "scale",
        tol: float = 1e-8,
        max_iter: int = 2000,
    ) -> None:
        self.kernel = kernel
        self.gamma = gamma
        self.tol = tol
        self.max_iter = max_iter

    def _kernel_matrix(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        if self.kernel == "linear":
            return left @ right.T
        squared = np.maximum(
            np.sum(left * left, axis=1)[:, None]
            + np.sum(right * right, axis=1)[None, :]
            - 2 * left @ right.T,
            0.0,
        )
        return np.exp(-self.gamma_ * squared)

    def fit(self, X, y):
        """Fit the exact hard-margin constraints to two classes."""
        features = np.asarray(X, dtype=float)
        labels = np.asarray(y)
        if features.ndim != 2 or features.shape[0] < 2 or features.shape[1] < 1:
            raise ValueError("X must be a two-dimensional feature table")
        if not np.isfinite(features).all():
            raise ValueError("X must contain only finite numeric values")
        if labels.ndim != 1 or len(labels) != len(features):
            raise ValueError("y must contain one label for each row of X")
        classes = np.unique(labels)
        if len(classes) != 2:
            raise ValueError("HardMarginSVM requires exactly two classes")
        if self.kernel not in ("linear", "rbf"):
            raise ValueError("kernel must be 'linear' or 'rbf'")
        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be positive and finite")
        if not isinstance(self.max_iter, int) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if self.gamma not in ("scale", "auto"):
            if (
                not isinstance(self.gamma, (int, float))
                or not np.isfinite(self.gamma)
                or self.gamma <= 0
            ):
                raise ValueError("gamma must be 'scale', 'auto', or a positive number")

        self.n_features_in_ = features.shape[1]
        if self.gamma == "scale":
            variance = float(features.var())
            self.gamma_ = 1.0 / (features.shape[1] * variance) if variance else 1.0
        elif self.gamma == "auto":
            self.gamma_ = 1.0 / features.shape[1]
        else:
            self.gamma_ = float(self.gamma)

        signs = np.where(labels == classes[0], -1.0, 1.0)
        kernel = self._kernel_matrix(features, features)
        n_samples = len(features)

        # Check feasibility before optimizing so nonseparable inputs have a
        # useful error rather than an opaque solver failure.
        constraints = -signs[:, None] * np.column_stack(
            (kernel, np.ones(n_samples))
        )
        feasible = linprog(
            np.zeros(n_samples + 1),
            A_ub=constraints,
            b_ub=-np.ones(n_samples),
            bounds=[(None, None)] * (n_samples + 1),
            method="highs",
        )
        if not feasible.success:
            raise ValueError(
                "Hard-margin SVM requires classes separable with the selected kernel"
            )

        gram = np.outer(signs, signs) * kernel

        def objective(alpha):
            return 0.5 * alpha @ gram @ alpha - alpha.sum()

        def gradient(alpha):
            return gram @ alpha - 1.0

        optimized = minimize(
            objective,
            np.zeros(n_samples),
            jac=gradient,
            method="SLSQP",
            bounds=[(0.0, None)] * n_samples,
            constraints={"type": "eq", "fun": lambda a: signs @ a, "jac": lambda a: signs},
            options={"ftol": self.tol, "maxiter": self.max_iter},
        )
        if not optimized.success:
            raise ValueError(f"Hard-margin optimization failed: {optimized.message}")

        alpha = np.maximum(optimized.x, 0.0)
        support = np.flatnonzero(alpha > max(1e-8, self.tol))
        if len(support) == 0:
            raise ValueError("Hard-margin optimization found no support vectors")
        dual_coef = alpha[support] * signs[support]
        unshifted = kernel[:, support] @ dual_coef
        bias = float(np.mean(signs[support] - unshifted[support]))
        margin_error = 1.0 - signs * (unshifted + bias)
        if np.max(margin_error) > max(1e-5, 10 * self.tol):
            raise ValueError("Hard-margin optimization did not satisfy the margin constraints")

        self.classes_ = classes
        self.support_ = support
        self.support_vectors_ = features[support]
        self.dual_coef_ = dual_coef
        self.intercept_ = bias
        self.alpha_ = alpha
        self.min_training_margin_ = float(np.min(signs * (unshifted + bias)))
        if self.kernel == "linear":
            self.coef_ = self.support_vectors_.T @ dual_coef
        return self

    def decision_function(self, X):
        """Return signed distances in kernel decision units."""
        check_is_fitted(self, "support_vectors_")
        features = np.asarray(X, dtype=float)
        if features.ndim != 2 or features.shape[1] != self.n_features_in_:
            raise ValueError("X has the wrong number of features")
        if not np.isfinite(features).all():
            raise ValueError("X must contain only finite numeric values")
        return (
            self._kernel_matrix(features, self.support_vectors_) @ self.dual_coef_
            + self.intercept_
        )

    def predict(self, X):
        """Predict one of the two fitted labels."""
        decision = self.decision_function(X)
        return self.classes_[(decision >= 0).astype(int)]


def _scaled_pipeline(estimator, name: str, scale: bool) -> Pipeline:
    return Pipeline([("scaler", StandardScaler() if scale else "passthrough"), (name, estimator)])


def make_hard_margin_svm(
    kernel: str = "linear",
    gamma: Union[str, float] = "scale",
    scale: bool = True,
    tol: float = 1e-8,
    max_iter: int = 2000,
) -> Pipeline:
    """Build a scaled one-versus-one hard-margin classifier.

    Each class pair must be separable in the chosen kernel feature space.
    """
    binary = HardMarginSVM(kernel=kernel, gamma=gamma, tol=tol, max_iter=max_iter)
    return _scaled_pipeline(OneVsOneClassifier(binary), "hard_margin_svm", scale)


def make_svm_classifier(
    C: float = 1.0, kernel: str = "rbf", gamma: Union[str, float] = "scale", scale: bool = True
) -> Pipeline:
    """Build a scaled soft-margin SVC classifier."""
    if not np.isfinite(C) or C <= 0:
        raise ValueError("C must be positive and finite")
    return _scaled_pipeline(SVC(C=C, kernel=kernel, gamma=gamma), "svm", scale)


def make_knn_classifier(
    n_neighbors: int = 5, weights: str = "uniform", scale: bool = True
) -> Pipeline:
    """Build a scaled K-nearest-neighbors classifier."""
    if not isinstance(n_neighbors, int) or isinstance(n_neighbors, bool) or n_neighbors < 1:
        raise ValueError("n_neighbors must be a positive integer")
    if weights not in ("uniform", "distance"):
        raise ValueError("weights must be 'uniform' or 'distance'")
    return _scaled_pipeline(
        KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights), "knn", scale
    )


def make_logistic_classifier(
    C: float = 1.0,
    class_weight=None,
    scale: bool = True,
    max_iter: int = 1000,
) -> Pipeline:
    """Build a logistic classification pipeline with probability estimates."""
    if not np.isfinite(C) or C <= 0:
        raise ValueError("C must be positive and finite")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    return _scaled_pipeline(
        LogisticRegression(C=C, class_weight=class_weight, max_iter=max_iter),
        "logistic",
        scale,
    )
