"""Clustering pipelines for numeric tabular data."""

from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_kmeans(
    n_clusters: int,
    random_state: int = 42,
    n_init: int = 10,
    scale: bool = True,
) -> Pipeline:
    """Build K-means with optional scaling and reproducible initialization.

    When scaling is enabled, fitted cluster centers are in standardized units.
    Use ``pipeline.named_steps['scaler'].inverse_transform`` for original units.
    """
    if not isinstance(n_clusters, int) or isinstance(n_clusters, bool) or n_clusters < 1:
        raise ValueError("n_clusters must be a positive integer")
    if not isinstance(n_init, int) or isinstance(n_init, bool) or n_init < 1:
        raise ValueError("n_init must be a positive integer")
    return Pipeline(
        [
            ("scaler", StandardScaler() if scale else "passthrough"),
            ("kmeans", KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)),
        ]
    )
