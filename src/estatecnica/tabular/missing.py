"""Descriptive associations between missingness and observed features."""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind
from statsmodels.stats.multitest import multipletests


def missingness_associations(X: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Test whether target missingness is associated with observed features.

    These tests may challenge MCAR, but cannot distinguish MAR from MNAR.
    Rows where a comparison feature is missing are omitted for that feature.
    P-values are exploratory and Holm-adjusted across testable features.
    """
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a nonempty DataFrame with unique columns")
    if target_col not in X:
        raise ValueError("target_col must be a column of X")
    target_missing = X[target_col].isna()
    if target_missing.nunique() != 2:
        raise ValueError("target_col needs both missing and observed rows")

    rows = []
    for name in X.columns.drop(target_col):
        feature = X[name]
        valid = feature.notna()
        groups = target_missing[valid]
        row = {"feature": name, "test": None, "n_missing_target": int(groups.sum()),
               "n_observed_target": int((~groups).sum()), "p_value": np.nan,
               "p_value_holm": np.nan, "status": "insufficient_data"}
        if groups.nunique() != 2:
            rows.append(row)
            continue
        observed = feature[valid]
        if pd.api.types.is_numeric_dtype(observed) and not pd.api.types.is_bool_dtype(observed):
            values = pd.to_numeric(observed, errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{name} must contain finite values when observed")
            first, second = values[groups.to_numpy()], values[~groups.to_numpy()]
            row["test"] = "welch"
            if min(len(first), len(second)) >= 2 and (np.var(first) > 0 or np.var(second) > 0):
                row["p_value"] = float(ttest_ind(first, second, equal_var=False).pvalue)
                row["status"] = "ok"
        else:
            table = pd.crosstab(observed, groups)
            row["test"] = "chi_square"
            if table.shape[0] >= 2 and table.shape[1] == 2:
                _, p_value, _, expected = chi2_contingency(table, correction=False)
                row["p_value"] = float(p_value)
                row["status"] = "sparse_expected_counts" if (expected < 5).any() else "ok"
        rows.append(row)

    result = pd.DataFrame(rows, columns=["feature", "test", "n_missing_target",
                                         "n_observed_target", "p_value",
                                         "p_value_holm", "status"])
    if not result.empty:
        testable = result["p_value"].notna()
        if testable.any():
            result.loc[testable, "p_value_holm"] = multipletests(
                result.loc[testable, "p_value"], method="holm"
            )[1]
    return result
