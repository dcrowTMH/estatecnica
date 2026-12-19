"""Named categorical frequency tables and category collapsing."""

import pandas as pd


def contingency_table(x, y=None, col_a=None, col_b=None, dropna=True) -> pd.DataFrame:
    """Count two categorical variables, preserving their names."""
    if isinstance(x, pd.DataFrame):
        if col_a is None or col_b is None or col_a not in x or col_b not in x:
            raise ValueError("DataFrame input needs valid col_a and col_b")
        first, second = x[col_a], x[col_b]
    else:
        if y is None:
            raise ValueError("two categorical vectors are required")
        first, second = pd.Series(x), pd.Series(y)
    if len(first) != len(second):
        raise ValueError("categorical vectors must have equal lengths")
    return pd.crosstab(first, second, dropna=dropna)


def collapse_rare_categories(series, min_count=None, min_fraction=None,
                             other_label="Other") -> pd.Series:
    """Replace observed categories below a count or fraction threshold."""
    result = pd.Series(series).copy()
    if (min_count is None) == (min_fraction is None):
        raise ValueError("set exactly one of min_count or min_fraction")
    if min_count is not None and (not isinstance(min_count, int) or min_count < 1):
        raise ValueError("min_count must be a positive integer")
    if min_fraction is not None and not 0 < min_fraction <= 1:
        raise ValueError("min_fraction must be in (0, 1]")
    counts = result.value_counts(dropna=True)
    threshold = min_count if min_count is not None else min_fraction * result.notna().sum()
    rare = counts.index[counts < threshold]
    if other_label in counts.index and len(rare):
        raise ValueError("other_label conflicts with an existing category")
    return result.astype(object).where(~result.isin(rare), other_label)


def proportion_table(table, normalize="index") -> pd.DataFrame:
    """Normalize a nonnegative contingency table by row, column, or all."""
    if not isinstance(table, pd.DataFrame) or table.empty:
        raise ValueError("table must be a nonempty DataFrame")
    if normalize not in ("index", "columns", "all"):
        raise ValueError("normalize must be 'index', 'columns', or 'all'")
    values = table.to_numpy(dtype=float)
    if not pd.notna(values).all() or (values < 0).any():
        raise ValueError("counts must be finite and nonnegative")
    divisor = (table.sum(axis=1).replace(0, float("nan")) if normalize == "index"
               else table.sum(axis=0).replace(0, float("nan")) if normalize == "columns"
               else table.to_numpy().sum())
    if normalize == "all" and divisor == 0:
        raise ValueError("table needs a positive total count")
    if normalize == "index":
        return table.div(divisor, axis=0)
    return table.div(divisor, axis=1) if normalize == "columns" else table / divisor
