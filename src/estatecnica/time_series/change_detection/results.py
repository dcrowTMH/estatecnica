"""Structured results for sequential change detectors."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class CusumResult:
    """CUSUM trace and alarms, indexed by monitoring observation time."""

    target: float
    sigma: float
    k: float
    h: float
    table: pd.DataFrame

    @property
    def alarm_indices(self) -> pd.DatetimeIndex:
        return self.table.index[self.table["alarm"]]

    @property
    def first_alarm(self):
        return self.alarm_indices[0] if len(self.alarm_indices) else None

    @property
    def alarm_event_indices(self) -> pd.DatetimeIndex:
        return self.table.index[self.table["alarm_event"]]


@dataclass(frozen=True)
class EwmaResult:
    """EWMA trace, control limits, and alarms."""

    target: float
    sigma: float
    lam: float
    width: float
    exact_limits: bool
    table: pd.DataFrame

    @property
    def alarm_indices(self) -> pd.DatetimeIndex:
        return self.table.index[self.table["alarm"]]

    @property
    def first_alarm(self):
        return self.alarm_indices[0] if len(self.alarm_indices) else None

    @property
    def alarm_event_indices(self) -> pd.DatetimeIndex:
        return self.table.index[self.table["alarm_event"]]
