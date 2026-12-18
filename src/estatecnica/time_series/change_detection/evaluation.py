"""Evaluation helpers for sequential alarms on known synthetic shifts."""

import pandas as pd

from .results import CusumResult, EwmaResult


def evaluate_online_alarms(result, true_change=None):
    """Report false alarm events and detection delay in steps and elapsed time.

    ``true_change`` is the first observation in the new regime. Without a
    change, every new alarm event is false and detection delay is undefined.
    An alarm already active at the true change counts as detection then.
    """
    if not isinstance(result, (CusumResult, EwmaResult)):
        raise TypeError("result must be a CUSUM or EWMA result")
    index = result.table.index
    events = result.table["alarm_event"].to_numpy(dtype=bool)
    if true_change is None:
        change_position = len(index)
    else:
        change = pd.Timestamp(true_change)
        if change not in index:
            raise ValueError("true_change must be a monitoring timestamp")
        change_position = int(index.get_loc(change))
    false_alarms = int(events[:change_position].sum())
    after = result.table["alarm"].to_numpy(dtype=bool)[change_position:]
    positions = after.nonzero()[0]
    first_detection = index[change_position + positions[0]] if len(positions) else None
    return {
        "detected": bool(len(positions)),
        "first_detection": first_detection,
        "detection_delay_steps": int(positions[0]) if len(positions) else None,
        "detection_delay_elapsed": first_detection - index[change_position] if first_detection is not None else None,
        "false_alarms_before": false_alarms,
        "false_alarm_rate": false_alarms / change_position if change_position else float("nan"),
        "false_signal_in_run": bool(false_alarms),
        "monitored_before_change": change_position,
    }
