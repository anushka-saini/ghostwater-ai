"""Pointwise counts timesteps and point adjustment fills an event from one hit, so long
events dominate both. Event level counts each leak and false alarm once; we argue for it."""

import numpy as np

from ghostwater.data.leakdb import label_events


def _bounds(y):
    """Start and end (inclusive) of each run of ones."""
    ev = label_events(y)
    return zip(ev["start"].to_numpy(), ev["end"].to_numpy())


def _rate(a, b):
    """a / b, or nan when b is zero."""
    return a / b if b else float("nan")


def pointwise(y_pred, y_true):
    """Accuracy, precision, recall and f1 over timesteps. Undefined ratios are nan."""
    p = np.asarray(y_pred, dtype=bool)
    t = np.asarray(y_true, dtype=bool)
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    return {
        "accuracy": _rate(int((p == t).sum()), len(t)),
        "precision": _rate(tp, tp + fp),
        "recall": _rate(tp, tp + fn),
        "f1": _rate(2 * tp, 2 * tp + fp + fn),
    }


def adjust(y_pred, y_true):
    """Prediction after point adjustment: one hit inside an event fills the event."""
    p = np.asarray(y_pred, dtype=int).copy()
    for s, e in _bounds(y_true):
        if p[s : e + 1].any():
            p[s : e + 1] = 1
    return p


def point_adjusted(y_pred, y_true):
    """The four pointwise scores after point adjustment."""
    return pointwise(adjust(y_pred, y_true), y_true)


def event_level(y_pred, y_true):
    """Events hit at least once, events missed, predicted runs touching no event."""
    p = np.asarray(y_pred, dtype=int)
    t = np.asarray(y_true, dtype=int)
    hit = [bool(p[s : e + 1].any()) for s, e in _bounds(t)]
    false_runs = sum(1 for s, e in _bounds(p) if not t[s : e + 1].any())
    return {"detected": sum(hit), "missed": len(hit) - sum(hit), "false_runs": false_runs}
