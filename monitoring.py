from collections import deque
from threading import Lock

import numpy as np
import pandas as pd

from features import CATEGORICAL, NUMERICAL

WINDOW_SIZE = 100
PSI_THRESHOLD = 0.25


def make_reference(train):
    reference = {}
    for feature in NUMERICAL:
        values = train[feature].dropna().to_numpy()
        candidates = np.unique(np.quantile(values, np.arange(1, 10) / 10))
        inner = candidates[(candidates > values.min()) & (candidates < values.max())]
        reference[feature] = {"edges": inner.tolist()}
    for feature in CATEGORICAL:
        reference[feature] = {"levels": sorted(train[feature].dropna().unique().tolist())}
    for feature, spec in reference.items():
        spec["counts"] = bin_counts(train[feature], spec).tolist()
    return reference


def bin_counts(values, spec):
    if "edges" in spec:
        finite_values = values.dropna().to_numpy()
        counts = np.histogram(finite_values, bins=[-np.inf, *spec["edges"], np.inf])[0]
        return np.append(counts, len(values) - len(finite_values))
    counts = [int(values.eq(level).sum()) for level in spec["levels"]]
    return np.array([*counts, len(values) - sum(counts)])


def population_stability(expected, observed):
    reference = np.maximum(expected / np.sum(expected), 0.0001)
    actual = np.maximum(observed / np.sum(observed), 0.0001)
    reference /= reference.sum()
    actual /= actual.sum()
    return float(np.sum((actual - reference) * np.log(actual / reference)))


class DriftMonitor:
    def __init__(self, reference):
        self.reference = reference
        self.lock = Lock()
        self.pending = []
        self.windows = deque(maxlen=2)
        self.completed_windows = 0

    def record_features(self, features):
        with self.lock:
            self.pending.append(features)
            if len(self.pending) < WINDOW_SIZE:
                return
            recent = pd.DataFrame(self.pending)
            scores = {
                feature: population_stability(spec["counts"], bin_counts(recent[feature], spec))
                for feature, spec in self.reference.items()
            }
            self.windows.append(scores)
            self.pending.clear()
            self.completed_windows += 1

    def snapshot(self):
        with self.lock:
            latest = self.windows[-1] if self.windows else {}
            alerts = sorted(
                feature for feature, value in latest.items()
                if len(self.windows) == 2 and value >= PSI_THRESHOLD
                and self.windows[0][feature] >= PSI_THRESHOLD
            )
            return {
                "pending": len(self.pending),
                "completed_windows": self.completed_windows,
                "psi": latest,
                "retrain_review": alerts,
            }
