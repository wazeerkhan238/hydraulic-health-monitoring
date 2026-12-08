"""Classical machine-learning baselines on hand-made summary features."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from .data import MODEL_HZ, N_CLASSES, TARGET_ORDER

FEATURE_STATS = ["mean", "std", "min", "max", "q05", "q95", "slope", "mean_abs_change",
                 "skew", "kurtosis", "spectral_centroid", "low_freq_share"]


def extract_features(x: np.ndarray, channel_names: list[str]) -> pd.DataFrame:
    """Twelve summary numbers per channel and cycle (x: [cycles, time, channels])."""
    x = x.astype(np.float64)
    n, t, c = x.shape
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    q05, q95 = np.quantile(x, [0.05, 0.95], axis=1)
    tc = np.arange(t) - (t - 1) / 2.0
    slope = np.einsum("ntc,t->nc", x, tc) / np.sum(tc ** 2)
    mac = np.abs(np.diff(x, axis=1)).mean(axis=1)
    z = (x - mean[:, None, :]) / (std[:, None, :] + 1e-9)
    skew = (z ** 3).mean(axis=1)
    kurt = (z ** 4).mean(axis=1) - 3.0
    spec = np.abs(np.fft.rfft(x - mean[:, None, :], axis=1)) ** 2
    freqs = np.fft.rfftfreq(t, d=1.0 / MODEL_HZ)
    power = spec.sum(axis=1) + 1e-12
    centroid = np.einsum("nfc,f->nc", spec, freqs) / power
    low = spec[:, freqs <= 0.5, :].sum(axis=1) / power
    blocks = [mean, std, x.min(axis=1), x.max(axis=1), q05, q95, slope, mac, skew, kurt,
              centroid, low]
    data = np.concatenate(blocks, axis=1)
    columns = [f"{ch}__{stat}" for stat in FEATURE_STATS for ch in channel_names]
    return pd.DataFrame(data, columns=columns)


class ClassicalSuite:
    """One classifier per health check; predict() mirrors the deep model's output."""

    def __init__(self, kind: str, channel_names: list[str], seed: int = 20261127):
        self.kind = kind
        self.channel_names = channel_names
        self.seed = seed
        self.models = {}

    def _new(self):
        if self.kind == "Random Forest":
            return RandomForestClassifier(n_estimators=400, min_samples_leaf=1, n_jobs=-1,
                                          class_weight="balanced_subsample",
                                          random_state=self.seed)
        if self.kind == "Gradient Boosting":
            return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                                  max_leaf_nodes=31, l2_regularization=1e-3,
                                                  class_weight="balanced",
                                                  random_state=self.seed)
        raise ValueError(self.kind)

    def fit(self, x: np.ndarray, labels: dict[str, np.ndarray]):
        feats = extract_features(x, self.channel_names)
        for target in TARGET_ORDER:
            model = self._new()
            model.fit(feats, labels[target])
            self.models[target] = model
        return self

    def predict(self, x: np.ndarray) -> list[np.ndarray]:
        feats = extract_features(x, self.channel_names)
        out = []
        for target in TARGET_ORDER:
            model = self.models[target]
            prob = model.predict_proba(feats)
            full = np.zeros((len(feats), N_CLASSES[target]))
            full[:, model.classes_] = prob
            out.append(full)
        return out
