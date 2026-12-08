"""Metrics, sensor-failure and noise stress tests, and figures.

Every model is evaluated through the same interface: predict(x) -> list of
probability arrays, one per health check, in TARGET_ORDER.
"""
from __future__ import annotations

from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from .data import SENSOR_NAMES, TARGETS, TARGET_ORDER

Predict = Callable[[np.ndarray], list]


def scores(y_true: np.ndarray, prob: np.ndarray) -> dict:
    y_pred = np.argmax(prob, axis=1)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred))}


def evaluate_clean(predict: Predict, x, labels, model: str, seed, split: str) -> list[dict]:
    probs = predict(x)
    rows = []
    for target, prob in zip(TARGET_ORDER, probs):
        rows.append({"model": model, "seed": seed, "split": split, "target": target,
                     **scores(labels[target], prob)})
    return rows


def blank(x: np.ndarray, channels: list[int]) -> np.ndarray:
    """A failed sensor is shown as its training average (0 after standardisation)."""
    out = x.copy()
    out[:, :, channels] = 0.0
    return out


def stress_tests(predict: Predict, x, labels, sensor_channels: dict[str, list[int]],
                 model: str, seed, noise_levels=(0.1, 0.25, 0.5), multi_counts=(2, 3),
                 multi_repeats: int = 5, rng_seed: int = 7):
    rng = np.random.default_rng(rng_seed)
    single, multi, noise = [], [], []
    for sensor in SENSOR_NAMES:
        probs = predict(blank(x, sensor_channels[sensor]))
        for target, prob in zip(TARGET_ORDER, probs):
            single.append({"model": model, "seed": seed, "failed_sensor": sensor,
                           "target": target, "macro_f1": scores(labels[target], prob)["macro_f1"]})
    for count in multi_counts:
        for rep in range(multi_repeats):
            chosen = rng.choice(SENSOR_NAMES, size=count, replace=False)
            channels = [c for s in chosen for c in sensor_channels[s]]
            probs = predict(blank(x, channels))
            for target, prob in zip(TARGET_ORDER, probs):
                multi.append({"model": model, "seed": seed, "n_failed": count, "repeat": rep,
                              "failed_sensors": "+".join(chosen), "target": target,
                              "macro_f1": scores(labels[target], prob)["macro_f1"]})
    for level in noise_levels:
        noisy = x + rng.normal(0.0, level, size=x.shape).astype(np.float32)
        probs = predict(noisy)
        for target, prob in zip(TARGET_ORDER, probs):
            noise.append({"model": model, "seed": seed, "noise_std": level, "target": target,
                          "macro_f1": scores(labels[target], prob)["macro_f1"]})
    return single, multi, noise


def summarise(clean: pd.DataFrame, single: pd.DataFrame, multi: pd.DataFrame,
              noise: pd.DataFrame) -> pd.DataFrame:
    """One row per model and health check: clean, average/worst one-sensor failure, noise."""
    test = clean[clean["split"] == "test"]
    rows = []
    for (model, target), grp in test.groupby(["model", "target"], sort=False):
        s = single[(single.model == model) & (single.target == target)]
        per_sensor = s.groupby("failed_sensor")["macro_f1"].mean()
        m = multi[(multi.model == model) & (multi.target == target)]
        nz = noise[(noise.model == model) & (noise.target == target)]
        rows.append({
            "model": model, "target": target,
            "clean_macro_f1_mean": grp["macro_f1"].mean(),
            "clean_macro_f1_std": grp["macro_f1"].std(ddof=0),
            "clean_accuracy_mean": grp["accuracy"].mean(),
            "one_sensor_failed_avg_f1": per_sensor.mean() if len(s) else np.nan,
            "one_sensor_failed_worst_f1": per_sensor.min() if len(s) else np.nan,
            "worst_failed_sensor": (per_sensor.idxmin() if len(s) and per_sensor.min() < per_sensor.max()
                                    else ("none" if len(s) else "")),
            "three_sensors_failed_avg_f1": m[m.n_failed == 3]["macro_f1"].mean() if len(m) else np.nan,
            "noise_0.25_f1": nz[np.isclose(nz.noise_std, 0.25)]["macro_f1"].mean() if len(nz) else np.nan,
        })
    return pd.DataFrame(rows)


def occlusion_importance(clean: pd.DataFrame, single: pd.DataFrame, model: str) -> pd.DataFrame:
    """How much macro-F1 drops when each sensor is removed (higher = model relies on it more)."""
    test = clean[(clean.model == model) & (clean.split == "test")]
    base = test.groupby("target")["macro_f1"].mean()
    s = single[single.model == model].groupby(["failed_sensor", "target"])["macro_f1"].mean()
    table = (base - s.unstack("target")).reindex(index=SENSOR_NAMES, columns=TARGET_ORDER)
    return table.clip(lower=0.0)


# --------------------------------------------------------------------------- figures
TITLES = {k: v["title"] for k, v in TARGETS.items()}


def fig_model_comparison(summary: pd.DataFrame, path):
    models = list(dict.fromkeys(summary["model"]))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    xs = np.arange(len(TARGET_ORDER))
    for i, model in enumerate(models):
        part = summary[summary.model == model].set_index("target").reindex(TARGET_ORDER)
        ax.bar(xs + i * width - 0.4 + width / 2, part["clean_macro_f1_mean"], width,
               yerr=part["clean_macro_f1_std"].fillna(0), capsize=3, label=model)
    ax.set_xticks(xs, [TITLES[t] for t in TARGET_ORDER])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1 on held-out test blocks")
    ax.set_title("Health-check accuracy with all sensors working")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_sensor_failure(single: pd.DataFrame, path):
    models = list(dict.fromkeys(single["model"]))
    fig, axes = plt.subplots(len(TARGET_ORDER), 1, figsize=(11, 2.3 * len(TARGET_ORDER)),
                             sharex=True)
    for ax, target in zip(np.atleast_1d(axes), TARGET_ORDER):
        for model in models:
            s = single[(single.model == model) & (single.target == target)]
            series = s.groupby("failed_sensor")["macro_f1"].mean().reindex(SENSOR_NAMES)
            ax.plot(SENSOR_NAMES, series.values, marker="o", ms=3, label=model)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Macro-F1")
        ax.set_title(f"{TITLES[target]}: accuracy when one sensor fails", fontsize=9)
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=len(models), loc="lower left")
    np.atleast_1d(axes)[-1].set_xlabel("Failed sensor")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_noise(noise: pd.DataFrame, clean: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for model in dict.fromkeys(noise["model"]):
        base = clean[(clean.model == model) & (clean.split == "test")]["macro_f1"].mean()
        nz = noise[noise.model == model].groupby("noise_std")["macro_f1"].mean()
        ax.plot([0.0, *nz.index], [base, *nz.values], marker="o", label=model)
    ax.set_xlabel("Added noise (in standard deviations of each sensor)")
    ax.set_ylabel("Macro-F1, averaged over the five checks")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("Accuracy with noisy sensors")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_importance(table: pd.DataFrame, path, title: str):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(table.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(table.columns)), [TITLES[c] for c in table.columns], rotation=30,
                  ha="right")
    ax.set_yticks(range(len(table.index)), table.index)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            if np.isfinite(v) and v >= 0.05:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white")
    fig.colorbar(im, ax=ax, label="Drop in macro-F1 when the sensor is removed")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_confusion(predict: Predict, x, labels, path, model_name: str):
    probs = predict(x)
    fig, axes = plt.subplots(1, len(TARGET_ORDER), figsize=(4.0 * len(TARGET_ORDER), 4.2))
    for ax, target, prob in zip(axes, TARGET_ORDER, probs):
        names = TARGETS[target]["names"]
        cm = confusion_matrix(labels[target], prob.argmax(1), labels=range(len(names)))
        ax.imshow(cm, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        short = [n.replace("Close to total failure", "Near failure") for n in names]
        ax.set_xticks(range(len(names)), short, rotation=40, ha="right", fontsize=7)
        ax.set_yticks(range(len(names)), short, fontsize=7)
        ax.set_title(TITLES[target], fontsize=9)
        ax.set_xlabel("Predicted", fontsize=8)
    axes[0].set_ylabel("True", fontsize=8)
    fig.suptitle(f"Confusion matrices on the test blocks: {model_name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_time_attention(cams: dict[str, np.ndarray], labels: dict, path, seconds: int = 60):
    fig, axes = plt.subplots(len(TARGET_ORDER), 1, figsize=(10, 2.2 * len(TARGET_ORDER)),
                             sharex=True)
    for ax, target in zip(np.atleast_1d(axes), TARGET_ORDER):
        cam = cams[target]
        per_sec = cam[:, :seconds * (cam.shape[1] // seconds)].reshape(len(cam), seconds, -1).mean(2)
        for c, name in enumerate(TARGETS[target]["names"]):
            mask = labels[target] == c
            if mask.any():
                ax.plot(np.arange(seconds), per_sec[mask].mean(0), label=name)
        ax.set_ylabel("Attention")
        ax.set_title(f"{TITLES[target]}: which seconds of the 60-s cycle the network used",
                     fontsize=9)
        ax.legend(fontsize=6, ncol=4, loc="upper right")
    np.atleast_1d(axes)[-1].set_xlabel("Time within the cycle (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_sensor_time(saliency: dict[str, np.ndarray], path):
    fig, axes = plt.subplots(1, len(TARGET_ORDER), figsize=(4.2 * len(TARGET_ORDER), 4.6),
                             sharey=True)
    for ax, target in zip(np.atleast_1d(axes), TARGET_ORDER):
        heat = saliency[target].mean(axis=0)
        heat = heat / (heat.max() + 1e-12)
        ax.imshow(heat, aspect="auto", cmap="magma", vmin=0, vmax=1)
        ax.set_yticks(range(len(SENSOR_NAMES)), SENSOR_NAMES, fontsize=7)
        ax.set_xlabel("Second of cycle", fontsize=8)
        ax.set_title(TITLES[target], fontsize=9)
    fig.suptitle("Which sensor, at which second, drove each decision (gradient x input)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_sensors(saliency: dict[str, np.ndarray], k: int = 3) -> dict[str, list[str]]:
    out = {}
    for target in TARGET_ORDER:
        totals = saliency[target].sum(axis=(0, 2))
        out[target] = [SENSOR_NAMES[i] for i in np.argsort(totals)[::-1][:k]]
    return out


def health_report(probs: list[np.ndarray], labels: dict, cycle_ids, saliency=None,
                  model_name: str = "") -> str:
    """Plain-English health report card for a few example cycles."""
    lines = [f"# Example health reports ({model_name})", ""]
    for i, cid in enumerate(cycle_ids):
        lines.append(f"## Cycle {cid}")
        lines.append("")
        lines.append("| Check | Diagnosis | Confidence | True condition | Main evidence |")
        lines.append("|---|---|---|---|---|")
        for k, target in enumerate(TARGET_ORDER):
            names = TARGETS[target]["names"]
            p = probs[k][i]
            pred = int(np.argmax(p))
            truth = names[int(labels[target][i])]
            mark = "" if pred == int(labels[target][i]) else " (wrong)"
            evidence = ""
            if saliency is not None:
                totals = saliency[target][i].sum(axis=1)
                evidence = ", ".join(SENSOR_NAMES[j] for j in np.argsort(totals)[::-1][:3])
            lines.append(f"| {TITLES[target]} | {names[pred]}{mark} | {p[pred]:.0%} | {truth} |"
                         f" {evidence} |")
        lines.append("")
    return "\n".join(lines)
