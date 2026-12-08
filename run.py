"""Hydraulic system health monitoring - full pipeline.

    python run.py --quick      # short test run (~5 min) to check everything works
    python run.py              # full study (about 30-60 min on a Colab/Kaggle GPU)
    python run.py --skip-deep  # classical models only (no TensorFlow needed)

Results go to outputs/ (or outputs_quick/), trained models to outputs/models/.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from hydraulic_health import data as D
from hydraulic_health import evaluation as E
from hydraulic_health.classical import ClassicalSuite

ROOT = Path(__file__).resolve().parent
VERSION = "v3.2"


def _per_target(rows, model, seed, split):
    vals = {r["target"]: r["macro_f1"] for r in rows
            if r["model"] == model and r["seed"] == seed and r["split"] == split}
    return "  ".join(f"{t} {vals[t]:.3f}" for t in D.TARGET_ORDER if t in vals)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="tiny run to check the pipeline")
    p.add_argument("--skip-deep", action="store_true", help="classical models only")
    p.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--cache-dir", default=None,
                   help="where the downloaded zip and processed cache go (default: next to raw-dir)")
    p.add_argument("--out", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[20261127, 20261128, 20261129])
    p.add_argument("--epochs", type=int, default=150)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    print(f"Hydraulic system health monitoring - pipeline {VERSION}")
    quick = args.quick
    out = Path(args.out) if args.out else ROOT / ("outputs_quick" if quick else "outputs")
    models_dir = out / "models"
    out.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    seeds = args.seeds[:1] if quick else args.seeds
    epochs = 3 if quick else args.epochs

    # ------------------------------------------------------------------ 1. data
    print("1/8  Data")
    raw_dir = Path(args.raw_dir)
    cache = Path(args.cache_dir) if args.cache_dir else raw_dir.parent
    cache.mkdir(parents=True, exist_ok=True)
    provenance = D.ensure_raw_dataset(raw_dir, cache / "uci_hydraulic_447.zip",
                                      download=not args.no_download)
    seq, ch_names, ch_sensor, meta = D.build_dataset(
        raw_dir, cache / "sequences_10hz.npz", cache / "cycle_metadata.csv")
    labels = D.encode_labels(meta)
    sensor_channels = D.sensor_channel_index(ch_sensor)
    print(f"     {seq.shape[0]} cycles, {seq.shape[1]} time steps, {seq.shape[2]} channels "
          f"from {len(D.SENSOR_NAMES)} physical sensors")

    # ------------------------------------------------------------------ 2. split
    print("2/8  Leakage-safe split")
    split, split_info = D.make_block_split(meta, labels, n_trials=300 if quick else 3000)
    D.check_split(meta, split)
    pd.DataFrame({"cycle_id": meta["cycle_id"], "experimental_block": meta["experimental_block"],
                  "split": split}).to_csv(out / "split_assignments.csv", index=False)
    idx = {s: np.where(split.to_numpy() == s)[0] for s in ("train", "validation", "test")}
    mean, std = D.channel_stats(seq[idx["train"]])
    x = ((seq - mean) / std).astype(np.float32)
    X = {s: x[i] for s, i in idx.items()}
    Y = {s: {t: labels[t][i] for t in D.TARGET_ORDER} for s, i in idx.items()}
    D.save_json({"channel_names": ch_names, "channel_sensor": ch_sensor,
                 "mean": mean, "std": std}, out / "normalisation.json")
    print(f"     {split_info['cycles_per_split']}")

    clean_rows, single_rows, multi_rows, noise_rows, timing = [], [], [], [], {}
    predictors = {}

    # ------------------------------------------------------------------ 3. classical
    print("3/8  Classical machine-learning baselines")
    for kind in ("Random Forest", "Gradient Boosting"):
        started = time.time()
        suite = ClassicalSuite(kind, ch_names).fit(X["train"], Y["train"])
        timing[kind] = time.time() - started
        predictors[kind] = suite.predict
        for s in ("validation", "test"):
            clean_rows += E.evaluate_clean(suite.predict, X[s], Y[s], kind, 0, s)
        s1, m1, n1 = E.stress_tests(suite.predict, X["test"], Y["test"], sensor_channels, kind, 0,
                                    multi_repeats=2 if quick else 5)
        single_rows += s1; multi_rows += m1; noise_rows += n1
        print(f"     {kind}: done in {timing[kind]:.0f} s | validation macro-F1: "
              f"{_per_target(clean_rows, kind, 0, 'validation')}")

    # ------------------------------------------------------------------ 4. deep
    best = {}
    histories = []
    selection, config = {}, None
    if not args.skip_deep:
        print("4/8  Deep learning: multi-task residual 1D CNN")
        from hydraulic_health import deep as DL
        import tensorflow as tf
        print(f"     TensorFlow {tf.__version__}, GPU: {bool(tf.config.list_physical_devices('GPU'))}")
        smat = DL.sensor_matrix(sensor_channels, x.shape[2])
        # Choose the network design on the validation set only (normal training, first seed).
        selection = {}
        for cfg in DL.CONFIGS:
            m, _, secs = DL.train(X["train"], Y["train"], X["validation"], Y["validation"],
                                  seeds[0], False, smat, epochs=epochs, tag=f"select-{cfg}",
                                  config=cfg)
            rows = E.evaluate_clean(DL.make_predict(m), X["validation"], Y["validation"],
                                    cfg, 0, "validation")
            selection[cfg] = {"mean_macro_f1": float(np.mean([r["macro_f1"] for r in rows])),
                              **{r["target"]: r["macro_f1"] for r in rows}, "seconds": secs}
            print(f"     design {cfg}: validation macro-F1 "
                  f"{selection[cfg]['mean_macro_f1']:.3f} ({secs:.0f} s)")
            del m
        config = max(selection, key=lambda c: selection[c]["mean_macro_f1"])
        print(f"     -> using design '{config}'")
        variants = [("CNN (normal training)", False), ("CNN (sensor-failure training)", True)]
        for name, augment in variants:
            for seed in seeds:
                tag = f"{'robust' if augment else 'normal'}-{seed}"
                model, hist, secs = DL.train(X["train"], Y["train"], X["validation"],
                                             Y["validation"], seed, augment, smat,
                                             epochs=epochs, tag=tag, config=config)
                timing[f"{name} seed {seed}"] = secs
                h = pd.DataFrame(hist); h["epoch"] = np.arange(1, len(h) + 1)
                h["model"], h["seed"] = name, seed
                histories.append(h)
                predict = DL.make_predict(model)
                for s in ("validation", "test"):
                    clean_rows += E.evaluate_clean(predict, X[s], Y[s], name, seed, s)
                val_f1 = np.mean([r["macro_f1"] for r in clean_rows
                                  if r["model"] == name and r["seed"] == seed
                                  and r["split"] == "validation"])
                s1, m1, n1 = E.stress_tests(predict, X["test"], Y["test"], sensor_channels, name,
                                            seed, multi_repeats=2 if quick else 5)
                single_rows += s1; multi_rows += m1; noise_rows += n1
                print(f"     {name} seed {seed}: {secs:.0f} s, validation macro-F1 {val_f1:.3f}"
                      f" | {_per_target(clean_rows, name, seed, 'validation')}")
                if name not in best or val_f1 > best[name][0]:
                    best[name] = (val_f1, seed, model)
                    model.save(models_dir / f"{'robust' if augment else 'normal'}_cnn_best.keras")
        pd.concat(histories).to_csv(out / "training_history.csv", index=False)
    else:
        print("4/8  Deep learning skipped (--skip-deep)")

    clean = pd.DataFrame(clean_rows)
    single, multi, noise = (pd.DataFrame(r) for r in (single_rows, multi_rows, noise_rows))
    clean.to_csv(out / "metrics_clean.csv", index=False)
    single.to_csv(out / "stress_one_sensor_failed.csv", index=False)
    multi.to_csv(out / "stress_several_sensors_failed.csv", index=False)
    noise.to_csv(out / "stress_noise.csv", index=False)
    summary = E.summarise(clean, single, multi, noise)
    summary.to_csv(out / "summary_table.csv", index=False)

    # ------------------------------------------------------------------ 5. figures
    print("5/8  Figures")
    E.fig_model_comparison(summary, out / "fig1_model_comparison.png")
    E.fig_sensor_failure(single, out / "fig2_one_sensor_failure.png")
    E.fig_noise(noise, clean, out / "fig3_noise.png")
    reference = "CNN (normal training)" if best else "Gradient Boosting"
    importance = E.occlusion_importance(clean, single, reference)
    importance.to_csv(out / "sensor_importance_occlusion.csv")
    E.fig_importance(importance, out / "fig4_sensor_importance.png",
                     f"Sensors each check depends on ({reference})")
    final_name = "CNN (sensor-failure training)" if best else "Gradient Boosting"
    if best:
        from hydraulic_health import deep as DL
        final_predict_fn = DL.make_predict(best[final_name][2])
    else:
        final_predict_fn = predictors["Gradient Boosting"]
    E.fig_confusion(final_predict_fn, X["test"], Y["test"], out / "fig5_confusion_matrices.png",
                    final_name)

    # ------------------------------------------------------------------ 6. explanations
    explain = {}
    saliency = None
    if best:
        print("6/8  Explanations (Grad-CAM and gradient x input)")
        model = best[final_name][2]
        n = 64 if quick else len(X["test"])
        try:
            cams = DL.grad_cam(model, X["test"][:n])
            E.fig_time_attention(cams, {t: Y["test"][t][:n] for t in D.TARGET_ORDER},
                                 out / "fig6_time_attention.png")
            saliency = DL.gradient_x_input(model, X["test"][:n], sensor_channels)
            E.fig_sensor_time(saliency, out / "fig7_sensor_time_evidence.png")
            explain["top_sensors_gradient_x_input"] = E.top_sensors(saliency)
            peak = {}
            for t in D.TARGET_ORDER:
                prof = cams[t].reshape(len(cams[t]), 60, -1).mean(axis=(0, 2))
                peak[t] = int(np.argmax(prof))
            explain["peak_attention_second"] = peak
        except Exception as exc:  # explanations must never sink the run
            explain["error"] = repr(exc)
            print(f"     explanation step failed: {exc!r}")
    else:
        print("6/8  Explanations skipped (no deep model)")
    explain["top_sensors_occlusion"] = {
        t: list(importance[t].sort_values(ascending=False).index[:3]) for t in D.TARGET_ORDER}

    # ------------------------------------------------------------------ 7. edge
    edge_rows = []
    if best:
        print("7/8  Edge versions (TensorFlow Lite, int8)")
        model = best[final_name][2]
        try:
            keras_path = models_dir / "robust_cnn_best.keras"
            test_x = X["test"] if not quick else X["test"][:50]
            test_y = {t: v[:len(test_x)] for t, v in Y["test"].items()}
            f1 = lambda fn: float(np.mean([E.scores(test_y[t], p)["macro_f1"]
                                           for t, p in zip(D.TARGET_ORDER, fn(test_x))]))
            edge_rows.append({"version": "Keras float32 (reference)",
                              "size_kb": keras_path.stat().st_size / 1024,
                              "latency_ms": DL.keras_latency_ms(model, test_x),
                              "mean_macro_f1": f1(DL.make_predict(model))})
            rep = X["train"][np.random.default_rng(0).choice(len(X["train"]),
                                                             50 if quick else 300, replace=False)]
            paths = DL.convert_tflite(model, rep, models_dir)
            for version, path in paths.items():
                predict, run_one = DL.tflite_predict_fn(path)
                edge_rows.append({"version": version, "size_kb": path.stat().st_size / 1024,
                                  "latency_ms": DL.latency_ms(run_one, test_x,
                                                              50 if quick else 200),
                                  "mean_macro_f1": f1(predict)})
            pd.DataFrame(edge_rows).to_csv(out / "edge_benchmark.csv", index=False)
            _fig_edge(pd.DataFrame(edge_rows), out / "fig8_edge_versions.png")
        except Exception as exc:
            edge_rows.append({"version": "error", "error": repr(exc)})
            print(f"     edge step failed: {exc!r}")
    else:
        print("7/8  Edge step skipped (no deep model)")

    # ------------------------------------------------------------------ 8. report card + summary
    print("8/8  Health reports and summary")
    rng = np.random.default_rng(3)
    pick = np.sort(rng.choice(len(X["test"]), size=min(4, len(X["test"])), replace=False))
    probs = final_predict_fn(X["test"][pick])
    sal_pick = None
    if best and saliency is not None:
        sal_pick = DL.gradient_x_input(best[final_name][2], X["test"][pick], sensor_channels)
    report = E.health_report(probs, {t: Y["test"][t][pick] for t in D.TARGET_ORDER},
                             meta["cycle_id"].to_numpy()[idx["test"]][pick], sal_pick, final_name)
    (out / "health_report_examples.md").write_text(report)

    class_counts = {t: {D.TARGETS[t]["names"][c]: int((labels[t] == c).sum())
                        for c in range(D.N_CLASSES[t])} for t in D.TARGET_ORDER}
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__}
    try:
        import sklearn
        versions["scikit-learn"] = sklearn.__version__
        if best:
            import tensorflow as tf
            versions["tensorflow"] = tf.__version__
    except Exception:
        pass
    result = {
        "quick_run": quick,
        "dataset": {**provenance, "cycles": int(seq.shape[0]), "time_steps": int(seq.shape[1]),
                    "channels": int(seq.shape[2]), "physical_sensors": D.SENSOR_NAMES,
                    "excluded_virtual_channels": D.EXCLUDED_VIRTUAL, "class_counts": class_counts},
        "split": split_info,
        "summary_table": summary.round(4).to_dict(orient="records"),
        "pipeline_version": VERSION,
        "cnn_design_selection_on_validation": selection,
        "cnn_design_used": config,
        "best_seeds": {k: int(v[1]) for k, v in best.items()},
        "explanations": explain,
        "edge": edge_rows,
        "timing_seconds": {k: round(v, 1) for k, v in timing.items()},
        "total_minutes": round((time.time() - t0) / 60, 1),
        "versions": versions,
    }
    D.save_json(result, out / "summary.json")
    print(summary.round(3).to_string(index=False))
    archive = shutil.make_archive(str(out.parent / f"{out.name}_results"), "zip", out)
    print(f"Finished in {result['total_minutes']} min. Results: {archive}")
    return result


def _fig_edge(table: pd.DataFrame, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, col, label in zip(axes, ["size_kb", "latency_ms", "mean_macro_f1"],
                              ["Model size (KB)", "Time per diagnosis (ms, 1 CPU thread)",
                               "Mean macro-F1 (test)"]):
        ax.barh(table["version"], table[col])
        ax.set_xlabel(label)
        for i, v in enumerate(table[col]):
            ax.text(v, i, f" {v:.0f} KB" if col == "size_kb" else
                    (f" {v:.2f} ms" if col == "latency_ms" else f" {v:.3f}"), va="center", fontsize=8)
        ax.set_xlim(0, table[col].max() * 1.3)
    axes[1].set_yticklabels([])
    axes[2].set_yticklabels([])
    fig.suptitle("Full model vs small-device (edge) versions")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
