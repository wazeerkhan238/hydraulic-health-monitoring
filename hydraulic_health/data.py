"""Data download, loading, labels and the leakage-safe split.

Dataset: UCI Machine Learning Repository, dataset 447,
"Condition Monitoring of Hydraulic Systems" (Helwig, Pignanelli & Schuetze, 2015),
CC BY 4.0. https://doi.org/10.24432/C5CW21
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_PAGE = "https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems"
DATASET_URL = ("https://archive.ics.uci.edu/static/public/447/"
               "condition+monitoring+of+hydraulic+systems.zip")
DATASET_DOI = "https://doi.org/10.24432/C5CW21"
DATASET_SHA256 = "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"

CYCLE_SECONDS = 60
MODEL_HZ = 10                      # every sensor is brought to 10 samples per second
TIME_STEPS = CYCLE_SECONDS * MODEL_HZ


@dataclass(frozen=True)
class Sensor:
    name: str
    hz: int
    unit: str
    description: str


# The 14 physical sensors on the test rig.
SENSORS = [
    Sensor("PS1", 100, "bar", "Pressure 1"),
    Sensor("PS2", 100, "bar", "Pressure 2"),
    Sensor("PS3", 100, "bar", "Pressure 3"),
    Sensor("PS4", 100, "bar", "Pressure 4"),
    Sensor("PS5", 100, "bar", "Pressure 5"),
    Sensor("PS6", 100, "bar", "Pressure 6"),
    Sensor("EPS1", 100, "W", "Motor power"),
    Sensor("FS1", 10, "L/min", "Volume flow 1"),
    Sensor("FS2", 10, "L/min", "Volume flow 2"),
    Sensor("TS1", 1, "degC", "Temperature 1"),
    Sensor("TS2", 1, "degC", "Temperature 2"),
    Sensor("TS3", 1, "degC", "Temperature 3"),
    Sensor("TS4", 1, "degC", "Temperature 4"),
    Sensor("VS1", 1, "mm/s", "Vibration"),
]
SENSOR_NAMES = [s.name for s in SENSORS]

# Virtual (calculated) channels in the archive that are NOT used as inputs.
EXCLUDED_VIRTUAL = {
    "CE": "Cooling efficiency (virtual). It is essentially the cooler label itself, "
          "so using it would let the model read the answer.",
    "CP": "Cooling power (virtual), calculated from other measurements.",
    "SE": "Efficiency factor (virtual), calculated from other measurements.",
}

PROFILE_COLUMNS = ["cooler", "valve", "pump_leakage", "accumulator", "unstable"]
CONDITION_COLUMNS = ["cooler", "valve", "pump_leakage", "accumulator"]

# Five health checks. Values are the codes in profile.txt, names are plain English.
TARGETS = {
    "cooler": {
        "column": "cooler", "values": [3, 20, 100],
        "names": ["Close to total failure", "Reduced efficiency", "Full efficiency"],
        "title": "Cooler condition",
    },
    "valve": {
        "column": "valve", "values": [73, 80, 90, 100],
        "names": ["Close to total failure", "Severe lag", "Small lag", "Optimal switching"],
        "title": "Valve condition",
    },
    "pump": {
        "column": "pump_leakage", "values": [0, 1, 2],
        "names": ["No leakage", "Weak leakage", "Severe leakage"],
        "title": "Pump internal leakage",
    },
    "accumulator": {
        "column": "accumulator", "values": [90, 100, 115, 130],
        "names": ["Close to total failure", "Severely reduced pressure",
                  "Slightly reduced pressure", "Optimal pressure"],
        "title": "Hydraulic accumulator",
    },
    "stability": {
        "column": "unstable", "values": [0, 1],
        "names": ["Stable operation", "Not yet stable"],
        "title": "Operating stability",
    },
}
TARGET_ORDER = list(TARGETS)
N_CLASSES = {k: len(v["values"]) for k, v in TARGETS.items()}


# --------------------------------------------------------------------------- download
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_raw_dataset(raw_dir: Path, zip_path: Path, download: bool = True) -> dict:
    """Make sure profile.txt and the 14 sensor files exist. Downloads the official archive."""
    raw_dir = Path(raw_dir)
    required = [raw_dir / "profile.txt"] + [raw_dir / f"{n}.txt" for n in SENSOR_NAMES]
    info = {"source_page": DATASET_PAGE, "archive_url": DATASET_URL, "doi": DATASET_DOI,
            "expected_sha256": DATASET_SHA256, "archive_sha256": None, "sha256_matches": None}
    if all(p.exists() for p in required):
        if Path(zip_path).exists():
            info["archive_sha256"] = sha256_file(zip_path)
            info["sha256_matches"] = info["archive_sha256"] == DATASET_SHA256
        return info
    if not download:
        raise FileNotFoundError(f"Raw files missing in {raw_dir} and download disabled.")
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        print(f"Downloading the official UCI dataset from\n  {DATASET_URL}")
        urllib.request.urlretrieve(DATASET_URL, zip_path)
    info["archive_sha256"] = sha256_file(zip_path)
    info["sha256_matches"] = info["archive_sha256"] == DATASET_SHA256
    if not info["sha256_matches"]:
        print("WARNING: archive checksum differs from the one recorded in this project. "
              "UCI may have repackaged the files; the row/column checks below still apply.")
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            name = Path(member).name
            if name.endswith(".txt"):
                (raw_dir / name).write_bytes(archive.read(member))
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Archive did not contain: {missing}")
    return info


# --------------------------------------------------------------------------- loading
def read_matrix(path: Path) -> np.ndarray:
    return pd.read_csv(path, sep="\t", header=None, dtype=np.float32,
                       engine="c").to_numpy(dtype=np.float32)


def load_profile(raw_dir: Path) -> pd.DataFrame:
    profile = pd.read_csv(Path(raw_dir) / "profile.txt", sep="\t", header=None,
                          names=PROFILE_COLUMNS)
    profile = profile.astype(int)
    # A block = a run of consecutive cycles with the same component conditions.
    # The stability flag is deliberately NOT part of the block definition, so the
    # warm-up cycles stay in the same block (and split) as the steady cycles after them.
    changed = profile[CONDITION_COLUMNS].ne(profile[CONDITION_COLUMNS].shift()).any(axis=1)
    profile["experimental_block"] = changed.cumsum().astype(int)
    profile["cycle_id"] = np.arange(len(profile), dtype=int)
    return profile


def to_model_rate(values: np.ndarray, hz: int) -> list[tuple[str, np.ndarray]]:
    """Bring one sensor to 10 Hz. Returns (suffix, array of shape [cycles, 600])."""
    expected = CYCLE_SECONDS * hz
    if values.shape[1] != expected:
        raise ValueError(f"Expected {expected} samples per cycle at {hz} Hz, got {values.shape[1]}")
    if hz == MODEL_HZ:
        return [("", values.astype(np.float32))]
    if hz > MODEL_HZ:
        factor = hz // MODEL_HZ
        block = values.reshape(values.shape[0], TIME_STEPS, factor).astype(np.float64)
        return [("mean", block.mean(axis=2).astype(np.float32)),
                ("std", block.std(axis=2).astype(np.float32))]
    factor = MODEL_HZ // hz                      # 1 Hz sensors: hold each value for 10 steps
    return [("", np.repeat(values, factor, axis=1).astype(np.float32))]


def build_dataset(raw_dir: Path, cache_npz: Path, cache_csv: Path, rebuild: bool = False):
    """Return sequences [cycles, 600, channels], channel names, channel->sensor, metadata."""
    cache_npz, cache_csv = Path(cache_npz), Path(cache_csv)
    if cache_npz.exists() and cache_csv.exists() and not rebuild:
        data = np.load(cache_npz, allow_pickle=False)
        return (data["sequences"], list(data["channel_names"]), list(data["channel_sensor"]),
                pd.read_csv(cache_csv))
    profile = load_profile(raw_dir)
    arrays, names, owners = [], [], []
    for sensor in SENSORS:
        print(f"  reading {sensor.name} ({sensor.hz} Hz)")
        raw = read_matrix(Path(raw_dir) / f"{sensor.name}.txt")
        if raw.shape[0] != len(profile):
            raise ValueError(f"{sensor.name}: {raw.shape[0]} rows, profile has {len(profile)}")
        if not np.isfinite(raw).all():
            raise ValueError(f"{sensor.name} contains missing or infinite values")
        for suffix, arr in to_model_rate(raw, sensor.hz):
            arrays.append(arr)
            names.append(sensor.name if not suffix else f"{sensor.name}_{suffix}")
            owners.append(sensor.name)
    sequences = np.stack(arrays, axis=2).astype(np.float32)
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_npz, sequences=sequences, channel_names=np.asarray(names),
                        channel_sensor=np.asarray(owners))
    profile.to_csv(cache_csv, index=False)
    return sequences, names, owners, profile


def encode_labels(metadata: pd.DataFrame) -> dict[str, np.ndarray]:
    labels = {}
    for target, spec in TARGETS.items():
        column = metadata[spec["column"]].to_numpy()
        mapping = {v: i for i, v in enumerate(spec["values"])}
        unknown = sorted(set(np.unique(column)) - set(mapping))
        if unknown:
            raise ValueError(f"Unexpected codes for {target}: {unknown}")
        labels[target] = np.array([mapping[v] for v in column], dtype=np.int64)
    return labels


def sensor_channel_index(channel_sensor: list[str]) -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for i, owner in enumerate(channel_sensor):
        index.setdefault(owner, []).append(i)
    return index


# --------------------------------------------------------------------------- split
def make_block_split(metadata: pd.DataFrame, labels: dict[str, np.ndarray],
                     fractions=(0.65, 0.15, 0.20), n_trials: int = 3000, seed: int = 20261127):
    """Assign whole experimental blocks to train/validation/test.

    Many random block orders are tried; the one whose validation and test sets best
    represent every class of every health check is kept. No block is ever split.
    """
    blocks = metadata["experimental_block"].to_numpy()
    block_ids = np.unique(blocks)
    columns = []
    for target in TARGET_ORDER:
        for c in range(N_CLASSES[target]):
            columns.append((labels[target] == c).astype(np.int64))
    indicator = np.stack(columns, axis=1)                          # cycles x classes
    per_block = np.zeros((len(block_ids), indicator.shape[1]), dtype=np.int64)
    position = {b: i for i, b in enumerate(block_ids)}
    rows = np.array([position[b] for b in blocks])
    np.add.at(per_block, rows, indicator)
    block_size = np.bincount(rows, minlength=len(block_ids))
    total = block_size.sum()
    class_total = per_block.sum(axis=0)
    target_cycles = np.asarray(fractions) * total

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_trials):
        order = rng.permutation(len(block_ids))
        assigned = np.zeros(len(block_ids), dtype=np.int64)
        filled = np.zeros(3)
        for b in order:
            gap = (target_cycles - filled) / target_cycles
            s = int(np.argmax(gap))
            assigned[b] = s
            filled[s] += block_size[b]
        score = np.inf
        for s in (1, 2):
            counts = per_block[assigned == s].sum(axis=0)
            expected = class_total * fractions[s]
            score = min(score, float(np.min(counts / np.maximum(expected, 1))))
        if best is None or score > best[0]:
            best = (score, assigned.copy())
    score, assigned = best
    split_names = np.array(["train", "validation", "test"])
    split = pd.Series(split_names[assigned[rows]], index=metadata.index, name="split")
    diagnostics = {
        "strategy": "whole experimental blocks (same cooler/valve/pump/accumulator settings) "
                    "assigned to one split only",
        "n_blocks": int(len(block_ids)),
        "blocks_per_split": {str(n): int((assigned == i).sum()) for i, n in enumerate(split_names)},
        "cycles_per_split": {str(n): int((split == n).sum()) for n in split_names},
        "worst_class_coverage_ratio": round(float(score), 3),
        "block_overlap": 0,
    }
    return split, diagnostics


def check_split(metadata: pd.DataFrame, split: pd.Series) -> None:
    frame = pd.DataFrame({"block": metadata["experimental_block"].to_numpy(),
                          "split": np.asarray(split)})
    if (frame.groupby("block")["split"].nunique() > 1).any():
        raise AssertionError("A block was split across train/validation/test")


def channel_stats(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=(0, 1), dtype=np.float64)
    std = x_train.std(axis=(0, 1), dtype=np.float64)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def save_json(obj, path: Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
