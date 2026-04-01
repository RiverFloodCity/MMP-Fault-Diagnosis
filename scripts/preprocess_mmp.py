from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import h5py
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "h5py is required to preprocess the MMP dataset. Install it in your environment first."
    ) from e


DEFAULT_RAW_DIR = Path(
    "dataset/Multivariate time series data of milling processes with varying tool wear and machine tools"
)

PREFERRED_MACHINE_SIGNAL_KEYS = [
    "position_control_deviation_axis_x",
    "position_control_deviation_axis_y",
    "tool_position_x",
    "tool_position_y",
    "tool_position_z",
    "torque_axis_x",
    "torque_axis_y",
    "torque_axis_z",
    "torque_spindle",
]

PREFERRED_SENSOR_SIGNAL_KEYS = [
    "force_sensor_x",
    "force_sensor_y",
    "force_sensor_z",
]


@dataclass
class MmpFileRecord:
    path: Path
    filename: str
    machine: int
    tool: int
    run: int
    cumulated_tool_contact_time: float
    wear: int
    label_name: str
    label_id: int
    n_steps: int = 0
    split: str | None = None
    bounds: dict[str, int] | None = None


class Welford:
    def __init__(self, n_features: int):
        self.count = 0
        self.mean = np.zeros((n_features,), dtype=np.float64)
        self.m2 = np.zeros((n_features,), dtype=np.float64)

    def update(self, x: np.ndarray) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        if self.count < 2:
            var = np.ones_like(self.mean, dtype=np.float64)
        else:
            var = self.m2 / (self.count - 1)
        std = np.sqrt(np.maximum(var, 1e-12))
        return self.mean.astype(np.float32), std.astype(np.float32)


def dump_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Preprocess the Mendeley milling-process dataset into this repository's processed numpy format. "
            "The dataset contains labeled multivariate time series from milling experiments with varying tool wear."
        )
    )
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Directory containing filelist.csv and .h5 files.")
    p.add_argument("--out-root", type=Path, default=Path("data_processed"), help="Root directory for processed outputs.")
    p.add_argument("--name", type=str, required=True, help="Name of the processed dataset subdirectory.")
    p.add_argument("--window-length", type=int, default=256, help="Sliding window length in aligned time steps.")
    p.add_argument("--stride", type=int, default=64, help="Sliding window stride in aligned time steps.")
    p.add_argument("--label-mode", choices=["wear_bin", "wear_value", "machine", "tool"], default="wear_bin")
    p.add_argument(
        "--wear-bin-thresholds",
        type=str,
        default="60,90,120",
        help="Comma-separated wear thresholds for wear_bin labeling. Example: 60,90,120 -> 4 classes.",
    )
    p.add_argument(
        "--split-mode",
        choices=["temporal", "file", "leave_one_tool_out", "leave_one_machine_out"],
        default="temporal",
        help=(
            "temporal: split each file along time, like the existing CSV pipeline. "
            "file: assign whole files to train/val/test in a label-stratified way. "
            "leave_one_tool_out / leave_one_machine_out: hold out one tool or one machine as test."
        ),
    )
    p.add_argument("--heldout-tool", type=int, default=None, help="Tool id used as test set when --split-mode leave_one_tool_out.")
    p.add_argument("--heldout-machine", type=int, default=None, help="Machine id used as test set when --split-mode leave_one_machine_out.")
    p.add_argument("--train-ratio", type=float, default=0.7)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument(
        "--sensor-downsample",
        choices=["mean", "interp", "auto"],
        default="auto",
        help="How to align 25 kHz force signals to the machine-rate timeline.",
    )
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--max-files", type=int, default=None, help="Optional limit for smoke tests.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite the output directory if it exists.")
    return p.parse_args()


def parse_thresholds(spec: str) -> list[float]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("wear-bin-thresholds must contain at least one numeric threshold")
    thresholds = [float(p) for p in parts]
    if thresholds != sorted(thresholds):
        raise ValueError("wear-bin-thresholds must be sorted in ascending order")
    return thresholds


def compute_split_bounds(n_rows: int, split_ratios: tuple[float, float, float]) -> dict[str, int]:
    tr, vr, te = split_ratios
    if any(r < 0 for r in split_ratios) or not math.isclose(tr + vr + te, 1.0, abs_tol=1e-6):
        raise ValueError("split ratios must be non-negative and sum to 1")
    train_end = int(n_rows * tr)
    val_end = int(n_rows * (tr + vr))
    return {"train_end": train_end, "val_end": val_end, "test_end": n_rows}


def num_windows(start: int, end: int, window_length: int, stride: int) -> int:
    usable = end - start
    if usable < window_length:
        return 0
    return ((usable - window_length) // stride) + 1


def load_filelist(raw_dir: Path, max_files: int | None) -> list[dict[str, str]]:
    filelist_path = raw_dir / "filelist.csv"
    if not filelist_path.exists():
        raise FileNotFoundError(f"Missing filelist.csv under {raw_dir}")
    with filelist_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if max_files is not None:
        rows = rows[: max_files]
    if not rows:
        raise ValueError("No rows found in filelist.csv")
    return rows


def wear_bin_name(wear: float, thresholds: list[float]) -> str:
    if wear <= thresholds[0]:
        return f"wear_le_{int(thresholds[0])}"
    for lo, hi in zip(thresholds[:-1], thresholds[1:]):
        if lo < wear <= hi:
            return f"wear_{int(lo) + 1}_{int(hi)}"
    return f"wear_gt_{int(thresholds[-1])}"


def build_records(rows: list[dict[str, str]], raw_dir: Path, label_mode: str, thresholds: list[float]) -> tuple[list[MmpFileRecord], dict[str, int], dict[str, str]]:
    raw_entries: list[tuple[dict[str, str], str]] = []
    label_names: set[str] = set()
    for row in rows:
        filename = row["filename"]
        wear = int(row["wear"])
        machine = int(row["machine"])
        tool = int(row["tool"])
        if label_mode == "wear_bin":
            label_name = wear_bin_name(wear, thresholds)
        elif label_mode == "wear_value":
            label_name = f"wear_{wear}"
        elif label_mode == "machine":
            label_name = f"machine_{machine}"
        elif label_mode == "tool":
            label_name = f"tool_{tool}"
        else:  # pragma: no cover
            raise ValueError(f"Unsupported label_mode: {label_mode}")
        raw_entries.append((row, label_name))
        label_names.add(label_name)

    def sort_key(name: str) -> tuple[int, str]:
        if name.startswith("wear_le_"):
            return (0, name)
        if name.startswith("wear_") and name.count("_") >= 2 and not name.startswith("wear_gt_"):
            return (1, name)
        if name.startswith("wear_gt_"):
            return (2, name)
        prefix, _, suffix = name.rpartition("_")
        if suffix.isdigit():
            return (0, f"{prefix}_{int(suffix):04d}")
        return (0, name)

    ordered_labels = sorted(label_names, key=sort_key)
    label_to_id = {name: idx for idx, name in enumerate(ordered_labels)}
    id_to_label = {str(idx): name for name, idx in label_to_id.items()}

    records: list[MmpFileRecord] = []
    for row, label_name in raw_entries:
        filename = row["filename"]
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing H5 file listed in filelist.csv: {path}")
        records.append(
            MmpFileRecord(
                path=path,
                filename=filename,
                machine=int(row["machine"]),
                tool=int(row["tool"]),
                run=int(row["run"]),
                cumulated_tool_contact_time=float(row["cumulated_tool_contact_time"]),
                wear=int(row["wear"]),
                label_name=label_name,
                label_id=label_to_id[label_name],
            )
        )
    return records, label_to_id, id_to_label


def _read_1d(group: h5py.Group, key: str) -> np.ndarray:
    if key not in group:
        raise KeyError(f"Missing dataset {group.name}/{key}")
    arr = np.asarray(group[key]).reshape(-1).astype(np.float32, copy=False)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array for {group.name}/{key}, got shape {arr.shape}")
    return arr


def discover_signal_keys(records: list[MmpFileRecord]) -> tuple[list[str], list[str]]:
    common_machine: set[str] | None = None
    common_sensor: set[str] | None = None

    for rec in records:
        with h5py.File(rec.path, "r") as f:
            machine_keys = set(f["signals_machine"].keys())
            sensor_keys = set(f["signals_sensor"].keys())
        common_machine = machine_keys if common_machine is None else (common_machine & machine_keys)
        common_sensor = sensor_keys if common_sensor is None else (common_sensor & sensor_keys)

    assert common_machine is not None and common_sensor is not None
    machine_signal_keys = [k for k in PREFERRED_MACHINE_SIGNAL_KEYS if k in common_machine]
    sensor_signal_keys = [k for k in PREFERRED_SENSOR_SIGNAL_KEYS if k in common_sensor]

    if not machine_signal_keys:
        raise ValueError("No common machine-rate signals found across the selected MMP files")
    if not sensor_signal_keys:
        raise ValueError("No common sensor-rate force signals found across the selected MMP files")

    dropped_machine = [k for k in PREFERRED_MACHINE_SIGNAL_KEYS if k not in machine_signal_keys]
    dropped_sensor = [k for k in PREFERRED_SENSOR_SIGNAL_KEYS if k not in sensor_signal_keys]
    if dropped_machine or dropped_sensor:
        print(
            f"[warn] Dropping non-common channels. machine={dropped_machine} sensor={dropped_sensor}",
            file=sys.stderr,
        )
    return machine_signal_keys, sensor_signal_keys


def _resample_sensor_signal(
    signal: np.ndarray,
    src_time: np.ndarray,
    tgt_time: np.ndarray,
    mode: str,
) -> np.ndarray:
    if len(signal) == len(tgt_time):
        return signal.astype(np.float32, copy=False)

    use_mean = mode == "mean" or (mode == "auto" and len(signal) % len(tgt_time) == 0)
    if use_mean:
        factor = len(signal) // len(tgt_time)
        if factor > 0 and factor * len(tgt_time) == len(signal):
            return signal.reshape(len(tgt_time), factor).mean(axis=1).astype(np.float32, copy=False)

    if len(src_time) == len(signal) and np.all(np.diff(src_time) > 0) and np.all(np.diff(tgt_time) >= 0):
        return np.interp(tgt_time, src_time, signal).astype(np.float32, copy=False)

    src_idx = np.linspace(0.0, 1.0, num=len(signal), dtype=np.float64)
    tgt_idx = np.linspace(0.0, 1.0, num=len(tgt_time), dtype=np.float64)
    return np.interp(tgt_idx, src_idx, signal).astype(np.float32, copy=False)


def load_aligned_mmp_timeseries(
    h5_path: Path,
    machine_signal_keys: list[str],
    sensor_signal_keys: list[str],
    sensor_downsample: str,
) -> tuple[np.ndarray, list[str]]:
    with h5py.File(h5_path, "r") as f:
        g_machine = f["signals_machine"]
        g_sensor = f["signals_sensor"]

        time_machine = _read_1d(g_machine, "time_machine")
        time_sensor = _read_1d(g_sensor, "time_sensor")

        machine_features = [_read_1d(g_machine, key) for key in machine_signal_keys]
        sensor_features = [
            _resample_sensor_signal(_read_1d(g_sensor, key), time_sensor, time_machine, sensor_downsample)
            for key in sensor_signal_keys
        ]

    lengths = {len(x) for x in machine_features + sensor_features}
    if len(lengths) != 1:
        raise ValueError(f"Aligned feature lengths do not match for {h5_path.name}: {sorted(lengths)}")

    feature_names = machine_signal_keys + sensor_signal_keys
    x = np.stack(machine_features + sensor_features, axis=1).astype(np.float32, copy=False)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x, feature_names


def assign_file_splits(records: list[MmpFileRecord], split_ratios: tuple[float, float, float]) -> None:
    by_label: dict[int, list[MmpFileRecord]] = {}
    for rec in records:
        by_label.setdefault(rec.label_id, []).append(rec)

    for label_records in by_label.values():
        label_records.sort(key=lambda r: (r.machine, r.tool, r.run, r.filename))
        n = len(label_records)
        train_end = int(n * split_ratios[0])
        val_end = int(n * (split_ratios[0] + split_ratios[1]))
        for idx, rec in enumerate(label_records):
            if idx < train_end:
                rec.split = "train"
            elif idx < val_end:
                rec.split = "val"
            else:
                rec.split = "test"


def assign_holdout_splits(
    records: list[MmpFileRecord],
    holdout_attr: str,
    holdout_value: int,
    split_ratios: tuple[float, float, float],
) -> None:
    train_ratio, val_ratio, _ = split_ratios
    remain_ratio = train_ratio + val_ratio
    if remain_ratio <= 0:
        raise ValueError("train_ratio + val_ratio must be > 0 for holdout split modes")
    train_share = train_ratio / remain_ratio

    candidate_records: list[MmpFileRecord] = []
    for rec in records:
        if int(getattr(rec, holdout_attr)) == int(holdout_value):
            rec.split = "test"
        else:
            candidate_records.append(rec)

    if not candidate_records:
        raise ValueError(f"No non-heldout records remain after selecting {holdout_attr}={holdout_value}")

    by_label: dict[int, list[MmpFileRecord]] = {}
    for rec in candidate_records:
        by_label.setdefault(rec.label_id, []).append(rec)

    for label_records in by_label.values():
        label_records.sort(key=lambda r: (r.machine, r.tool, r.run, r.filename))
        n = len(label_records)
        train_end = int(n * train_share)
        for idx, rec in enumerate(label_records):
            rec.split = "train" if idx < train_end else "val"


def iter_window_starts(start: int, end: int, window_length: int, stride: int) -> Iterable[int]:
    last_start = end - window_length
    if last_start < start:
        return
    s = start
    while s <= last_start:
        yield s
        s += stride


def preprocess_mmp_dataset(
    raw_dir: Path,
    out_root: Path,
    name: str,
    window_length: int,
    stride: int,
    label_mode: str,
    wear_bin_thresholds: list[float],
    split_mode: str,
    split_ratios: tuple[float, float, float],
    sensor_downsample: str,
    dtype: str,
    overwrite: bool,
    max_files: int | None,
    heldout_tool: int | None = None,
    heldout_machine: int | None = None,
) -> Path:
    if window_length <= 0 or stride <= 0:
        raise ValueError("window_length and stride must be positive")

    raw_dir = raw_dir.resolve()
    out_dir = (out_root / name).resolve()
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory exists: {out_dir}. Use --overwrite to replace it.")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_filelist(raw_dir, max_files=max_files)
    records, label_to_id, id_to_label = build_records(rows, raw_dir=raw_dir, label_mode=label_mode, thresholds=wear_bin_thresholds)

    heldout_info: dict[str, int] | None = None
    if split_mode == "file":
        assign_file_splits(records, split_ratios)
    elif split_mode == "leave_one_tool_out":
        if heldout_tool is None:
            raise ValueError("--heldout-tool is required when --split-mode leave_one_tool_out")
        assign_holdout_splits(records, holdout_attr="tool", holdout_value=int(heldout_tool), split_ratios=split_ratios)
        heldout_info = {"tool": int(heldout_tool)}
    elif split_mode == "leave_one_machine_out":
        if heldout_machine is None:
            raise ValueError("--heldout-machine is required when --split-mode leave_one_machine_out")
        assign_holdout_splits(records, holdout_attr="machine", holdout_value=int(heldout_machine), split_ratios=split_ratios)
        heldout_info = {"machine": int(heldout_machine)}

    machine_signal_keys, sensor_signal_keys = discover_signal_keys(records)

    feature_names: list[str] | None = None
    stats: Welford | None = None
    samples = {"train": 0, "val": 0, "test": 0}

    for rec in records:
        x, current_feature_names = load_aligned_mmp_timeseries(
            rec.path,
            machine_signal_keys=machine_signal_keys,
            sensor_signal_keys=sensor_signal_keys,
            sensor_downsample=sensor_downsample,
        )
        if feature_names is None:
            feature_names = current_feature_names
            stats = Welford(n_features=x.shape[1])
        elif current_feature_names != feature_names:
            raise ValueError(f"Feature order mismatch in {rec.filename}")

        rec.n_steps = int(x.shape[0])
        if split_mode == "temporal":
            bounds = compute_split_bounds(rec.n_steps, split_ratios)
            rec.bounds = bounds
            train_slice = x[: bounds["train_end"]]
            for row in train_slice:
                stats.update(row.astype(np.float64, copy=False))
            samples["train"] += num_windows(0, bounds["train_end"], window_length, stride)
            samples["val"] += num_windows(bounds["train_end"], bounds["val_end"], window_length, stride)
            samples["test"] += num_windows(bounds["val_end"], bounds["test_end"], window_length, stride)
        else:
            if rec.split is None:
                raise RuntimeError(f"Missing split assignment for {rec.filename}")
            if rec.split == "train":
                for row in x:
                    stats.update(row.astype(np.float64, copy=False))
            samples[rec.split] += num_windows(0, rec.n_steps, window_length, stride)
            if rec.split == "train":
                rec.bounds = {"train_end": rec.n_steps, "val_end": rec.n_steps, "test_end": rec.n_steps}
            elif rec.split == "val":
                rec.bounds = {"train_end": 0, "val_end": rec.n_steps, "test_end": rec.n_steps}
            else:
                rec.bounds = {"train_end": 0, "val_end": 0, "test_end": rec.n_steps}

    if feature_names is None or stats is None:
        raise ValueError("No features were loaded from the MMP dataset")

    mean, std = stats.finalize()
    std = np.where(std == 0, 1.0, std).astype(np.float32)

    if samples["train"] == 0:
        raise ValueError("No training windows produced. Reduce window_length or inspect split settings.")
    if samples["val"] == 0 or samples["test"] == 0:
        print(
            f"[warn] val/test windows are zero (val={samples['val']}, test={samples['test']}); adjust split settings.",
            file=sys.stderr,
        )

    x_dtype = np.float32 if dtype == "float32" else np.float64
    n_features = len(feature_names)

    arrays = {}
    for split in ["train", "val", "test"]:
        arrays[split] = {
            "X": np.lib.format.open_memmap(
                out_dir / f"X_{split}.npy",
                mode="w+",
                dtype=x_dtype,
                shape=(samples[split], n_features, window_length),
            ),
            "y": np.lib.format.open_memmap(out_dir / f"y_{split}.npy", mode="w+", dtype=np.int64, shape=(samples[split],)),
            "file_id": np.lib.format.open_memmap(
                out_dir / f"file_id_{split}.npy", mode="w+", dtype=np.int32, shape=(samples[split],)
            ),
        }

    write_idx = {"train": 0, "val": 0, "test": 0}
    for file_id, rec in enumerate(records):
        x, current_feature_names = load_aligned_mmp_timeseries(
            rec.path,
            machine_signal_keys=machine_signal_keys,
            sensor_signal_keys=sensor_signal_keys,
            sensor_downsample=sensor_downsample,
        )
        if current_feature_names != feature_names:
            raise ValueError(f"Feature order mismatch in second pass for {rec.filename}")
        x = ((x - mean) / std).astype(x_dtype, copy=False)

        if split_mode == "temporal":
            bounds = rec.bounds
            assert bounds is not None
            split_ranges = {
                "train": (0, bounds["train_end"]),
                "val": (bounds["train_end"], bounds["val_end"]),
                "test": (bounds["val_end"], bounds["test_end"]),
            }
            target_splits = ["train", "val", "test"]
        else:
            assert rec.split is not None
            split_ranges = {rec.split: (0, rec.n_steps)}
            target_splits = [rec.split]

        for split in target_splits:
            start, end = split_ranges[split]
            for window_start in iter_window_starts(start, end, window_length, stride):
                wi = write_idx[split]
                arrays[split]["X"][wi] = x[window_start : window_start + window_length].T
                arrays[split]["y"][wi] = rec.label_id
                arrays[split]["file_id"][wi] = file_id
                write_idx[split] += 1

    np.savez(
        out_dir / "scaler.npz",
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        feature_names=np.array(feature_names, dtype=object),
    )

    label_map = {
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "scheme": f"mmp_{label_mode}",
    }
    dump_json(out_dir / "label_map.json", label_map)

    meta = {
        "dataset": "mmp",
        "source": "Multivariate time series data of milling processes with varying tool wear and machine tools",
        "raw_dir": str(raw_dir),
        "raw_files": [rec.filename for rec in records],
        "raw_file_labels": [rec.label_name for rec in records],
        "label_mode": label_mode,
        "wear_bin_thresholds": wear_bin_thresholds if label_mode == "wear_bin" else None,
        "feature_names": feature_names,
        "machine_signal_keys": machine_signal_keys,
        "sensor_signal_keys": sensor_signal_keys,
        "n_features": n_features,
        "window_length": window_length,
        "stride": stride,
        "sensor_downsample": sensor_downsample,
        "split_mode": split_mode,
        "split_ratios": {"train": split_ratios[0], "val": split_ratios[1], "test": split_ratios[2]},
        "heldout": heldout_info,
        "file_metadata": [
            {
                "filename": rec.filename,
                "machine": rec.machine,
                "tool": rec.tool,
                "run": rec.run,
                "cumulated_tool_contact_time": rec.cumulated_tool_contact_time,
                "wear": rec.wear,
                "label_name": rec.label_name,
                "label_id": rec.label_id,
                "n_steps": rec.n_steps,
                "split": rec.split,
            }
            for rec in records
        ],
        "split_bounds_per_file": [rec.bounds for rec in records],
        "samples": {key: int(val) for key, val in samples.items()},
    }
    dump_json(out_dir / "meta.json", meta)
    return out_dir


def main() -> None:
    args = parse_args()
    thresholds = parse_thresholds(args.wear_bin_thresholds)
    out_dir = preprocess_mmp_dataset(
        raw_dir=args.raw_dir,
        out_root=args.out_root,
        name=args.name,
        window_length=args.window_length,
        stride=args.stride,
        label_mode=args.label_mode,
        wear_bin_thresholds=thresholds,
        split_mode=args.split_mode,
        split_ratios=(args.train_ratio, args.val_ratio, args.test_ratio),
        sensor_downsample=args.sensor_downsample,
        dtype=args.dtype,
        overwrite=args.overwrite,
        max_files=args.max_files,
        heldout_tool=args.heldout_tool,
        heldout_machine=args.heldout_machine,
    )
    print(out_dir)


if __name__ == "__main__":
    main()
