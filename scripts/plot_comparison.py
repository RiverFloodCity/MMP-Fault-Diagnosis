"""Plot training curves from train_logs for one or more models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRIC_KEY = {
    ("val", "acc"): "val/acc",
    ("val", "loss"): "val/loss",
    ("train", "acc"): "train/acc",
    ("train", "loss"): "train/loss",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot training curves from train_logs JSON files.")
    p.add_argument("--models", nargs="+", required=True, help="One or more model names under train_logs/.")
    p.add_argument("--metric", choices=["acc", "loss"], default="acc", help="Metric to plot.")
    p.add_argument("--split", choices=["val", "train"], default="val", help="Split to plot.")
    p.add_argument("--logs-root", type=Path, default=Path("train_logs"), help="Root directory containing per-model JSON logs.")
    p.add_argument("--out-dir", type=Path, default=Path("logs/figures"), help="Directory for output figures.")
    p.add_argument("--max-runs", type=int, default=0, help="If >0, only use the most recent N runs per model.")
    p.add_argument("--hide-runs", action="store_true", help="Hide individual run curves and only show mean/std.")
    return p.parse_args()


def _load_history(json_path: Path, metric_key: str) -> tuple[list[float], list[float], str] | None:
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[warn] Failed to read {json_path}: {type(exc).__name__}: {exc}")
        return None

    history = data.get("history") or []
    xs: list[float] = []
    ys: list[float] = []
    for item in history:
        if metric_key not in item:
            continue
        x = item.get("epoch", len(xs) + 1)
        y = item.get(metric_key)
        if x is None or y is None:
            continue
        xs.append(float(x))
        ys.append(float(y))

    if not xs:
        print(f"[warn] No metric '{metric_key}' found in {json_path}")
        return None
    return xs, ys, data.get("run_name") or json_path.stem


def _pad_last(seqs: list[list[float]]) -> np.ndarray:
    max_len = max(len(s) for s in seqs)
    arr = np.zeros((len(seqs), max_len), dtype=np.float64)
    for i, seq in enumerate(seqs):
        arr[i, : len(seq)] = seq
        arr[i, len(seq) :] = seq[-1]
    return arr


def _format_label(model: str) -> str:
    return model.replace("_", " ")


def main() -> None:
    args = parse_args()
    metric_key = METRIC_KEY[(str(args.split), str(args.metric))]
    logs_root = Path(args.logs_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_runs: dict[str, list[tuple[list[float], list[float], str, Path]]] = {}
    for model in args.models:
        model_dir = logs_root / model
        if not model_dir.exists() or not model_dir.is_dir():
            print(f"[warn] Missing model log directory: {model_dir}")
            continue
        files = sorted(model_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if int(args.max_runs) > 0:
            files = files[: int(args.max_runs)]
        runs = []
        for path in files:
            loaded = _load_history(path, metric_key)
            if loaded is None:
                continue
            xs, ys, run_name = loaded
            runs.append((xs, ys, run_name, path))
        if runs:
            model_runs[model] = list(reversed(runs))
            print(f"[info] Loaded {len(runs)} run(s) for {model}")
        else:
            print(f"[warn] No usable runs found for {model}")

    if not model_runs:
        raise SystemExit("No usable model logs were found.")

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(model_runs)))

    summary_lines: list[str] = []
    for color, (model, runs) in zip(colors, model_runs.items()):
        x_ref = max(runs, key=lambda item: len(item[0]))[0]
        y_matrix = _pad_last([ys for _, ys, _, _ in runs])
        mean_y = np.mean(y_matrix, axis=0)
        std_y = np.std(y_matrix, axis=0)
        plot_x = np.asarray(x_ref[: mean_y.shape[0]], dtype=np.float64)
        if len(plot_x) < mean_y.shape[0]:
            pad = np.arange(len(plot_x) + 1, mean_y.shape[0] + 1, dtype=np.float64)
            plot_x = np.concatenate([plot_x, pad], axis=0)

        if not args.hide_runs:
            for xs, ys, run_name, _ in runs:
                ax.plot(xs, ys, color=color, alpha=0.25, linewidth=1.0)

        ax.plot(plot_x, mean_y, color=color, linewidth=2.5, label=f"{_format_label(model)} (mean)")
        ax.fill_between(plot_x, mean_y - std_y, mean_y + std_y, color=color, alpha=0.15)

        best_vals = [max(ys) if args.metric == "acc" else min(ys) for _, ys, _, _ in runs]
        mean_best = float(np.mean(best_vals))
        std_best = float(np.std(best_vals))
        summary_lines.append(
            f"{model}: runs={len(runs)} best_{args.split}_{args.metric}_mean={mean_best:.4f} std={std_best:.4f}"
        )

    pretty_metric = f"{args.split.capitalize()} {'Accuracy' if args.metric == 'acc' else 'Loss'}"
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel(pretty_metric, fontsize=12)
    ax.set_title(f"{pretty_metric} Comparison", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=10)
    plt.tight_layout()

    safe_models = "_".join(model_runs.keys())
    out_path = out_dir / f"{safe_models}_{args.split}_{args.metric}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[info] Saved figure: {out_path}")
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for line in summary_lines:
        print(line)


if __name__ == "__main__":
    main()
