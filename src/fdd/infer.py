from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.fdd.data import load_processed_dataset, load_split_arrays
from src.fdd.models import build_model
from src.fdd.utils import dump_json, now_compact, resolve_device


_HYBRID_GRAPH_MODELS = {"temporal_frequency_gcn_hybrid", "tfgcn_hybrid"}


def _normalize_model_path(value: Any) -> str:
    return str(Path(value).expanduser().resolve())


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true.astype(np.int64), y_pred.astype(np.int64)):
        cm[t, p] += 1
    return cm


def _normalize_cm(cm: np.ndarray, mode: str) -> np.ndarray:
    cm = cm.astype(np.float64)
    if mode == "none":
        return cm
    if mode == "true":
        denom = cm.sum(axis=1, keepdims=True)
    elif mode == "pred":
        denom = cm.sum(axis=0, keepdims=True)
    elif mode == "all":
        denom = cm.sum()
    else:
        raise ValueError(mode)
    denom = np.where(denom == 0, 1.0, denom)
    return cm / denom


def _plot_confmat(cm: np.ndarray, labels: list[str], out_path: Path, normalize: str) -> None:
    import matplotlib.pyplot as plt

    cm_show = _normalize_cm(cm, normalize)
    fig_w = max(8.0, 0.35 * len(labels))
    fig_h = max(6.0, 0.35 * len(labels))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(cm_show, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    title = "Confusion Matrix" + (f" (normalize={normalize})" if normalize != "none" else "")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _case_level_metrics(
    y_true: np.ndarray, probs: np.ndarray, file_id: np.ndarray, n_files: int
) -> dict[str, Any]:
    # Aggregate window probabilities per file and take argmax.
    n_classes = probs.shape[1]
    sum_probs = np.zeros((n_files, n_classes), dtype=np.float64)
    counts = np.zeros((n_files,), dtype=np.int64)
    for fid, pr in zip(file_id.astype(np.int64), probs.astype(np.float64)):
        sum_probs[fid] += pr
        counts[fid] += 1
    counts = np.where(counts == 0, 1, counts)
    avg_probs = sum_probs / counts[:, None]
    y_pred_file = avg_probs.argmax(axis=1)

    # y_true is per-window; derive per-file true label by majority vote.
    true_counts = np.zeros((n_files, n_classes), dtype=np.int64)
    for fid, t in zip(file_id.astype(np.int64), y_true.astype(np.int64)):
        true_counts[fid, t] += 1
    y_true_file = true_counts.argmax(axis=1)

    acc = float((y_true_file == y_pred_file).mean())
    return {"case_acc": acc, "y_true_file": y_true_file.tolist(), "y_pred_file": y_pred_file.tolist()}


def _extract_logits(model_output: Any):
    if isinstance(model_output, dict):
        if "type_logits" in model_output:
            return model_output["type_logits"]
        if "logits" in model_output:
            return model_output["logits"]
        raise KeyError("Model output dict must contain 'type_logits' or 'logits'.")
    return model_output


def infer_main(args: Any) -> None:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:  # pragma: no cover
        raise RuntimeError("PyTorch is required for inference. Install torch first.") from e

    data_dir = Path(args.data_dir).resolve()
    ckpt_path = Path(args.checkpoint).resolve()
    split = str(args.split)
    device = resolve_device(str(args.device))

    ds = load_processed_dataset(data_dir)
    X, y, fid = load_split_arrays(data_dir, split, mmap_mode="r")
    n_samples, n_channels, _ = X.shape
    n_classes = int(np.max(y)) + 1 if len(y) else 0
    y_true = np.asarray(y).astype(np.int64)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model_name = ckpt["model_name"]
    model_kwargs = ckpt.get("model_kwargs", {"n_channels": n_channels, "n_classes": n_classes})
    for key in ("ttl_path", "feature_names_path"):
        if model_kwargs.get(key) is not None:
            model_kwargs[key] = _normalize_model_path(model_kwargs[key])
    if model_name in _HYBRID_GRAPH_MODELS and "feature_names" not in model_kwargs and "feature_names_path" not in model_kwargs:
        model_kwargs = {**model_kwargs, "feature_names": list(ds.feature_names)}
    model = build_model(model_name, **model_kwargs).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    batch_size = int(getattr(args, "batch_size", 512))
    probs_list: list[np.ndarray] = []
    pred_list: list[np.ndarray] = []
    loss_sum = 0.0
    loss_weighted_sum = 0.0

    # Optional: compute weighted CE using class weights from the train split.
    class_weights_t = None
    try:
        _, y_train, _ = load_split_arrays(data_dir, "train", mmap_mode="r")
        n_classes_train = int(np.max(y_train)) + 1 if len(y_train) else 0
        if n_classes_train == n_classes and n_classes > 0:
            counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=n_classes).astype(np.float64)
            counts = np.maximum(counts, 1.0)
            weights = counts.sum() / (n_classes * counts)
            class_weights_t = torch.from_numpy(weights.astype(np.float32)).to(device)
    except Exception:
        class_weights_t = None

    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            x_np = np.asarray(X[i : i + batch_size])
            if not x_np.flags.writeable:
                x_np = np.array(x_np, copy=True)
            xb = torch.from_numpy(x_np).to(device, dtype=torch.float32)
            logits = _extract_logits(model(xb))
            pr = torch.softmax(logits, dim=1).cpu().numpy()
            probs_list.append(pr)
            pred_list.append(pr.argmax(axis=1))
            yb = torch.from_numpy(np.asarray(y_true[i : i + batch_size], dtype=np.int64)).to(device)
            loss_sum += float(F.cross_entropy(logits, yb, reduction="sum").item())
            if class_weights_t is not None:
                loss_weighted_sum += float(F.cross_entropy(logits, yb, weight=class_weights_t, reduction="sum").item())

    probs = np.concatenate(probs_list, axis=0)
    y_pred = np.concatenate(pred_list, axis=0)

    acc = float((y_pred == y_true).mean())
    loss_ce = float(loss_sum / max(n_samples, 1))
    loss_ce_weighted = float(loss_weighted_sum / max(n_samples, 1)) if class_weights_t is not None else None
    cm = _confusion_matrix(y_true, y_pred, n_classes=n_classes)

    id_to_label = ds.label_map["id_to_label"]
    labels = [id_to_label[str(i)] for i in range(n_classes)]
    out_root = Path(args.out_dir).resolve()
    out_dir = out_root / f"infer_{now_compact()}_{ckpt_path.stem}_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "confusion_matrix.npy", cm)
    np.savez(out_dir / "predictions.npz", y_true=y_true, y_pred=y_pred, probs=probs, file_id=np.asarray(fid))

    result: dict[str, Any] = {
        "split": split,
        "acc_window": acc,
        "loss_ce": loss_ce,
        "loss_ce_weighted_train": loss_ce_weighted,
        "n_samples": int(n_samples),
    }
    if bool(getattr(args, "case_aggregate", False)):
        n_files = len(ds.meta.get("raw_files", []))
        result.update(_case_level_metrics(y_true=y_true, probs=probs, file_id=np.asarray(fid), n_files=n_files))

    dump_json(out_dir / "metrics.json", result)
    print(json.dumps(result, ensure_ascii=False))

    if bool(getattr(args, "confmat", False)):
        _plot_confmat(cm, labels=labels, out_path=out_dir / "confusion_matrix.png", normalize=str(args.normalize))
