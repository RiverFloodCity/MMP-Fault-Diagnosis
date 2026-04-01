from __future__ import annotations

import inspect
import json
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.fdd.data import load_processed_dataset, load_split_arrays, make_torch_dataloader
from src.fdd.models import build_model, list_models  # noqa: F401
from src.fdd.utils import apply_wandb_env, dump_json, get_git_hash, now_compact, query_nvidia_smi, resolve_device, set_seed


_HYBRID_GRAPH_MODELS = {"temporal_frequency_gcn_hybrid", "tfgcn_hybrid"}


def _normalize_model_path(value: Any) -> str:
    return str(Path(value).expanduser().resolve())


def _prepare_model_kwargs(model_name: str, model_kwargs: dict[str, Any], ds: Any) -> dict[str, Any]:
    model_kwargs = {k: v for k, v in model_kwargs.items() if k not in {"n_channels", "n_classes"}}
    for key in ("ttl_path", "feature_names_path"):
        if model_kwargs.get(key) is not None:
            model_kwargs[key] = _normalize_model_path(model_kwargs[key])
    if model_name in _HYBRID_GRAPH_MODELS and "feature_names" not in model_kwargs and "feature_names_path" not in model_kwargs:
        model_kwargs = {**model_kwargs, "feature_names": list(ds.feature_names)}
    return model_kwargs


def _extra_regularization_loss(raw_model: Any):
    for fn_name in ("regularization_loss", "graph_regularization_loss", "bayesian_regularization_loss"):
        reg_fn = getattr(raw_model, fn_name, None)
        if callable(reg_fn):
            value = reg_fn()
            if value is not None:
                return value
    return None


def _update_training_progress(raw_model: Any, global_step: int, max_steps: int) -> None:
    progress_fn = getattr(raw_model, "set_training_progress", None)
    if callable(progress_fn):
        progress_fn(global_step=int(global_step), total_steps=int(max_steps))


@dataclass(frozen=True)
class TrainConfig:
    model: str
    epochs: int
    max_steps: int
    min_steps: int
    eval_every_steps: int
    batch_size: int
    val_batch_size: int
    lr: float
    weight_decay: float
    optimizer: str
    fused_optimizer: str
    device: str
    num_workers: int
    persistent_workers: str
    prefetch_factor: int
    seed: int
    early_stop_patience: int
    early_stop_metric: str
    early_stop_min_delta: float
    amp: str
    compile: bool
    compile_mode: str


def _compute_class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y.astype(np.int64), minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (n_classes * counts)
    return weights.astype(np.float32)


def _extract_logits(model_output: Any):
    if isinstance(model_output, dict):
        if "type_logits" in model_output:
            return model_output["type_logits"]
        if "logits" in model_output:
            return model_output["logits"]
        raise KeyError("Model output dict must contain 'type_logits' or 'logits'.")
    return model_output


def _resolve_bool_setting(value: str, *, default: bool) -> bool:
    value = str(value).lower()
    if value == "auto":
        return default
    if value == "true":
        return True
    if value == "false":
        return False
    raise ValueError(f"Unsupported boolean setting: {value}")


def _resolve_amp_mode(torch_mod: Any, device: str, requested: str) -> tuple[str, Any | None, bool]:
    requested = str(requested).lower()
    if device != "cuda" or requested == "none":
        return "none", None, False
    if requested == "auto":
        requested = "bf16" if torch_mod.cuda.is_bf16_supported() else "fp16"
    if requested == "bf16":
        if not torch_mod.cuda.is_bf16_supported():
            raise RuntimeError("--amp bf16 requested but CUDA device does not report bf16 support.")
        return "bf16", torch_mod.bfloat16, False
    if requested == "fp16":
        return "fp16", torch_mod.float16, True
    raise ValueError(f"Unknown AMP mode: {requested}")


def _build_optimizer(torch_mod: Any, args: Any, params: Any, device: str):
    opt_name = str(getattr(args, "optimizer", "adam")).lower()
    opt_cls = torch_mod.optim.Adam if opt_name == "adam" else torch_mod.optim.AdamW
    kwargs = {"lr": float(args.lr), "weight_decay": float(args.weight_decay)}

    fused_setting = str(getattr(args, "fused_optimizer", "auto")).lower()
    if fused_setting not in {"auto", "true", "false"}:
        raise ValueError("--fused-optimizer must be one of auto/true/false")
    wants_fused = device == "cuda" and fused_setting in {"auto", "true"}
    supports_fused = "fused" in inspect.signature(opt_cls).parameters
    if wants_fused and supports_fused:
        kwargs["fused"] = True
    elif fused_setting == "true":
        print(f"[warn] fused optimizer requested for {opt_name}, but it is unavailable; falling back to unfused.")

    return opt_cls(params, **kwargs)


def train_main(args: Any) -> None:
    try:
        import torch
        import torch.nn as nn
    except Exception as e:  # pragma: no cover
        raise RuntimeError("PyTorch is required. Install torch first.") from e

    set_seed(int(args.seed))
    device = resolve_device(str(args.device))

    data_dir = Path(args.data_dir).resolve()
    ds = load_processed_dataset(data_dir)

    train_batch_size = int(args.batch_size)
    val_batch_size = int(getattr(args, "val_batch_size", 0))
    if val_batch_size <= 0:
        val_batch_size = train_batch_size

    num_workers = int(args.num_workers)
    prefetch_factor = int(getattr(args, "prefetch_factor", 2))
    if prefetch_factor <= 0:
        raise ValueError("--prefetch-factor must be > 0")
    persistent_workers = _resolve_bool_setting(
        getattr(args, "persistent_workers", "auto"),
        default=num_workers > 0,
    )

    train_dl, n_channels, n_classes = make_torch_dataloader(
        data_dir,
        "train",
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )
    val_dl, _, _ = make_torch_dataloader(
        data_dir,
        "val",
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )

    model_name = str(args.model)
    if model_name not in list_models():
        raise KeyError(f"Unknown model '{model_name}'. Available: {list_models()}")
    model_kwargs = getattr(args, "model_kwargs", None) or {}
    if not isinstance(model_kwargs, dict):
        raise ValueError("--model-kwargs must be a dict (parsed from JSON)")
    model_kwargs = _prepare_model_kwargs(model_name=model_name, model_kwargs=model_kwargs, ds=ds)

    raw_model = build_model(model_name, n_channels=n_channels, n_classes=n_classes, **model_kwargs).to(device)

    amp_mode, amp_dtype, use_grad_scaler = _resolve_amp_mode(torch, device, getattr(args, "amp", "none"))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(use_grad_scaler))

    model = raw_model
    compiled = False
    if bool(getattr(args, "compile", False)):
        if hasattr(torch, "compile"):
            try:
                model = torch.compile(raw_model, mode=str(getattr(args, "compile_mode", "default")))
                compiled = True
            except Exception as e:
                print(f"[warn] torch.compile unavailable ({type(e).__name__}: {e}); continuing without compile.")
                model = raw_model
        else:  # pragma: no cover
            print("[warn] torch.compile is not available in this PyTorch build; continuing without compile.")

    X_train, y_train, _ = load_split_arrays(data_dir, "train", mmap_mode="r")
    class_weights = _compute_class_weights(np.asarray(y_train), n_classes=n_classes)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights).to(device))
    optim = _build_optimizer(torch, args, raw_model.parameters(), device=device)

    repo_root = Path(__file__).resolve().parents[2]
    run_name = args.run_name or f"{now_compact()}_{model_name}"
    git_hash = get_git_hash(repo_root) or "nogit"
    run_id = f"{run_name}_{git_hash}"
    ckpt_dir = Path(args.checkpoint_root).resolve() / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_log_dir = repo_root / "train_logs" / model_name
    train_log_dir.mkdir(parents=True, exist_ok=True)
    train_log_path = train_log_dir / f"{run_id}.json"

    max_steps = int(getattr(args, "max_steps", 0))
    min_steps = int(getattr(args, "min_steps", 0))
    eval_every_steps = int(getattr(args, "eval_every_steps", 0))
    early_patience = int(getattr(args, "early_stop_patience", 0))
    early_metric = str(getattr(args, "early_stop_metric", "val/acc"))
    early_min_delta = float(getattr(args, "early_stop_min_delta", 0.0))
    save_every = int(args.save_every)
    if max_steps < 0:
        raise ValueError("--max-steps must be >= 0")
    if min_steps < 0:
        raise ValueError("--min-steps must be >= 0")
    if eval_every_steps < 0:
        raise ValueError("--eval-every-steps must be >= 0")
    if early_patience < 0:
        raise ValueError("--early-stop-patience must be >= 0")
    if early_metric not in {"val/acc", "val/loss"}:
        raise ValueError("--early-stop-metric must be val/acc or val/loss")
    if save_every < 0:
        raise ValueError("--save-every must be >= 0")

    cfg = TrainConfig(
        model=model_name,
        epochs=int(args.epochs),
        max_steps=max_steps,
        min_steps=min_steps,
        eval_every_steps=eval_every_steps,
        batch_size=train_batch_size,
        val_batch_size=val_batch_size,
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        optimizer=str(getattr(args, "optimizer", "adam")),
        fused_optimizer=str(getattr(args, "fused_optimizer", "auto")),
        device=device,
        num_workers=num_workers,
        persistent_workers=str(getattr(args, "persistent_workers", "auto")),
        prefetch_factor=prefetch_factor,
        seed=int(args.seed),
        early_stop_patience=early_patience,
        early_stop_metric=early_metric,
        early_stop_min_delta=early_min_delta,
        amp=amp_mode,
        compile=compiled,
        compile_mode=str(getattr(args, "compile_mode", "default")),
    )
    dump_json(ckpt_dir / "config.json", asdict(cfg))
    dump_json(ckpt_dir / "data_ref.json", {"data_dir": str(data_dir)})

    use_wandb = bool(args.use_wandb)
    wandb = None
    if use_wandb:
        apply_wandb_env(getattr(args, "wandb_mode", None))
        try:
            import wandb as _wandb

            wandb = _wandb
            wandb.init(
                project=str(args.wandb_project),
                entity=getattr(args, "wandb_entity", None),
                name=run_name,
                config={**asdict(cfg), "data_dir": str(data_dir), "labels": ds.label_map["id_to_label"]},
            )
        except Exception as e:
            print(f"[warn] wandb unavailable ({type(e).__name__}: {e}); continuing without wandb.")
            wandb = None

    best_val_acc = -1.0
    best_ckpt_metric: float | None = None
    best_metric_val: float | None = None
    best_metric_epoch: int | None = None
    best_metric_step: int | None = None
    train_metrics_history: list[dict[str, Any]] = []
    no_improve_evals = 0
    global_step = 0
    last_eval_step = 0
    last_epoch = 0
    interval_loss_sum = 0.0
    interval_correct = 0
    interval_total = 0
    log_hw = bool(getattr(args, "log_hw", False))
    log_hw_interval = int(getattr(args, "log_hw_interval", 30))
    last_hw_ts = 0.0

    def autocast_ctx():
        if amp_dtype is None or device != "cuda":
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=amp_dtype)

    def monitored_value(val_loss: float, val_acc: float) -> float:
        return val_acc if early_metric == "val/acc" else val_loss

    def ckpt_improved(current: float, best: float | None) -> bool:
        if best is None:
            return True
        if early_metric == "val/acc":
            return current > best
        return current < best

    def patience_improved(current: float, best: float | None) -> bool:
        if best is None:
            return True
        if early_metric == "val/acc":
            return current > (best + early_min_delta)
        return current < (best - early_min_delta)

    def checkpoint_payload(epoch: int, step: int) -> dict[str, Any]:
        return {
            "model_name": model_name,
            "model_kwargs": {"n_channels": n_channels, "n_classes": n_classes, **model_kwargs},
            "state_dict": raw_model.state_dict(),
            "label_map": ds.label_map,
            "meta": ds.meta,
            "epoch": epoch,
            "global_step": step,
        }

    def write_train_log(status: str) -> None:
        dump_json(
            train_log_path,
            {
                "run_id": run_id,
                "run_name": run_name,
                "status": status,
                "model": model_name,
                "data_dir": str(data_dir),
                "checkpoint_dir": str(ckpt_dir),
                "config": asdict(cfg),
                "model_kwargs": model_kwargs,
                "history": train_metrics_history,
                "best_val_acc": float(best_val_acc) if best_val_acc >= 0 else None,
                "best_metric_val": best_metric_val,
                "best_metric_epoch": best_metric_epoch,
                "best_metric_step": best_metric_step,
            },
        )

    def run_validation(epoch: int, step: int) -> bool:
        nonlocal best_val_acc, best_ckpt_metric, best_metric_val, best_metric_epoch, best_metric_step
        nonlocal no_improve_evals, last_eval_step, interval_loss_sum, interval_correct, interval_total

        if interval_total <= 0:
            return False

        train_loss = interval_loss_sum / max(interval_total, 1)
        train_acc = interval_correct / max(interval_total, 1)

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with autocast_ctx():
                    logits = _extract_logits(model(xb))
                    loss = criterion(logits, yb)
                    reg_loss = _extra_regularization_loss(raw_model)
                    if reg_loss is not None:
                        loss = loss + reg_loss
                val_loss_sum += float(loss.item()) * int(xb.size(0))
                preds = logits.argmax(dim=1)
                val_correct += int((preds == yb).sum().item())
                val_total += int(xb.size(0))

        val_loss = val_loss_sum / max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)
        if val_acc > best_val_acc:
            best_val_acc = val_acc

        metrics = {
            "epoch": epoch,
            "step": step,
            "train/loss": train_loss,
            "train/acc": train_acc,
            "val/loss": val_loss,
            "val/acc": val_acc,
        }
        print(json.dumps(metrics, ensure_ascii=False))
        train_metrics_history.append(dict(metrics))
        if wandb is not None:
            wandb.log(metrics)

        payload = checkpoint_payload(epoch, step)
        torch.save(payload, ckpt_dir / "last.pt")

        monitored = monitored_value(val_loss=val_loss, val_acc=val_acc)
        if ckpt_improved(monitored, best_ckpt_metric):
            best_ckpt_metric = float(monitored)
            torch.save(payload, ckpt_dir / "best.pt")

        if patience_improved(monitored, best_metric_val):
            best_metric_val = float(monitored)
            best_metric_epoch = epoch
            best_metric_step = step
            no_improve_evals = 0
        else:
            no_improve_evals += 1

        write_train_log(status="running")
        last_eval_step = step
        interval_loss_sum = 0.0
        interval_correct = 0
        interval_total = 0
        model.train()

        if early_patience > 0 and step >= max(min_steps, 1) and no_improve_evals >= early_patience:
            msg = {
                "early_stop": True,
                "early_stop_metric": early_metric,
                "best_metric_val": best_metric_val,
                "best_metric_epoch": best_metric_epoch,
                "best_metric_step": best_metric_step,
                "stopped_epoch": epoch,
                "stopped_step": step,
            }
            print(json.dumps(msg, ensure_ascii=False))
            write_train_log(status="early_stopped")
            if wandb is not None:
                wandb.log(msg)
            return True
        return False

    stop_training = False
    model.train()
    for epoch in range(1, int(args.epochs) + 1):
        last_epoch = epoch
        for xb, yb in train_dl:
            if max_steps > 0 and global_step >= max_steps:
                break

            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optim.zero_grad(set_to_none=True)
            _update_training_progress(raw_model, global_step=global_step, max_steps=max_steps)
            with autocast_ctx():
                logits = _extract_logits(model(xb))
                loss = criterion(logits, yb)
                reg_loss = _extra_regularization_loss(raw_model)
                if reg_loss is not None:
                    loss = loss + reg_loss
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                optim.step()

            global_step += 1
            interval_loss_sum += float(loss.item()) * int(xb.size(0))
            preds = logits.argmax(dim=1)
            interval_correct += int((preds == yb).sum().item())
            interval_total += int(xb.size(0))

            if wandb is not None and log_hw:
                now = time.time()
                if now - last_hw_ts >= log_hw_interval:
                    hw = query_nvidia_smi()
                    if hw:
                        hw.update({"step": global_step, "epoch": epoch})
                        wandb.log(hw)
                    last_hw_ts = now

            if eval_every_steps > 0 and global_step % eval_every_steps == 0:
                stop_training = run_validation(epoch=epoch, step=global_step)
                if stop_training:
                    break

        if save_every > 0 and epoch % save_every == 0 and global_step > 0:
            torch.save(checkpoint_payload(epoch, global_step), ckpt_dir / f"epoch_{epoch:03d}.pt")

        if stop_training:
            break
        if eval_every_steps <= 0 and interval_total > 0:
            stop_training = run_validation(epoch=epoch, step=global_step)
            if stop_training:
                break
        if max_steps > 0 and global_step >= max_steps:
            break

    if interval_total > 0 and last_eval_step != global_step:
        run_validation(epoch=max(last_epoch, 1), step=global_step)

    final_result = {
        "best_val_acc": float(best_val_acc) if best_val_acc >= 0 else None,
        "early_stop_metric": early_metric,
        "best_metric_val": best_metric_val,
        "best_metric_epoch": best_metric_epoch,
        "best_metric_step": best_metric_step,
        "stopped_epoch": last_epoch if stop_training else None,
        "stopped_step": global_step if stop_training else None,
        "max_steps": max_steps,
        "eval_every_steps": eval_every_steps,
        "amp": amp_mode,
        "compiled": compiled,
    }
    dump_json(ckpt_dir / "result.json", final_result)
    write_train_log(status="early_stopped" if stop_training else "completed")
    if wandb is not None:
        wandb.finish()
