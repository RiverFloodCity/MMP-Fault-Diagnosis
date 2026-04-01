from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from scripts._common import add_repo_root_to_syspath  # noqa: E402

add_repo_root_to_syspath()

from src.fdd.train import train_main  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a model on a processed fault-diagnosis dataset.")
    p.add_argument("--data-dir", type=Path, required=True, help="Processed dataset directory (data_processed/<name>).")
    p.add_argument("--model", type=str, default="cnn1d", help="Model name (e.g. cnn1d, transformer).")
    p.add_argument("--epochs", type=int, default=30, help="Epoch upper bound. If --max-steps > 0, this is only a hard cap.")
    p.add_argument("--max-steps", type=int, default=0, help="If >0, stop training after this many optimizer steps.")
    p.add_argument("--min-steps", type=int, default=0, help="Minimum optimizer steps before early stopping can trigger.")
    p.add_argument(
        "--eval-every-steps",
        type=int,
        default=0,
        help="If >0, run validation every N optimizer steps. Otherwise validate once per epoch.",
    )
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument(
        "--val-batch-size",
        type=int,
        default=0,
        help="Validation batch size. If <=0, reuse --batch-size.",
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw"])
    p.add_argument(
        "--fused-optimizer",
        type=str,
        default="auto",
        choices=["auto", "true", "false"],
        help="Use fused Adam/AdamW on CUDA when available.",
    )
    p.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda'.")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument(
        "--persistent-workers",
        type=str,
        default="auto",
        choices=["auto", "true", "false"],
        help="Keep DataLoader workers alive between epochs when num_workers > 0.",
    )
    p.add_argument(
        "--prefetch-factor",
        type=int,
        default=2,
        help="DataLoader prefetch factor per worker. Only used when num_workers > 0.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", type=str, default=None, help="Optional run name; otherwise auto-generated.")
    p.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints"))
    p.add_argument("--save-every", type=int, default=0, help="If >0, save checkpoint every N epochs.")
    p.add_argument(
        "--model-kwargs",
        type=str,
        default=None,
        help="Optional JSON dict (or path to .json) passed to the model builder, e.g. '{\"d_model\":256}'.",
    )
    p.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="Early stopping patience in validation checks (0 disables).",
    )
    p.add_argument(
        "--early-stop-metric",
        type=str,
        default="val/acc",
        choices=["val/acc", "val/loss"],
        help="Metric to monitor for early stopping.",
    )
    p.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=0.0,
        help="Minimum improvement threshold for early stopping.",
    )
    p.add_argument(
        "--amp",
        type=str,
        default="none",
        choices=["none", "fp16", "bf16", "auto"],
        help="Mixed precision mode. 'auto' picks bf16 on supported CUDA GPUs, otherwise fp16.",
    )
    p.add_argument("--compile", action="store_true", help="Enable torch.compile when available.")
    p.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        choices=["default", "reduce-overhead", "max-autotune"],
        help="torch.compile mode.",
    )
    p.add_argument("--use-wandb", action="store_true")
    p.add_argument("--wandb-project", type=str, default="fcu-fdd")
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--wandb-mode", type=str, default=None, help="e.g. offline/online/disabled")
    p.add_argument("--log-hw", action="store_true", help="Log GPU utilization/temperature/fan via nvidia-smi.")
    p.add_argument("--log-hw-interval", type=int, default=30, help="Hardware logging interval in seconds.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.model_kwargs:
        s = str(args.model_kwargs).strip()
        if s.startswith("{"):
            args.model_kwargs = json.loads(s)
        else:
            try:
                p = Path(s)
                if p.exists() and p.is_file():
                    args.model_kwargs = json.loads(p.read_text(encoding="utf-8"))
                else:
                    args.model_kwargs = json.loads(s)
            except OSError:
                args.model_kwargs = json.loads(s)
        if not isinstance(args.model_kwargs, dict):
            raise ValueError("--model-kwargs must be a JSON object")
    train_main(args)


if __name__ == "__main__":
    main()
