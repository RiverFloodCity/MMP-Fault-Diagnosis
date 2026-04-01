from __future__ import annotations

import argparse
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from scripts._common import add_repo_root_to_syspath  # noqa: E402

add_repo_root_to_syspath()

from src.fdd.infer import infer_main  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run inference and optionally draw confusion matrix.")
    p.add_argument("--data-dir", type=Path, required=True, help="Processed dataset directory.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to a saved checkpoint (.pt).")
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--out-dir", type=Path, default=Path("logs"), help="Output directory root.")
    p.add_argument("--confmat", action="store_true", help="Save confusion matrix plot.")
    p.add_argument("--normalize", type=str, default="none", choices=["none", "true", "pred", "all"])
    p.add_argument("--case-aggregate", action="store_true", help="Also compute case-level (file-level) metrics.")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    infer_main(args)


if __name__ == "__main__":
    main()
