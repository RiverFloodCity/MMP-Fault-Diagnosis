from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from scripts._common import add_repo_root_to_syspath  # noqa: E402

add_repo_root_to_syspath()

from src.fdd.utils import dump_json, load_json  # noqa: E402


_SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create a few-shot processed dataset by shrinking only the train split.")
    p.add_argument("--src-dir", type=Path, required=True, help="Source processed dataset directory.")
    p.add_argument("--out-root", type=Path, default=Path("data_processed"))
    p.add_argument("--name", type=str, required=True, help="Output dataset directory name.")
    p.add_argument("--k-per-class", type=int, required=True, help="Number of train windows to keep per class.")
    p.add_argument(
        "--selection",
        type=str,
        default="uniform",
        choices=["uniform", "random"],
        help="How to choose the kept train windows within each class.",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed used when --selection random.")
    p.add_argument("--chunk-size", type=int, default=4096, help="Rows per chunk when copying arrays.")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src)
    except Exception:
        shutil.copy2(src, dst)


def _uniform_positions(n_items: int, k_keep: int) -> np.ndarray:
    if k_keep >= n_items:
        return np.arange(n_items, dtype=np.int64)
    pos = np.floor(np.linspace(0, n_items, num=k_keep, endpoint=False)).astype(np.int64)
    pos = np.clip(pos, 0, n_items - 1)
    return np.unique(pos)


def _select_rows_per_class(y_train: np.ndarray, k_per_class: int, selection: str, seed: int) -> np.ndarray:
    y_train = np.asarray(y_train, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    selected_parts: list[np.ndarray] = []
    for class_id in sorted(np.unique(y_train).tolist()):
        class_rows = np.where(y_train == int(class_id))[0]
        if len(class_rows) == 0:
            continue
        k_keep = min(int(k_per_class), int(len(class_rows)))
        if selection == "uniform":
            take = class_rows[_uniform_positions(len(class_rows), k_keep)]
        elif selection == "random":
            take = np.sort(rng.choice(class_rows, size=k_keep, replace=False).astype(np.int64))
        else:  # pragma: no cover
            raise ValueError(selection)
        selected_parts.append(np.asarray(take, dtype=np.int64))
    if not selected_parts:
        raise RuntimeError("No train rows were selected.")
    selected = np.sort(np.concatenate(selected_parts, axis=0))
    return selected.astype(np.int64, copy=False)


def _write_train_subset(src_dir: Path, out_dir: Path, selected_rows: np.ndarray, chunk_size: int) -> int:
    X_src = np.load(src_dir / "X_train.npy", mmap_mode="r")
    y_src = np.load(src_dir / "y_train.npy", mmap_mode="r")
    fid_src = np.load(src_dir / "file_id_train.npy", mmap_mode="r")

    n_keep = int(len(selected_rows))
    X_dst = np.lib.format.open_memmap(
        out_dir / "X_train.npy",
        mode="w+",
        dtype=X_src.dtype,
        shape=(n_keep, int(X_src.shape[1]), int(X_src.shape[2])),
    )
    y_dst = np.lib.format.open_memmap(out_dir / "y_train.npy", mode="w+", dtype=y_src.dtype, shape=(n_keep,))
    fid_dst = np.lib.format.open_memmap(
        out_dir / "file_id_train.npy",
        mode="w+",
        dtype=fid_src.dtype,
        shape=(n_keep,),
    )

    write_idx = 0
    for start in range(0, n_keep, int(chunk_size)):
        stop = min(start + int(chunk_size), n_keep)
        rows = selected_rows[start:stop]
        n_chunk = int(len(rows))
        X_dst[write_idx : write_idx + n_chunk] = np.asarray(X_src[rows])
        y_dst[write_idx : write_idx + n_chunk] = np.asarray(y_src[rows])
        fid_dst[write_idx : write_idx + n_chunk] = np.asarray(fid_src[rows])
        write_idx += n_chunk

    if write_idx != n_keep:
        raise RuntimeError(f"Expected to write {n_keep} train rows, wrote {write_idx}")
    return n_keep


def main() -> None:
    args = parse_args()
    src_dir = Path(args.src_dir).resolve()
    out_dir = (Path(args.out_root) / args.name).resolve()
    if not src_dir.exists():
        raise FileNotFoundError(src_dir)
    if int(args.k_per_class) <= 0:
        raise ValueError("--k-per-class must be > 0")
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory exists: {out_dir}. Use --overwrite to replace.")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = load_json(src_dir / "meta.json")
    label_map = load_json(src_dir / "label_map.json")
    y_train = np.load(src_dir / "y_train.npy", mmap_mode="r")
    selected_rows = _select_rows_per_class(
        y_train=y_train,
        k_per_class=int(args.k_per_class),
        selection=str(args.selection),
        seed=int(args.seed),
    )
    train_count = _write_train_subset(
        src_dir=src_dir,
        out_dir=out_dir,
        selected_rows=selected_rows,
        chunk_size=int(args.chunk_size),
    )

    for split in ("val", "test"):
        for stem in (f"X_{split}.npy", f"y_{split}.npy", f"file_id_{split}.npy"):
            _link_or_copy(src_dir / stem, out_dir / stem)
    _link_or_copy(src_dir / "scaler.npz", out_dir / "scaler.npz")
    _link_or_copy(src_dir / "label_map.json", out_dir / "label_map.json")

    counts_per_class = np.bincount(np.asarray(y_train[selected_rows], dtype=np.int64), minlength=len(label_map["id_to_label"]))
    new_meta = dict(meta)
    new_meta["samples"] = {
        "train": int(train_count),
        "val": int(meta.get("samples", {}).get("val", 0)),
        "test": int(meta.get("samples", {}).get("test", 0)),
    }
    new_meta["source_data_dir"] = str(src_dir)
    new_meta["fewshot"] = {
        "k_per_class": int(args.k_per_class),
        "selection": str(args.selection),
        "seed": int(args.seed),
        "selected_train_rows": int(train_count),
        "counts_per_class": counts_per_class.astype(int).tolist(),
    }
    dump_json(out_dir / "meta.json", new_meta)

    print(out_dir)
    print(
        f"fewshot train samples={train_count} val={new_meta['samples']['val']} test={new_meta['samples']['test']}"
    )


if __name__ == "__main__":
    main()
