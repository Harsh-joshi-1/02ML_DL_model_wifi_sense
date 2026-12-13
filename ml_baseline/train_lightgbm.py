"""Fast LightGBM activity classifier sanity-check across leakage-free splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

_PART2_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _PART2_ROOT.parent
for _p in (str(_PROJECT_ROOT), str(_PART2_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h5py
import lightgbm as lgb
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from data.splits import make_group_splits
from ml_baseline.feature_extract import extract_batch_features


def run_lightgbm_baseline(
    h5_path: str | Path,
    split_mode: str = "temporal",
    seed: int = 42,
    n_estimators: int = 100,
) -> Dict[str, Any]:
    """Train and evaluate a LightGBM activity classifier on extracted RF features."""
    splits = make_group_splits(str(h5_path), mode=split_mode, seed=seed)

    with h5py.File(h5_path, "r") as hf:
        csi = hf["csi"][:]
        y = hf["activity_id"][:]
        fs_hz = float(hf.attrs.get("sample_rate_hz", 100.0))

    x_all = extract_batch_features(csi, fs_hz=fs_hz)
    x_tr, y_tr = x_all[splits.train], y[splits.train]
    x_va, y_va = x_all[splits.val], y[splits.val]
    x_te, y_te = x_all[splits.test], y[splits.test]

    clf = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        random_state=seed,
        verbose=-1,
    )
    clf.fit(x_tr, y_tr)

    y_pred_va = clf.predict(x_va)
    y_pred_te = clf.predict(x_te)

    metrics = {
        "split_mode": split_mode,
        "val_acc": float(accuracy_score(y_va, y_pred_va)),
        "val_macro_f1": float(f1_score(y_va, y_pred_va, average="macro", zero_division=0)),
        "test_acc": float(accuracy_score(y_te, y_pred_te)),
        "test_macro_f1": float(f1_score(y_te, y_pred_te, average="macro", zero_division=0)),
        "num_features": int(x_all.shape[1]),
    }
    print(
        f"[train_lightgbm] mode={split_mode} | "
        f"val_acc={metrics['val_acc']:.3f} val_F1={metrics['val_macro_f1']:.3f} | "
        f"test_acc={metrics['test_acc']:.3f} test_F1={metrics['test_macro_f1']:.3f}"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast LightGBM activity sanity check.")
    parser.add_argument("--h5_path", type=Path, required=True)
    parser.add_argument("--split_mode", type=str, default="temporal", choices=["temporal", "loso", "loro"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_estimators", type=int, default=100)
    args = parser.parse_args()

    run_lightgbm_baseline(
        h5_path=args.h5_path,
        split_mode=args.split_mode,
        seed=args.seed,
        n_estimators=args.n_estimators,
    )


if __name__ == "__main__":
    main()
