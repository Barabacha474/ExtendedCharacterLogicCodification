"""Paired bootstrap for pre-registered has_parents subset (C0_tc4 vs C4)."""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

LABELS = [0, 1, 2]


def load(variant, seed):
    d = pd.read_parquet(f"results/predictions/{variant}/predictions_seed_{seed}.parquet")
    return d.set_index("case_id")[["label_id", "pred"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--variant-a", default="c0_tc4")
    ap.add_argument("--variant-b", default="c4")
    args = ap.parse_args()

    meta = pd.read_parquet("data/processed/extension_cases_filtered.parquet")[["case_id", "has_parents"]]
    keep = set(meta[meta["has_parents"]].case_id)

    a_frames = [load(args.variant_a, s) for s in args.seeds]
    b_frames = [load(args.variant_b, s) for s in args.seeds]

    case_order = sorted(set(a_frames[0].index) & set(b_frames[0].index) & keep)
    n = len(case_order)
    assert n > 0, "empty subset"

    y = np.array([int(a_frames[0].loc[c, "label_id"]) for c in case_order])
    pa = np.array([[int(f.loc[c, "pred"]) for c in case_order] for f in a_frames])
    pb = np.array([[int(f.loc[c, "pred"]) for c in case_order] for f in b_frames])
    for i in range(1, len(args.seeds)):
        y_i = np.array([int(b_frames[i].loc[c, "label_id"]) for c in case_order])
        assert np.array_equal(y_i, y), f"label_id mismatch at seed {args.seeds[i]}"

    def mean_f1(preds, idx):
        return float(np.mean([f1_score(y[idx], preds[s][idx], labels=LABELS, average="macro", zero_division=0)
                              for s in range(preds.shape[0])]))

    full = np.arange(n)
    d_point = mean_f1(pb, full) - mean_f1(pa, full)

    rng = np.random.RandomState(42)
    diffs = np.empty(args.bootstrap)
    for b in range(args.bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        diffs[b] = mean_f1(pb, idx) - mean_f1(pa, idx)

    print(f"subset=has_parents  n_cases={n}  n_seeds={len(args.seeds)}")
    print(f"F1 {args.variant_a}: {mean_f1(pa, full):.4f}")
    print(f"F1 {args.variant_b}: {mean_f1(pb, full):.4f}")
    print(f"delta_point: {d_point:+.4f}")
    print(f"mean_boot:   {diffs.mean():+.4f}  (sanity |diff|={abs(d_point - diffs.mean()):.4f})")
    print(f"95% CI:      [{np.percentile(diffs, 2.5):+.4f}, {np.percentile(diffs, 97.5):+.4f}]")
    print(f"P(B>A):      {(diffs > 0).mean() * 100:.1f}%")


if __name__ == "__main__":
    main()