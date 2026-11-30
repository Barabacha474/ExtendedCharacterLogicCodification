"""Evaluate trained condition-checking classifiers (C0-C4 variants).

Loads saved predictions with logits from train_classifier.py and computes:
- macro-F1, accuracy, per-class precision/recall/F1
- confusion matrix (aggregate across seeds)
- Expected Calibration Error (ECE)
- Unknown-class precision/recall
- Paired bootstrap CI for differences between variants (C0 vs C4, etc.)
- Pre-registered subset analysis on `has_parents` conditions

Usage:
    python src/eval/eval_classifier.py --variants c0 c4
    python src/eval/eval_classifier.py --variants c0 c4 --seeds 42 43 44 45 46
    python src/eval/eval_classifier.py --variants c0 c1 c2 c3 c4 --bootstrap 2000
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.utils.paths import DATA_PROCESSED, RESULTS_PREDICTIONS, RESULTS_METRICS

# Label mapping (locked, see label_mapping.md)
LABEL_MAP = {0: "False", 1: "None", 2: "True"}
LABEL_NAMES = ["False", "None", "True"]


# ============================================================
# Loading
# ============================================================

def load_predictions(variant: str, seeds: List[int]) -> pd.DataFrame:
    """Load predictions for a variant across seeds.

    Returns DataFrame with columns:
        case_id, label_id, pred, logits (list), seed, variant
    """
    frames = []
    for seed in seeds:
        pred_file = RESULTS_PREDICTIONS / variant / f"predictions_seed_{seed}.parquet"
        if not pred_file.exists():
            print(f"[WARN] Missing predictions: {pred_file}")
            continue
        df = pd.read_parquet(pred_file)
        df["seed"] = seed
        df["variant"] = variant
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No predictions found for variant {variant} and seeds {seeds}")

    return pd.concat(frames, ignore_index=True)


def load_cases_metadata() -> pd.DataFrame:
    """Load has_parents and depth from the original filtered cases."""
    cases_file = DATA_PROCESSED / "extension_cases_filtered.parquet"
    df = pd.read_parquet(cases_file)
    return df[["case_id", "has_parents", "depth", "block_id"]].copy()


# ============================================================
# Metrics
# ============================================================

def compute_metrics(labels: np.ndarray, preds: np.ndarray) -> Dict:
    """Compute standard classification metrics."""
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)

    # Per-class metrics
    per_class = {}
    for i, name in enumerate(LABEL_NAMES):
        mask = labels == i
        pred_mask = preds == i
        tp = int((mask & pred_mask).sum())
        fp = int((~mask & pred_mask).sum())
        fn = int((mask & ~pred_mask).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(mask.sum()),
        }

    # Confusion matrix
    cm = confusion_matrix(labels, preds, labels=[0, 1, 2])

    # Unknown-specific metrics
    unknown_precision = per_class["None"]["precision"]
    unknown_recall = per_class["None"]["recall"]

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "unknown_precision": float(unknown_precision),
        "unknown_recall": float(unknown_recall),
        "n_samples": int(len(labels)),
    }


def compute_ece(labels: np.ndarray, logits: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error.

    ECE = sum_b (n_b / N) * |acc_b - conf_b|
    where bins are defined by predicted probability (max softmax).
    """
    if len(logits) == 0:
        return 0.0

    # Softmax probabilities
    probs = F.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1).numpy()
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)

    # Bin by confidence
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n_total = len(labels)

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        n_in_bin = in_bin.sum()
        if n_in_bin > 0:
            avg_conf = confidences[in_bin].mean()
            avg_acc = accuracies[in_bin].mean()
            ece += (n_in_bin / n_total) * abs(avg_acc - avg_conf)

    return float(ece)


def compute_all_metrics(
        labels: np.ndarray,
        preds: np.ndarray,
        logits: np.ndarray,
) -> Dict:
    """Compute all metrics for a single seed/variant."""
    metrics = compute_metrics(labels, preds)
    metrics["ece"] = compute_ece(labels, logits)
    return metrics


# ============================================================
# Bootstrap CI (paired)
# ============================================================

def paired_bootstrap_ci(
        labels_a: np.ndarray,
        preds_a: np.ndarray,
        labels_b: np.ndarray,
        preds_b: np.ndarray,
        metric_fn,
        n_bootstrap: int = 1000,
        seed: int = 42,
        ci_level: float = 0.95,
) -> Dict:
    """Compute paired bootstrap CI for the difference metric_b - metric_a.

    Both arrays must be aligned on the same case_ids.
    """
    assert len(labels_a) == len(labels_b), "Arrays must be aligned"
    rng = np.random.RandomState(seed)
    n = len(labels_a)

    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        m_a = metric_fn(labels_a[idx], preds_a[idx])
        m_b = metric_fn(labels_b[idx], preds_b[idx])
        diffs.append(m_b - m_a)

    diffs = np.array(diffs)
    alpha = (1 - ci_level) / 2
    return {
        "mean_diff": float(diffs.mean()),
        "ci_low": float(np.percentile(diffs, 100 * alpha)),
        "ci_high": float(np.percentile(diffs, 100 * (1 - alpha))),
        "p_positive": float((diffs > 0).mean()),  # fraction of bootstraps where B > A
        "n_bootstrap": n_bootstrap,
    }


# ============================================================
# Aggregation across seeds
# ============================================================

def aggregate_per_seed(
        preds_df: pd.DataFrame,
        cases_meta: pd.DataFrame,
        subset_name: str = "full",
) -> Dict:
    """Compute metrics per seed, then aggregate (mean ± std)."""
    merged = preds_df.merge(cases_meta, on="case_id", how="left")

    if subset_name == "has_parents":
        merged = merged[merged["has_parents"] == True].copy()

    if len(merged) == 0:
        return {"n_samples": 0, "error": f"no samples in subset {subset_name}"}

    per_seed_results = []
    for seed, sdf in merged.groupby("seed"):
        labels = sdf["label_id"].values
        preds = sdf["pred"].values
        logits = np.array(sdf["logits"].tolist())

        m = compute_all_metrics(labels, preds, logits)
        m["seed"] = int(seed)
        per_seed_results.append(m)

    # Aggregate
    agg = {
        "subset": subset_name,
        "n_seeds": len(per_seed_results),
        "n_samples": per_seed_results[0]["n_samples"],
    }

    for key in ["accuracy", "macro_f1", "ece", "unknown_precision", "unknown_recall"]:
        values = [r[key] for r in per_seed_results]
        agg[f"{key}_mean"] = float(np.mean(values))
        agg[f"{key}_std"] = float(np.std(values))
        agg[f"{key}_per_seed"] = [float(v) for v in values]

    # Per-class aggregate
    agg["per_class"] = {}
    for name in LABEL_NAMES:
        class_agg = {}
        for stat in ["precision", "recall", "f1", "support"]:
            values = [r["per_class"][name][stat] for r in per_seed_results]
            if stat == "support":
                class_agg[stat] = int(values[0])  # support is constant across seeds
            else:
                class_agg[f"{stat}_mean"] = float(np.mean(values))
                class_agg[f"{stat}_std"] = float(np.std(values))
        agg["per_class"][name] = class_agg

    # Confusion matrix: sum across seeds
    cm_sum = np.zeros((3, 3), dtype=int)
    for r in per_seed_results:
        cm_sum += np.array(r["confusion_matrix"])
    agg["confusion_matrix"] = cm_sum.tolist()

    agg["per_seed_details"] = per_seed_results
    return agg


# ============================================================
# Pretty printing
# ============================================================

def print_variant_summary(variant: str, metrics: Dict):
    """Pretty print metrics for a variant."""
    print(f"\n{'=' * 70}")
    print(f"Variant: {variant.upper()}  |  subset: {metrics['subset']}")
    print(f"{'=' * 70}")
    print(f"Seeds: {metrics['n_seeds']}  |  Samples per seed: {metrics['n_samples']}")

    print(f"\nPrimary metrics (mean ± std across seeds):")
    print(f"  Accuracy:   {metrics['accuracy_mean']:.4f} ± {metrics['accuracy_std']:.4f}")
    print(f"  Macro-F1:   {metrics['macro_f1_mean']:.4f} ± {metrics['macro_f1_std']:.4f}")
    print(f"  ECE:        {metrics['ece_mean']:.4f} ± {metrics['ece_std']:.4f}")
    print(f"  Unknown P:  {metrics['unknown_precision_mean']:.4f} ± {metrics['unknown_precision_std']:.4f}")
    print(f"  Unknown R:  {metrics['unknown_recall_mean']:.4f} ± {metrics['unknown_recall_std']:.4f}")

    print(f"\nPer-class F1 (mean ± std):")
    for name in LABEL_NAMES:
        pc = metrics["per_class"][name]
        print(f"  {name:5s}: P={pc['precision_mean']:.3f}±{pc['precision_std']:.3f}  "
              f"R={pc['recall_mean']:.3f}±{pc['recall_std']:.3f}  "
              f"F1={pc['f1_mean']:.3f}±{pc['f1_std']:.3f}  "
              f"(n={pc['support']})")

    print(f"\nConfusion matrix (sum across seeds, rows=true, cols=pred):")
    cm = np.array(metrics["confusion_matrix"])
    print(f"         False  None   True")
    for i, name in enumerate(LABEL_NAMES):
        print(f"  {name:5s}  {cm[i][0]:5d}  {cm[i][1]:5d}  {cm[i][2]:5d}")

    print(f"\nPer-seed Macro-F1: {[f'{m:.4f}' for m in metrics['macro_f1_per_seed']]}")

def print_comparison(comp, variant_a, variant_b):
    print(f"\n{'=' * 70}")
    print(f"Comparison: {variant_b.upper()} - {variant_a.upper()}  (paired bootstrap)")
    print(f"{'=' * 70}")
    m = comp["macro_f1"]
    print(f"  Δ point (full set): {m['delta_point']:+.4f}")     # ← NEW
    print(f"  Mean Δ bootstrap:   {m['mean_diff']:+.4f}")
    print(f"  95% CI:             [{m['ci_low']:+.4f}, {m['ci_high']:+.4f}]")
    print(f"  P(B > A):           {m['p_positive'] * 100:.1f}%")
    print(f"  n_bootstrap:        {m['n_bootstrap']}")
    print(f"  Significant:        {'YES' if m['ci_low'] > 0 or m['ci_high'] < 0 else 'no'} (CI excludes 0)")
    # Sanity: delta_point и mean_diff должны сойтись в пределах MC-шума
    drift = abs(m['delta_point'] - m['mean_diff'])
    print(f"  Sanity |Δpoint − mean|: {drift:.4f}  {'OK' if drift < 0.01 else 'SUSPICIOUS'}")


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["c0", "c4"],
                    help="Variants to evaluate (default: c0 c4)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="Seeds to evaluate (default: auto-detect from saved files)")
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="Number of bootstrap iterations for CI (default: 1000)")
    ap.add_argument("--compare", action="store_true", default=True,
                    help="Compute paired bootstrap CI between first and last variant")
    ap.add_argument("--output", type=str, default=None,
                    help="Output JSON path (default: results/metrics/eval_summary.json)")
    args = ap.parse_args()

    # Auto-detect seeds if not provided
    if args.seeds is None:
        seeds_set = set()
        for variant in args.variants:
            pred_dir = RESULTS_PREDICTIONS / variant
            if pred_dir.exists():
                for f in pred_dir.glob("predictions_seed_*.parquet"):
                    seed = int(f.stem.split("_")[-1])
                    seeds_set.add(seed)
        seeds = sorted(seeds_set)
        if not seeds:
            raise FileNotFoundError(f"No predictions found in {RESULTS_PREDICTIONS}")
        print(f"Auto-detected seeds: {seeds}")
    else:
        seeds = sorted(args.seeds)

    # Load cases metadata (for subset analysis)
    cases_meta = load_cases_metadata()
    print(f"Loaded cases metadata: {len(cases_meta)} cases, "
          f"{cases_meta['has_parents'].sum()} with parents")

    # Evaluate each variant
    all_results = {}
    variant_preds = {}  # for pairwise comparison

    for variant in args.variants:
        print(f"\n>>> Loading predictions for variant {variant}...")
        preds_df = load_predictions(variant, seeds)
        print(f"  Loaded {len(preds_df)} predictions across {preds_df['seed'].nunique()} seeds")

        # Full set
        full_metrics = aggregate_per_seed(preds_df, cases_meta, subset_name="full")
        print_variant_summary(variant, full_metrics)

        # has_parents subset (pre-registered)
        subset_metrics = aggregate_per_seed(preds_df, cases_meta, subset_name="has_parents")
        if subset_metrics.get("n_samples", 0) > 0:
            print(f"\n--- Subset: has_parents (n={subset_metrics['n_samples']}) ---")
            print(f"  Macro-F1:   {subset_metrics['macro_f1_mean']:.4f} ± {subset_metrics['macro_f1_std']:.4f}")
            print(f"  Accuracy:   {subset_metrics['accuracy_mean']:.4f} ± {subset_metrics['accuracy_std']:.4f}")

        all_results[variant] = {
            "full": full_metrics,
            "has_parents": subset_metrics,
        }

        # Store aligned predictions for pairwise comparison
        merged = preds_df.merge(cases_meta, on="case_id", how="left")
        variant_preds[variant] = merged.sort_values("case_id").reset_index(drop=True)

    # Pairwise comparisons (pre-registered: C0 vs C4, C1 vs C4, C0 vs C2 on has_parents)
    comparisons = {}
    if len(args.variants) >= 2 and args.compare:
        base_variant = args.variants[0]
        for other_variant in args.variants[1:]:
            print(f"\n>>> Computing paired bootstrap CI: {base_variant} vs {other_variant}")

            base_flat = variant_preds[base_variant].sort_values(["case_id", "seed"]).reset_index(drop=True)
            other_flat = variant_preds[other_variant].sort_values(["case_id", "seed"]).reset_index(drop=True)

            # --- 0. Пересечение сидов (на случай, если у одного варианта сидов больше) ---
            common_seeds = sorted(set(base_flat["seed"].unique()) & set(other_flat["seed"].unique()))
            if len(common_seeds) < len(base_flat["seed"].unique()):
                print(f"  [WARN] Using seed intersection: {common_seeds}")
            base_flat = base_flat[base_flat["seed"].isin(common_seeds)].sort_values(["case_id", "seed"]).reset_index(
                drop=True)
            other_flat = other_flat[other_flat["seed"].isin(common_seeds)].sort_values(["case_id", "seed"]).reset_index(
                drop=True)

            # --- 1. Проверка выравнивания ---
            assert len(base_flat) == len(other_flat), "Length mismatch after seed intersection"
            assert (base_flat["case_id"].values == other_flat["case_id"].values).all(), \
                "case_id alignment failed after sort"
            assert (base_flat["seed"].values == other_flat["seed"].values).all(), \
                "seed alignment failed after sort"
            # --- 2. КРИТИЧНО: таргет одинаковый у обоих вариантов ---
            assert (base_flat["label_id"].values == other_flat["label_id"].values).all(), \
                "label_id differs between variants — training target mismatch (training_target.md)"

            # --- 3. Reshape в (n_seeds, n_cases) с общим порядком кейсов ---
            case_order = base_flat.drop_duplicates("case_id")["case_id"].values
            n_cases = len(case_order)
            n_seeds = len(common_seeds)

            def reshape_to_matrix(flat: pd.DataFrame, col: str) -> np.ndarray:
                mat = np.empty((n_seeds, n_cases), dtype=flat[col].dtype)
                for i, s in enumerate(common_seeds):
                    sub = flat[flat["seed"] == s].set_index("case_id").loc[case_order]
                    mat[i] = sub[col].values
                return mat

            labels_mat = reshape_to_matrix(base_flat, "label_id")  # (n_seeds, n_cases), одинаковая по сидам
            preds_a_mat = reshape_to_matrix(base_flat, "pred")
            preds_b_mat = reshape_to_matrix(other_flat, "pred")

            assert (labels_mat == labels_mat[0]).all(), \
                "label_id varies across seeds — test set is inconsistent between runs"
            y_true = labels_mat[0]  # (n_cases,)

            # --- 4. macro-F1, усреднённый по сидам, на переданном наборе case-индексов ---
            FIXED_LABELS = [0, 1, 2]  # False, None, True — фиксируем, чтобы macro всегда по 3 классам

            def mean_over_seeds_f1(preds_mat: np.ndarray, idx: np.ndarray) -> float:
                f1s = [
                    f1_score(y_true[idx], preds_mat[s][idx],
                             labels=FIXED_LABELS, average="macro", zero_division=0)
                    for s in range(n_seeds)
                ]
                return float(np.mean(f1s))

            # --- 5. Точка: на полном наборе ---
            f1_a_point = mean_over_seeds_f1(preds_a_mat, np.arange(n_cases))
            f1_b_point = mean_over_seeds_f1(preds_b_mat, np.arange(n_cases))
            delta_point = f1_b_point - f1_a_point

            # --- 6. Paired bootstrap по case (не по (case, seed)) ---
            rng = np.random.RandomState(42)
            diffs = np.empty(args.bootstrap, dtype=float)
            for b in range(args.bootstrap):
                idx_cases = rng.choice(n_cases, size=n_cases, replace=True)
                f1_a = mean_over_seeds_f1(preds_a_mat, idx_cases)
                f1_b = mean_over_seeds_f1(preds_b_mat, idx_cases)
                diffs[b] = f1_b - f1_a

            alpha = (1 - 0.95) / 2
            ci = {
                "delta_point": float(delta_point),  # должно ≈ mean_diff
                "mean_diff": float(diffs.mean()),
                "ci_low": float(np.percentile(diffs, 100 * alpha)),
                "ci_high": float(np.percentile(diffs, 100 * (1 - alpha))),
                "p_positive": float((diffs > 0).mean()),
                "n_bootstrap": args.bootstrap,
                "n_cases": int(n_cases),
                "n_seeds": int(n_seeds),
            }
            print_comparison({"macro_f1": ci}, base_variant, other_variant)
            comparisons[f"{base_variant}_vs_{other_variant}"] = {"macro_f1": ci}

    # Save summary
    output_file = Path(args.output) if args.output else RESULTS_METRICS / "eval_summary.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "variants": args.variants,
        "seeds": seeds,
        "n_bootstrap": args.bootstrap,
        "results": all_results,
        "comparisons": comparisons,
    }

    with open(output_file, "w") as f:
        json.dump(summary, f, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else x)

    print(f"\n{'=' * 70}")
    print(f"Saved evaluation summary to {output_file}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()