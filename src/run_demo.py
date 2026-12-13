"""Toy illustration on synthetic data: residual codes versus flat buckets for a long-tailed target.

Inspired by Cui et al., RQ-Reg: A Residual-Quantization-Based Framework for Continuous
Value Prediction in Recommender Systems (arXiv:2602.23012).

No predictor is trained here. The script only studies the target encoding.
  1. A residual code. Level 1 quantizes the log1p target with K codes. Each next
     level quantizes what is left over, again with K codes.
  2. One flat set of K**L buckets, the same number of leaf cells as L levels.
For each depth L it reports held-out reconstruction error and how many training
samples each class receives. All settings (K, depths, data shape) are this toy's
own choices and say nothing about any published system.

The numbers use only the Python standard library. The figure uses matplotlib when
it is installed and a small built-in PNG writer otherwise, so the script runs on a
plain Python 3 install. Run from the repo root:  python3 src/run_demo.py
"""
import bisect
import json
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plots import make_figure  # noqa: E402

SEED = 7
N_TRAIN = 20000
N_TEST = 10000
K = 8            # codes per residual level (toy choice)
MAX_LEVELS = 4   # deepest residual code, so flat buckets go up to 8**4 = 4096 cells
ITERS = 30       # Lloyd iterations for 1-D k-means


def make_targets(n, rng):
    """Synthetic long-tailed, watch-time-like values in seconds (toy only).

    A mixture of quick skips, a main lognormal bump, a second longer bump and a
    heavy Pareto tail.
    """
    out = []
    for _ in range(n):
        u = rng.random()
        if u < 0.15:
            v = rng.uniform(0.0, 2.0)
        elif u < 0.80:
            v = rng.lognormvariate(math.log(20.0), 0.6)
        elif u < 0.97:
            v = rng.lognormvariate(math.log(60.0), 0.5)
        else:
            v = rng.paretovariate(1.3) * 100.0
        out.append(v)
    return out


def kmeans_1d(xs, k):
    """Lloyd's algorithm in one dimension. xs must be sorted.

    Centroids start at evenly spaced quantiles. Because the data are 1-D and
    sorted, each cluster is a contiguous slice, so prefix sums give the means.
    Returns a sorted list of centroids.
    """
    n = len(xs)
    prefix = [0.0]
    for x in xs:
        prefix.append(prefix[-1] + x)
    cents = sorted(set(xs[min(n - 1, int((i + 0.5) * n / k))] for i in range(k)))
    for _ in range(ITERS):
        cuts = [0] + [bisect.bisect_left(xs, (a + b) / 2.0) for a, b in zip(cents, cents[1:])] + [n]
        new = []
        for j in range(len(cents)):
            lo, hi = cuts[j], cuts[j + 1]
            new.append((prefix[hi] - prefix[lo]) / (hi - lo) if hi > lo else cents[j])
        new.sort()
        shift = max(abs(a - b) for a, b in zip(new, cents))
        cents = new
        if shift < 1e-12:
            break
    return cents


def bounds_of(cents):
    """Decision boundaries (midpoints) between sorted centroids."""
    return [(a + b) / 2.0 for a, b in zip(cents, cents[1:])]


def nearest(bounds, x):
    """Index of the nearest centroid, using the midpoint boundaries."""
    return bisect.bisect_left(bounds, x)


def fit_residual_codebooks(z_train):
    """Greedy residual quantization: one K-code codebook per level."""
    books = []
    resid = list(z_train)
    for _ in range(MAX_LEVELS):
        cents = kmeans_1d(sorted(resid), K)
        bnd = bounds_of(cents)
        books.append((cents, bnd))
        resid = [r - cents[nearest(bnd, r)] for r in resid]
    return books


def encode_residual(books, z):
    """Codes for one value and its reconstruction after each level."""
    codes, recons = [], []
    total = 0.0
    for cents, bnd in books:
        j = nearest(bnd, z - total)
        codes.append(j)
        total += cents[j]
        recons.append(total)
    return codes, recons


def main():
    rng = random.Random(SEED)
    z_train = [math.log1p(v) for v in make_targets(N_TRAIN, rng)]
    z_test = [math.log1p(v) for v in make_targets(N_TEST, rng)]
    levels = list(range(1, MAX_LEVELS + 1))

    # Residual code: fit codebooks on train, evaluate every prefix depth on test.
    books = fit_residual_codebooks(z_train)
    enc_train = [encode_residual(books, z) for z in z_train]
    enc_test = [encode_residual(books, z) for z in z_test]
    rq_mae, rq_med, rq_min, rq_gap = [], [], [], []
    for l in levels:
        rq_mae.append(statistics.fmean(abs(z - rec[l - 1]) for z, (_, rec) in zip(z_test, enc_test)))
        counts = [0] * len(books[l - 1][0])
        for codes, _ in enc_train:
            counts[codes[l - 1]] += 1
        rq_med.append(statistics.median(counts))
        rq_min.append(min(counts))
        c = books[l - 1][0]
        rq_gap.append(statistics.fmean(b - a for a, b in zip(c, c[1:])))

    # Flat buckets: one k-means codebook with K**L cells, same leaf count as depth L.
    zs = sorted(z_train)
    flat_mae, flat_med, flat_small, flat_cells = [], [], [], []
    for l in levels:
        cents = kmeans_1d(zs, K ** l)
        bnd = bounds_of(cents)
        counts = [0] * len(cents)
        for z in z_train:
            counts[nearest(bnd, z)] += 1
        flat_cells.append(len(cents))
        flat_med.append(statistics.median(counts))
        flat_small.append(sum(1 for c in counts if c < 10) / len(counts))
        flat_mae.append(statistics.fmean(abs(z - cents[nearest(bnd, z)]) for z in z_test))

    # Plain-text summary.
    print("Toy illustration on synthetic data. No predictor is trained.")
    print(f"train={N_TRAIN}  test={N_TEST}  codes per residual level K={K}  target space: log1p")
    print("L  flat cells  residual MAE   flat MAE   residual n/class (median, min)"
          "  flat n/cell (median)  flat cells with <10 samples")
    for i, l in enumerate(levels):
        print(f"{l:<2} {flat_cells[i]:>10} {rq_mae[i]:>13.5f} {flat_mae[i]:>10.5f}"
              f" {rq_med[i]:>16.0f} {rq_min[i]:>6}"
              f" {flat_med[i]:>21.1f} {flat_small[i]:>27.1%}")
    print("Mean gap between neighboring codes per residual level (cost of an off-by-one code):",
          ", ".join(f"L{l}={g:.4f}" for l, g in zip(levels, rq_gap)))
    print(f"Check: at L=1 both encodings share one codebook, so MAE should match: "
          f"{rq_mae[0]:.6f} vs {flat_mae[0]:.6f}")

    # Outputs.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)
    results = {"codes_per_level": K, "n_train": N_TRAIN}
    for i, l in enumerate(levels):
        results[f"rq_mae_L{l}"] = round(rq_mae[i], 6)
    for i, l in enumerate(levels):
        results[f"flat_mae_L{l}"] = round(flat_mae[i], 6)
    results[f"rq_median_n_L{MAX_LEVELS}"] = float(rq_med[-1])
    results[f"flat_median_n_L{MAX_LEVELS}"] = float(flat_med[-1])
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    left = {"residual codes, 8 per step": rq_mae, "flat buckets, 8^L cells": flat_mae}
    right = {"residual codes (median per code)": rq_med, "flat buckets (median per cell)": flat_med}
    backend = make_figure(os.path.join(out_dir, "figure.png"), levels, left, right, K)
    print(f"Wrote results/results.json and results/figure.png (figure drawn with {backend}).")


if __name__ == "__main__":
    main()
