"""Exploratory time-blocked ranking on a single saved M3ED sequence."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .study import auc


def fit_predict(train, test, features, label):
    mu = features[train].mean(0)
    scale = np.maximum(features[train].std(0), 1e-8)
    design = np.column_stack((np.ones(len(features)), (features - mu) / scale))
    X = design[train]
    y = label[train].astype(float)
    if np.ptp(y) == 0:
        raise ValueError("Missing training class")

    def objective(b):
        z = np.einsum("ij,j->i", X, b)
        return (
            np.sum(np.logaddexp(0, z) - y * z) + 0.5 * b[1:] @ b[1:],
            np.einsum("ij,i->j", X, expit(z) - y) + np.r_[0.0, b[1:]],
        )

    fit = minimize(objective, np.zeros(X.shape[1]), method="L-BFGS-B", jac=True)
    if not fit.success:
        raise RuntimeError(fit.message)
    return expit(np.einsum("ij,j->i", design[test], fit.x))


def compare(x, threshold=3):
    score = x["uncertainty_px"]
    conf = x["low_confidence"]
    t = x["source_s"]
    bad = x["GT_epipolar_error_px"] > threshold
    assert np.isfinite(conf).all()
    # Purge > maximum 12-frame support. Each point belongs to one source cohort.
    split = np.array_split(np.unique(t), 4)
    cols = np.column_stack([np.log1p(1e5 * conf), np.log(score)])
    features = {"confidence": cols[:, :1], "spread": cols[:, 1:], "both": cols}
    predictions = {name: np.full(len(t), np.nan) for name in features}
    folds = []
    for times in split:
        test = np.isin(t, times)
        train = (t < times.min() - 1.5) | (t > times.max() + 1.5)
        for key, F in features.items():
            predictions[key][test] = fit_predict(train, test, F, bad)
        folds.append(
            {
                "start": float(times.min()),
                "end": float(times.max()),
                "n": int(test.sum()),
                "positives": int(bad[test].sum()),
                "auc": {key: auc(p[test], bad[test]) for key, p in predictions.items()},
            }
        )
    metrics = {}
    for key, p in predictions.items():
        assert np.isfinite(p).all()
        metrics[key] = {"auc": auc(p, bad), "brier": float(np.mean((p - bad) ** 2))}
    rng = np.random.default_rng(20261215)
    keys = np.floor(t / 2).astype(int)
    blocks = [np.where(keys == k)[0] for k in np.unique(keys)]
    diffs = []
    for _ in range(400):
        j = np.concatenate(
            [blocks[b] for b in rng.integers(len(blocks), size=len(blocks))]
        )
        if not (bad[j].any() and (~bad[j]).any()):
            continue
        diffs.append(
            [
                auc(score[j], bad[j]) - auc(conf[j], bad[j]),
                auc(predictions["both"][j], bad[j])
                - auc(predictions["confidence"][j], bad[j]),
            ]
        )
    return {
        "observations": len(t),
        "positives": int(bad.sum()),
        "ct3": auc(conf, bad),
        "spread": auc(score, bad),
        "bootstrap_spread_minus_ct3": np.quantile(diffs, [0.025, 0.975], axis=0)[
            :, 0
        ].tolist(),
        "bootstrap_combined_minus_ct3_fixed_oof": np.quantile(
            diffs, [0.025, 0.975], axis=0
        )[:, 1].tolist(),
        "oof": metrics,
        "folds": folds,
    }


if __name__ == "__main__":
    d = Path(sys.argv[1])
    rows = np.genfromtxt(d / "m3ed-revision-error.csv", delimiter=",", names=True)
    result = {str(k): compare(rows, k) for k in (3, 1, 2, 5)}
    print(result["3"])
    (d / "combined.json").write_text(json.dumps(result, indent=2))
