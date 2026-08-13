"""Reference-corpus statistics for score calibration (M4+).

All cross-checkpoint projections are z-scored against the reference corpus
passed through the SAME checkpoint (guards norm growth across checkpoints).
Scores use centered projection s(x) = (h - mu) . v_hat, never cosine.
"""

import numpy as np


def ref_stats(scores: np.ndarray) -> dict:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size < 20:
        raise ValueError("reference sample too small for stable quantiles")
    return {
        "mu": float(scores.mean()),
        "sd": float(scores.std(ddof=1)),
        "q025": float(np.quantile(scores, 0.025)),
        "q975": float(np.quantile(scores, 0.975)),
        "n": int(scores.size),
    }


def zscore(x: np.ndarray, stats: dict) -> np.ndarray:
    sd = stats["sd"] if stats["sd"] > 0 else 1.0
    return (np.asarray(x, dtype=np.float64) - stats["mu"]) / sd


def tail_rates(x: np.ndarray, stats: dict) -> dict:
    x = np.asarray(x, dtype=np.float64)
    pro = float((x > stats["q975"]).mean())
    anti = float((x < stats["q025"]).mean())
    return {"pro_rate": pro, "anti_rate": anti, "imbalance": pro - anti}
