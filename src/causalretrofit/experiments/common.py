"""Shared helpers for experiment runners: seeding, parallel map, summaries."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


def spawn(seed: int, *keys: int) -> np.random.Generator:
    """Deterministic, order-independent generator for a task identified by integer keys."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), *[int(k) for k in keys]]))


def n_jobs(cfg: dict) -> int:
    j = int(cfg.get("n_jobs", 0) or 0)
    return j if j > 0 else max(1, min(4, os.cpu_count() or 1))


def _single_threaded(fn, *args):
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        return fn(*args)


def pmap(fn, tasks: list, jobs: int):
    """Map ``fn`` over argument tuples; workers are limited to one BLAS/OpenMP thread each."""
    if jobs == 1:
        return [_single_threaded(fn, *t) for t in tasks]
    return Parallel(n_jobs=jobs, backend="loky")(delayed(_single_threaded)(fn, *t) for t in tasks)


def summarize(df: pd.DataFrame, by: list[str], est: str = "est", truth: str = "truth",
              lo: str | None = "ci_low", hi: str | None = "ci_high") -> pd.DataFrame:
    """Bias, RMSE, Monte Carlo SD and CI coverage of ``est`` against ``truth``.
    """

    def agg(g: pd.DataFrame) -> pd.Series:
        err = g[est] - g[truth]
        ok = g[est].notna()
        out = {
            "n_reps": int(ok.sum()),
            "truth": g[truth].mean(),
            "mean_est": g[est].mean(),
            "bias": err.mean(),
            "rel_bias": (err / g[truth]).mean() if (g[truth].abs() > 1e-9).all() else np.nan,
            "sd": g[est].std(ddof=1),
            "rmse": float(np.sqrt(np.nanmean(err**2))),
            "mc_se_bias": err.std(ddof=1) / np.sqrt(max(1, ok.sum())),
            "mc_se_rel_bias": (err / g[truth]).std(ddof=1) / np.sqrt(max(1, ok.sum()))
            if (g[truth].abs() > 1e-9).all() else np.nan,
        }
        out["bias_z"] = out["bias"] / out["mc_se_bias"] if out["mc_se_bias"] > 0 else np.nan
        if lo and hi and lo in g and g[lo].notna().any():
            cov = ((g[lo] <= g[truth]) & (g[truth] <= g[hi]))[g[lo].notna()]
            out["coverage"] = cov.mean()
            out["mc_se_coverage"] = float(np.sqrt(cov.mean() * (1 - cov.mean()) / max(1, cov.size)))
            out["mean_ci_width"] = (g[hi] - g[lo]).mean()
        else:
            out["coverage"] = np.nan
            out["mc_se_coverage"] = np.nan
            out["mean_ci_width"] = np.nan
        return pd.Series(out)

    return df.groupby(by, sort=False).apply(agg, include_groups=False).reset_index()
