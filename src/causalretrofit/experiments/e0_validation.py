"""E0 - Estimator validation without interference.
"""

from __future__ import annotations

import time
import zlib

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from ..config import results_dir, run_metadata, write_json
from ..estimators.ate import aipw, diff_in_means, ipw_hajek, make_folds, ols_adjusted
from ..estimators.cate import dr_learner, t_learner
from ..population import PopulationParams, make_population
from ..scm import SCMParams, StructuralModel
from .common import n_jobs, pmap, spawn, summarize

GX_BASE = np.array([0.6, 0.0, 0.5, -0.4, -0.3])  # income, low_income, heat, apartment, age


def true_cate(model: StructuralModel, params: SCMParams, n_nodes: int = 40) -> np.ndarray:
    """E[Y(1)-Y(0) | X] integrating latent attitude and block shock (both Gaussian)."""
    pop = model.pop
    xb = pop.X @ params.beta
    s = np.sqrt(params.beta_attitude**2 * 1.0 + pop.params.block_shock_sd**2)
    nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
    weights = weights / weights.sum()
    out = np.zeros(pop.n)
    for t, w in zip(nodes, weights):
        lat = s * t
        e1 = params.alpha1 + xb + lat
        e2 = params.alpha2 + xb + lat
        out += w * (expit(e1 + model.tau) - expit(e1)) * (1 - expit(e2))
    return out


def _propensity(X, A, g_x, g_a, target_share=0.3):
    lin = X @ g_x + g_a * A
    g0 = brentq(lambda c: expit(c + lin).mean() - target_share, -20, 20)
    return expit(g0 + lin)


def _one(cfg, cond, g_scale, g_a, rep, with_cate):
    seed = int(cfg["seed"])
    rng = spawn(seed, 10, zlib.crc32(cond.encode()) % 100_000, rep)
    pop = make_population(PopulationParams(n=int(cfg["n"]), topology="none"), rng)
    params = SCMParams()
    model = StructuralModel(pop, params)
    e1, e2 = model.draw_noise(rng)
    y1 = model.outcomes(np.ones(pop.n), e1, e2)["y"].astype(float)
    y0 = model.outcomes(np.zeros(pop.n), e1, e2)["y"].astype(float)
    sate = float(np.mean(y1 - y0))
    if cond == "rct":
        e = np.full(pop.n, 0.3)
    else:
        e = _propensity(pop.X, pop.attitude, g_scale * GX_BASE, g_a)
    z = (rng.random(pop.n) < e).astype(int)
    y = np.where(z == 1, y1, y0)
    X = pop.X
    rows = []
    base = {"condition": cond, "g_scale": g_scale, "g_a": g_a, "rep": rep, "truth": sate,
            "min_e": float(e.min()), "max_e": float(e.max())}
    est = {
        "diff_in_means": diff_in_means(y, z),
        "ols_adjusted": ols_adjusted(y, z, X),
        "ipw_hajek": ipw_hajek(y, z, X),
        "aipw_crossfit": aipw(y, z, X, rng, k=2),
    }
    for name, r in est.items():
        lo, hi = r.ci()
        rows.append({**base, "estimator": name, "est": r.est, "se": r.se, "ci_low": lo, "ci_high": hi})
    cate_rows = []
    if with_cate:
        tau_true = true_cate(model, params)
        folds = make_folds(pop.n, 2, rng)
        dr = dr_learner(y, z, X, rng, k=2)
        tl = np.zeros(pop.n)
        for f in (0, 1):
            tr, te = folds != f, folds == f
            tl[te] = t_learner(y[tr], z[tr], X[tr], X_new=X[te])
        const = np.full(pop.n, est["aipw_crossfit"].est)
        for name, tau_hat in (("constant_ate", const), ("t_learner", tl), ("dr_learner", dr["tau_oof"])):
            cate_rows.append({"condition": cond, "g_a": g_a, "rep": rep, "learner": name,
                              "pehe": float(np.sqrt(np.mean((tau_hat - tau_true) ** 2))),
                              "corr": float(np.corrcoef(tau_hat, tau_true)[0, 1]) if np.std(tau_hat) > 0 else np.nan,
                              "sd_true": float(tau_true.std())})
    return rows, cate_rows


def run(cfg: dict) -> dict:
    t0 = time.time()
    out = results_dir(cfg, "results/synthetic/e0")
    conds = cfg["conditions"]
    tasks = []
    for cond, spec in conds.items():
        for rep in range(int(cfg["reps"])):
            tasks.append((cfg, cond, float(spec["g_scale"]), float(spec["g_a"]), rep, rep < int(cfg["cate_reps"])))
    for g_a in cfg["sensitivity_g_a"]:
        for rep in range(int(cfg["sensitivity_reps"])):
            tasks.append((cfg, f"sens_{g_a}", 1.0, float(g_a), rep, False))
    parts = pmap(_one, tasks, n_jobs(cfg))
    est = pd.DataFrame([r for p in parts for r in p[0]])
    cate = pd.DataFrame([r for p in parts for r in p[1]])
    est.to_csv(out / "estimates.csv.gz", index=False, compression="gzip")
    cate.to_csv(out / "cate.csv", index=False)
    main = est[~est.condition.str.startswith("sens_")]
    summ = summarize(main, ["condition", "estimator"])
    overlap = main.groupby("condition").agg(min_e=("min_e", "mean"), max_e=("max_e", "mean")).reset_index()
    summ = summ.merge(overlap, on="condition")
    summ.to_csv(out / "summary.csv", index=False)
    sens = summarize(est[est.condition.str.startswith("sens_")], ["g_a", "estimator"])
    sens.to_csv(out / "sensitivity.csv", index=False)
    csum = cate.groupby(["condition", "learner"]).agg(pehe=("pehe", "mean"), pehe_sd=("pehe", "std"),
                                                      corr=("corr", "mean"), sd_true=("sd_true", "mean"),
                                                      n_reps=("pehe", "size")).reset_index()
    csum.to_csv(out / "cate_summary.csv", index=False)
    meta = run_metadata(cfg, time.time() - t0)
    write_json({"meta": meta}, out / "run.json")
    return {"summary": summ, "sensitivity": sens, "cate": csum, "meta": meta}
