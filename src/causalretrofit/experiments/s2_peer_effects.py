"""S2 - Correlated behavior versus causal spillover.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..config import results_dir, run_metadata, write_json
from ..estimators.linear import ols, tsls
from ..population import PopulationParams, make_population
from ..scm import SCMParams, StructuralModel, bernoulli
from .common import n_jobs, pmap, spawn

WORLD_TRUTH = {  # (any treatment-induced spillover, endogenous peer effect of adoption)
    "null_clean": (False, False),
    "null_confounded": (False, False),
    "contagion": (True, True),
    "information": (True, False),
}


def _block_dummies(block: np.ndarray) -> np.ndarray:
    labels, inv = np.unique(block, return_inverse=True)
    D = np.zeros((block.size, labels.size - 1))
    rows = np.flatnonzero(inv > 0)
    D[rows, inv[rows] - 1] = 1.0
    return D


def _one(cfg: dict, world: str, rep: int) -> list[dict]:
    spec = cfg["worlds"][world]
    rng = spawn(int(cfg["seed"]), 20, list(WORLD_TRUTH).index(world), rep)
    pp = PopulationParams(n=int(cfg["n"]), topology="spatial", homophily=float(spec["homophily"]),
                          attitude_block_loading=float(spec["attitude_block_loading"]),
                          block_shock_sd=float(spec["block_shock_sd"]))
    pop = make_population(pp, rng)
    model = StructuralModel(pop, SCMParams(theta=float(spec["theta"]), delta=float(spec["delta"])))
    e1, e2 = model.draw_noise(rng)
    z = bernoulli(pop.n, float(cfg["coverage"]), rng).astype(float)
    o = model.outcomes(z, e1, e2)
    y, y1 = o["y"].astype(float), o["y1"].astype(float)
    y2_only = ((o["y"] == 1) & (o["y1"] == 0)).astype(float)
    inv = model.inv_deg
    ybar = model.count_neighbors(y) * inv
    y1bar = model.count_neighbors(y1) * inv
    S = o["S"]
    deg = pop.network.degree
    X = pop.X
    base = np.column_stack([np.ones(pop.n), z, X, np.log1p(deg)])
    cl = pop.block
    rows = []

    def add(name, est, se):
        rows.append({"world": world, "rep": rep, "estimator": name, "est": est, "se": se,
                     "t": est / se if se > 0 else np.nan, "reject": bool(abs(est / se) > 1.959964) if se > 0 else False})

    r = ols(y, np.column_stack([ybar, base]), cov="CR1", clusters=cl)
    add("naive_peer", r.coef[0], r.se[0])
    r = ols(y, np.column_stack([ybar, base, _block_dummies(pop.block)]), cov="CR1", clusters=cl)
    add("naive_peer_fe", r.coef[0], r.se[0])
    keep = y1 == 0
    r = ols(y2_only[keep], np.column_stack([y1bar, base])[keep], cov="CR1", clusters=cl[keep])
    add("lagged_peer", r.coef[0], r.se[0])
    r = ols(y, np.column_stack([S, base]), cov="CR1", clusters=cl)
    add("exposure_rf", r.coef[0], r.se[0])
    iv = tsls(y, y1bar, S, base, cov="CR1", clusters=cl)
    b, s = iv.coef[0], iv.se[0]
    add("iv_peer", b, s)
    fs_t = iv.first_stage.coef[0] / iv.first_stage.se[0]
    rows[-1]["first_stage_F"] = fs_t**2
    return rows


def run(cfg: dict) -> dict:
    t0 = time.time()
    out = results_dir(cfg, "results/synthetic/s2")
    tasks = [(cfg, w, r) for w in cfg["worlds"] for r in range(int(cfg["reps"]))]
    rows = [r for part in pmap(_one, tasks, n_jobs(cfg)) for r in part]
    df = pd.DataFrame(rows)
    df.to_csv(out / "estimates.csv.gz", index=False, compression="gzip")
    summ = df.groupby(["world", "estimator"], sort=False).agg(
        mean_est=("est", "mean"), sd_est=("est", "std"), rejection_rate=("reject", "mean"),
        median_t=("t", "median"), n_reps=("est", "size"),
        first_stage_F=("first_stage_F", "median")).reset_index()
    truth = []
    for _, r in summ.iterrows():
        spill, peer = WORLD_TRUTH[r["world"]]
        true_effect = spill if r["estimator"] == "exposure_rf" else peer
        truth.append(true_effect)
    summ["effect_exists"] = truth
    summ["mc_se_rejection"] = np.sqrt(summ["rejection_rate"] * (1 - summ["rejection_rate"]) / summ["n_reps"])
    summ["error_type"] = np.where(summ["effect_exists"], "power (want high)", "false positive (want 0.05)")
    summ.to_csv(out / "summary.csv", index=False)
    meta = run_metadata(cfg, time.time() - t0)
    write_json({"meta": meta}, out / "run.json")
    return {"summary": summ, "meta": meta}
