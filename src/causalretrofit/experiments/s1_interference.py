"""S1 - What does a randomized pilot identify under network interference?
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..config import results_dir, run_metadata, write_json
from ..estimators.ate import diff_in_means, lin_adjusted
from ..estimators.interference import (
    exposure_regression,
    hajek_overall_effect,
    saturation_contrast,
    two_hop_overlap,
)
from ..population import PopulationParams, make_population
from ..scm import SCMParams, StructuralModel, bernoulli, ground_truth_bernoulli, saturation_design
from .common import n_jobs, pmap, spawn, summarize

TOPO_ID = {"spatial": 0, "sbm": 1, "small_world": 2, "scale_free": 3, "erdos_renyi": 4}


def district_clusters(pop, k: int) -> np.ndarray:
    """Coarser spatial clusters: group blocks into a k-by-k grid of districts."""
    xy = pop.block_xy[pop.block]
    gx = np.minimum((xy[:, 0] * k).astype(int), k - 1)
    gy = np.minimum((xy[:, 1] * k).astype(int), k - 1)
    raw = gx * k + gy
    _, lab = np.unique(raw, return_inverse=True)
    return lab


def _analyze(model, z, e1, e2, X, deg, p):
    out = model.outcomes(z, e1, e2)
    y = out["y"].astype(float)
    n_tr = model.count_neighbors(z)
    res = {}
    res["diff_in_means"] = diff_in_means(y, z)
    res["lin_adjusted"] = lin_adjusted(y, z, X)
    res["exposure_regression"] = exposure_regression(y, z, out["S"], X, deg, model.adj, model.inv_deg)
    res["hajek_overall"] = hajek_overall_effect(y, z, n_tr, deg, p)
    return res


def _task(cfg: dict, topology: str, pop_idx: int) -> tuple[list[dict], list[dict], list[dict]]:
    seed = int(cfg["seed"])
    tid = TOPO_ID[topology]
    p = float(cfg["coverage"])
    pp = PopulationParams(n=int(cfg["n"]), topology=topology)
    pop = make_population(pp, spawn(seed, 1, tid, pop_idx))
    X = pop.X
    deg = pop.network.degree
    e1, e2 = StructuralModel(pop, SCMParams()).draw_noise(spawn(seed, 2, tid, pop_idx))
    clusters = pop.network.clusters
    truths, rows, sweep = [], [], []
    for th in cfg["theta_grid"]:
        for de in cfg["delta_grid"]:
            model = StructuralModel(pop, SCMParams(theta=float(th), delta=float(de)))
            gt = ground_truth_bernoulli(model, e1, e2, p, int(cfg["truth_draws"]),
                                        spawn(seed, 3, tid, pop_idx, int(th * 100), int(de * 100)))
            base = {"topology": topology, "pop": pop_idx, "theta": th, "delta": de}
            truths.append({**base, **gt})
            rng = spawn(seed, 4, tid, pop_idx, int(th * 100), int(de * 100))
            for rep in range(int(cfg["reps"])):
                z = bernoulli(pop.n, p, rng)
                for name, est in _analyze(model, z, e1, e2, X, deg, p).items():
                    target = "EATE" if name in ("diff_in_means", "lin_adjusted") else "per_voucher"
                    lo, hi = est.ci() if np.isfinite(est.se) else (np.nan, np.nan)
                    rows.append({**base, "rep": rep, "design": "bernoulli", "estimator": name,
                                 "est": est.est, "se": est.se, "ci_low": lo, "ci_high": hi,
                                 "target": target, "truth": gt[target],
                                 "truth_per_voucher": gt["per_voucher"], "truth_EATE": gt["EATE"]})
                zs, sat = saturation_design(clusters, p, 0.5, rng)
                ys = model.outcomes(zs, e1, e2)["y"].astype(float)
                est = saturation_contrast(ys, zs, sat, clusters)
                lo, hi = est.ci()
                rows.append({**base, "rep": rep, "design": "saturation", "estimator": "saturation_contrast",
                             "est": est.est, "se": est.se, "ci_low": lo, "ci_high": hi,
                             "target": "per_voucher", "truth": gt["per_voucher"],
                             "truth_per_voucher": gt["per_voucher"], "truth_EATE": gt["EATE"]})
            # cluster-resolution sweep for the saturation design (spatial topology only)
            if topology == "spatial" and [th, de] in [list(x) for x in cfg["sweep_regimes"]]:
                for label, k in cfg["district_grid"].items():
                    cl = clusters if k == 0 else district_clusters(pop, int(k))
                    for rep in range(int(cfg["sweep_reps"])):
                        zs, sat = saturation_design(cl, p, 0.5, rng)
                        ys = model.outcomes(zs, e1, e2)["y"].astype(float)
                        est = saturation_contrast(ys, zs, sat, cl)
                        lo, hi = est.ci()
                        cross = float(np.mean(cl[model.src] != cl[model.dst]))
                        sweep.append({**base, "rep": rep, "resolution": label, "n_clusters": int(np.unique(cl).size),
                                      "cross_cluster_edge_share": cross, "est": est.est, "se": est.se,
                                      "ci_low": lo, "ci_high": hi, "truth": gt["per_voucher"]})
    return truths, rows, sweep


def run(cfg: dict) -> dict:
    t0 = time.time()
    out = results_dir(cfg, "results/synthetic/s1")
    tasks = [(cfg, topo, k) for topo in cfg["topologies"] for k in range(int(cfg["populations"]))]
    parts = pmap(_task, tasks, n_jobs(cfg))
    truths = pd.DataFrame([r for part in parts for r in part[0]])
    est = pd.DataFrame([r for part in parts for r in part[1]])
    sweep = pd.DataFrame([r for part in parts for r in part[2]])
    truths.to_csv(out / "truth.csv", index=False)
    est.to_csv(out / "estimates.csv.gz", index=False, compression="gzip")

    summ = summarize(est, ["topology", "theta", "delta", "design", "estimator", "target"])
    # extrapolation error: what if an analyst reads the direct-effect estimate as per-voucher impact?
    naive = est[est.estimator.isin(["diff_in_means", "lin_adjusted"])].copy()
    naive["truth"] = naive["truth_per_voucher"]
    naive["target"] = "per_voucher"
    summ_naive = summarize(naive, ["topology", "theta", "delta", "design", "estimator", "target"])
    summ_naive["estimator"] = summ_naive["estimator"] + "_as_per_voucher"
    summary = pd.concat([summ, summ_naive], ignore_index=True)
    summary.to_csv(out / "summary.csv", index=False)

    tsum = truths.groupby(["topology", "theta", "delta"]).agg(
        baseline_rate=("baseline_rate", "mean"), EATE=("EATE", "mean"), per_voucher=("per_voucher", "mean"),
        SE0=("SE0", "mean"), multiplier=("multiplier", "mean"),
        EATE_mc_se=("EATE_mc_se", "max"), per_voucher_mc_se=("per_voucher_mc_se", "max")).reset_index()
    tsum.to_csv(out / "truth_summary.csv", index=False)

    if len(sweep):
        ssum = summarize(sweep, ["theta", "delta", "resolution"])
        extra = sweep.groupby(["theta", "delta", "resolution"]).agg(
            n_clusters=("n_clusters", "mean"), cross_cluster_edge_share=("cross_cluster_edge_share", "mean")
        ).reset_index()
        ssum = ssum.merge(extra, on=["theta", "delta", "resolution"])
        ssum.to_csv(out / "saturation_resolution.csv", index=False)

    # overlap diagnostics for a "no treated unit within two hops" exposure under Bernoulli(p)
    diag = []
    for topo in cfg["topologies"]:
        pop = make_population(PopulationParams(n=int(cfg["n"]), topology=topo), spawn(int(cfg["seed"]), 1, TOPO_ID[topo], 0))
        d = two_hop_overlap(pop.network.adj, float(cfg["coverage"]))
        pi1 = (1 - float(cfg["coverage"])) ** (pop.network.degree + 1)
        d.update({"topology": topo, "expected_unexposed_1hop": float(pi1.sum()),
                  **{f"net_{k}": v for k, v in pop.network.summary().items() if k != "name"}})
        diag.append(d)
    pd.DataFrame(diag).to_csv(out / "network_diagnostics.csv", index=False)

    meta = run_metadata(cfg, time.time() - t0)
    write_json({"meta": meta, "n_rows": len(est)}, out / "run.json")
    return {"summary": summary, "truth": tsum, "meta": meta}
