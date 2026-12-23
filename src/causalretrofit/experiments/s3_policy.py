"""S3 - Budget-constrained targeting of retrofit vouchers under interference.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from ..config import results_dir, run_metadata, write_json
from ..estimators.cate import dr_learner
from ..network.graph import Network
from ..policy.allocation import MeanFieldValue, fill_budget, network_greedy, order_by_score
from ..population import PopulationParams, make_population
from ..scm import SCMParams, StructuralModel, bernoulli
from .common import n_jobs, pmap, spawn

TOPO_ID = {"spatial": 0, "sbm": 1, "small_world": 2, "scale_free": 3, "erdos_renyi": 4}


def exposure_features(X, deg, z, S, n_tr, mean_deg: float = 8.0) -> np.ndarray:
    return np.column_stack([X, np.log1p(deg), z, z[:, None] * X, S, n_tr / mean_deg])


def fit_exposure_model(X, deg, z, S, n_tr, y, mean_deg: float = 8.0) -> dict:
    """Logistic 1-hop exposure-response model fitted on pilot data."""
    F = exposure_features(X, deg, z, S, n_tr, mean_deg)
    m = LogisticRegression(C=100.0, max_iter=5000)
    m.fit(F, y)
    k = X.shape[1]
    c = m.coef_.ravel()
    return {"intercept": float(m.intercept_[0]), "beta_x": c[:k], "beta_deg": float(c[k]),
            "beta_z": float(c[k + 1]), "beta_zx": c[k + 2: 2 * k + 2], "theta": float(c[2 * k + 2]),
            "kappa": float(c[2 * k + 3] / mean_deg)}


def fit_direct_model(X, deg, z, y) -> dict:
    """The exposure-response model without exposure terms (matched direct-effect-only model)."""
    F = np.column_stack([X, np.log1p(deg), z, z[:, None] * X])
    m = LogisticRegression(C=100.0, max_iter=5000)
    m.fit(F, y)
    k = X.shape[1]
    c = m.coef_.ravel()
    return {"intercept": float(m.intercept_[0]), "beta_x": c[:k], "beta_deg": float(c[k]),
            "beta_z": float(c[k + 1]), "beta_zx": c[k + 2: 2 * k + 2]}


def direct_gain(fit: dict, X, deg) -> np.ndarray:
    a = fit["intercept"] + X @ fit["beta_x"] + fit["beta_deg"] * np.log1p(deg)
    b = fit["beta_z"] + X @ fit["beta_zx"]
    return expit(a + b) - expit(a)


def learned_value_model(fit: dict, pop, weights=None, network: Network | None = None) -> MeanFieldValue:
    net = pop.network if network is None else network
    X, deg = pop.X, net.degree
    a = fit["intercept"] + X @ fit["beta_x"] + fit["beta_deg"] * np.log1p(deg)
    b = fit["beta_z"] + X @ fit["beta_zx"]
    return MeanFieldValue(adj=net.adj, a=a, b=b, theta=fit["theta"], kappa=fit["kappa"], weights=weights)


def drop_ties(net: Network, miss: float, rng: np.random.Generator) -> Network:
    """Observed network in which each undirected tie is missing with probability ``miss``."""
    if miss <= 0:
        return net
    src, dst = net.edges
    keep = src < dst
    src, dst = src[keep], dst[keep]
    kept = rng.random(src.size) >= miss
    s, d = src[kept], dst[kept]
    adj = sp.csr_matrix((np.ones(2 * s.size), (np.r_[s, d], np.r_[d, s])), shape=net.adj.shape)
    return Network(adj, net.clusters, name=f"{net.name}_observed")


def oracle_value_model(model: StructuralModel, weights=None) -> MeanFieldValue:
    return MeanFieldValue(adj=model.adj, a=model.eta1, b=model.tau, theta=model.theta, kappa=0.0,
                          c=model.eta2, delta=model.delta, weights=weights)


SENSITIVITY_POLICIES = ("network", "direct_param", "cate", "degree")


def _task(cfg: dict, scenario: str, topology: str, rep: int, miss: float = 0.0) -> list[dict]:
    """One pilot/target replication. ``miss`` > 0 runs the missing-tie sensitivity variant."""
    seed = int(cfg["seed"])
    sc = cfg["scenarios"][scenario]
    sid = list(cfg["scenarios"]).index(scenario)
    tid = TOPO_ID[topology]
    n = int(cfg["n"])
    p = float(cfg["pilot_coverage"])
    params = SCMParams(theta=float(sc["theta"]), delta=float(sc["delta"]))
    pp = PopulationParams(n=n, topology=topology)
    sensitivity = miss > 0

    # ---------------------------------------------------------------- pilot
    rng_p = spawn(seed, 30, sid, tid, rep, 0)
    pop_p = make_population(pp, rng_p)
    m_p = StructuralModel(pop_p, params)
    e1, e2 = m_p.draw_noise(rng_p)
    z_p = bernoulli(n, p, rng_p).astype(float)
    o = m_p.outcomes(z_p, e1, e2)
    y_p = o["y"].astype(float)

    # ---------------------------------------------------------------- target
    rng_t = spawn(seed, 30, sid, tid, rep, 1)
    pop_t = make_population(pp, rng_t)
    m_t = StructuralModel(pop_t, params)
    Xt, cost = pop_t.X, pop_t.cost
    low = pop_t.low_income

    # ---------------------------------------------------------------- what the planner observes
    rng_m = spawn(seed, 31, int(round(1000 * miss)), sid, tid, rep)
    net_p = drop_ties(pop_p.network, miss, rng_m)
    net_t = drop_ties(pop_t.network, miss, rng_m)
    S_p = o["S"] if not sensitivity else (net_p.adj @ z_p) * net_p.inv_degree
    n_tr_p = net_p.adj @ z_p
    deg_p, deg_t = net_p.degree, net_t.degree

    # ---------------------------------------------------------------- learning
    rng_l = spawn(seed, 30, sid, tid, rep, 2)
    dr = dr_learner(y_p, z_p, pop_p.X, rng_l, k=2, known_propensity=p, X_new=Xt, oof=False)
    tau_t = dr["tau_new"]
    resp = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.08, max_leaf_nodes=8,
                                          min_samples_leaf=40, random_state=0)
    resp.fit(pop_p.X[z_p == 1], y_p[z_p == 1])
    p_resp = resp.predict_proba(Xt)[:, 1]
    fit = fit_exposure_model(pop_p.X, deg_p, z_p, S_p, n_tr_p, y_p)
    fit_d = fit_direct_model(pop_p.X, deg_p, z_p, y_p)

    # ---------------------------------------------------------------- allocation orders
    budgets = {f: f * n * cost.mean() for f in (cfg["sensitivity"]["budgets"] if sensitivity else cfg["budgets"])}
    bmax = max(f * n * cost.mean() for f in cfg["budgets"])
    batch = int(cfg["greedy_batch"])
    orders = {
        "needs": order_by_score(Xt[:, 2] - Xt[:, 0], rng_l),  # high heat demand, low income first
        "response": order_by_score(p_resp / cost, rng_l),
        "cate": order_by_score(tau_t / cost, rng_l),
        "degree": order_by_score(deg_t.astype(float), rng_l),
        "network": network_greedy(learned_value_model(fit, pop_t, network=net_t), cost, bmax, batch=batch),
    }
    random_orders = [rng_l.permutation(n) for _ in range(int(cfg["random_draws"]))]
    orders["direct_param"] = order_by_score(direct_gain(fit_d, Xt, deg_t) / cost, spawn(seed, 30, sid, tid, rep, 4))
    if sensitivity:
        orders = {k: v for k, v in orders.items() if k in SENSITIVITY_POLICIES}
    else:
        orders["oracle"] = network_greedy(oracle_value_model(m_t), cost, bmax, batch=batch)
        for lam in cfg["equity_lambdas"]:
            w = 1.0 + float(lam) * low
            orders[f"network_eq{lam}"] = network_greedy(learned_value_model(fit, pop_t, w), cost, bmax, batch=batch)

    # ---------------------------------------------------------------- evaluation (true network)
    rng_e = spawn(seed, 30, sid, tid, rep, 3)
    E1, E2 = m_t.draw_noise(rng_e, reps=int(cfg["eval_draws"]))
    p0 = m_t.expected_mc(np.zeros(n), E1, E2)
    vm_learned = learned_value_model(fit, pop_t, network=net_t)
    base_learned = vm_learned.value(np.zeros(n))
    rows = []
    tag = {"scenario": scenario, "topology": topology, "rep": rep, "missing_ties": miss}

    def evaluate(z):
        pz = m_t.expected_mc(z, E1, E2)
        inc = pz - p0
        total = float(inc.sum())
        spent = float((cost * z).sum())
        return {
            "incremental": total,
            "incremental_low": float(inc[low].sum()),
            "incremental_untreated": float(inc[z == 0].sum()),
            "spent": spent,
            "n_treated": int(z.sum()),
            "share_treated_low": float(low[z == 1].mean()) if z.sum() else np.nan,
            "naive_predicted": float(tau_t[z == 1].sum()),
            "network_model_predicted": float(vm_learned.value(z) - base_learned),
        }

    for f, B in budgets.items():
        for name, order in orders.items():
            z = fill_budget(order, cost, B).astype(float)
            rows.append({**tag, "budget": f, "policy": name, **evaluate(z)})
        rand = [evaluate(fill_budget(o_, cost, B).astype(float)) for o_ in random_orders]
        rows.append({**tag, "budget": f, "policy": "random", **{k: float(np.mean([r[k] for r in rand])) for k in rand[0]}})
    for r in rows:
        r["eur_per_adoption"] = r["spent"] / r["incremental"] if r["incremental"] > 0 else np.nan
        r["low_share"] = r["incremental_low"] / r["incremental"] if r["incremental"] > 0 else np.nan
        r["spill_share"] = r["incremental_untreated"] / r["incremental"] if r["incremental"] > 0 else np.nan
        r["fit_theta"], r["fit_kappa"], r["fit_beta_z"] = fit["theta"], fit["kappa"], fit["beta_z"]
    return rows


def run(cfg: dict) -> dict:
    t0 = time.time()
    out = results_dir(cfg, "results/synthetic/s3")
    tasks = []
    for scenario, sc in cfg["scenarios"].items():
        for topo in sc["topologies"]:
            for rep in range(int(cfg["reps"])):
                tasks.append((cfg, scenario, topo, rep))
    sens_cfg = cfg.get("sensitivity", {})
    for miss in sens_cfg.get("missing_ties", []):
        if float(miss) > 0:
            for rep in range(int(cfg["reps"])):
                tasks.append((cfg, sens_cfg["scenario"], sens_cfg["topology"], rep, float(miss)))
    rows = [r for part in pmap(_task, tasks, n_jobs(cfg)) for r in part]
    allrows = pd.DataFrame(rows)
    df = allrows[allrows["missing_ties"] == 0].drop(columns="missing_ties").reset_index(drop=True)
    df.to_csv(out / "policy_values.csv.gz", index=False, compression="gzip")
    if sens_cfg:
        sel = (allrows["scenario"] == sens_cfg["scenario"]) & (allrows["topology"] == sens_cfg["topology"])
        sens = allrows[sel & allrows["budget"].isin(sens_cfg["budgets"])
                       & allrows["policy"].isin(list(SENSITIVITY_POLICIES) + ["random"])]
        piv = sens.pivot_table(index=["missing_ties", "rep"], columns="policy", values="incremental")
        srows = []
        for miss, g in piv.groupby(level=0):
            for pol in g.columns:
                srows.append({"missing_ties": miss, "policy": pol, "incremental": g[pol].mean(),
                              "se": g[pol].std(ddof=1) / np.sqrt(len(g))})
            for a, b_ in (("network", "direct_param"), ("network", "cate"), ("direct_param", "cate")):
                d = g[a] - g[b_]
                srows.append({"missing_ties": miss, "policy": f"{a}_minus_{b_}", "incremental": d.mean(),
                              "se": d.std(ddof=1) / np.sqrt(len(d))})
        pd.DataFrame(srows).to_csv(out / "missing_ties.csv", index=False)

    keys = ["scenario", "topology", "budget", "policy"]
    agg = df.groupby(keys, sort=False).agg(
        incremental=("incremental", "mean"), incremental_sd=("incremental", "std"),
        incremental_low=("incremental_low", "mean"), low_share=("low_share", "mean"),
        spill_share=("spill_share", "mean"), eur_per_adoption=("eur_per_adoption", "mean"),
        share_treated_low=("share_treated_low", "mean"), naive_predicted=("naive_predicted", "mean"),
        network_model_predicted=("network_model_predicted", "mean"), n_treated=("n_treated", "mean"),
        n_reps=("rep", "nunique")).reset_index()
    agg["incremental_se"] = agg["incremental_sd"] / np.sqrt(agg["n_reps"])
    # paired differences against the CATE policy and against random allocation
    piv = df.pivot_table(index=["scenario", "topology", "budget", "rep"], columns="policy", values="incremental")
    diffs = []
    for ref in ("random", "cate", "direct_param"):
        for pol in piv.columns:
            d = (piv[pol] - piv[ref]).groupby(level=[0, 1, 2]).agg(["mean", "std", "count"])
            d["se"] = d["std"] / np.sqrt(d["count"])
            d = d.reset_index().assign(policy=pol, reference=ref)
            diffs.append(d)
    diffs = pd.concat(diffs, ignore_index=True).rename(columns={"mean": "diff"})
    diffs["ci_low"], diffs["ci_high"] = diffs["diff"] - 1.96 * diffs["se"], diffs["diff"] + 1.96 * diffs["se"]
    agg.to_csv(out / "summary.csv", index=False)
    diffs.to_csv(out / "paired_differences.csv", index=False)
    # ranking agreement between the naive (no-interference) evaluation and the truth
    rank_rows = []
    for (sc, topo, b, rep), g in df.groupby(["scenario", "topology", "budget", "rep"]):
        g = g[~g.policy.isin(["oracle"])]
        rank_rows.append({"scenario": sc, "topology": topo, "budget": b, "rep": rep,
                          "spearman_naive": g["naive_predicted"].rank().corr(g["incremental"].rank()),
                          "spearman_network_model": g["network_model_predicted"].rank().corr(g["incremental"].rank()),
                          "best_true": g.loc[g["incremental"].idxmax(), "policy"],
                          "best_naive": g.loc[g["naive_predicted"].idxmax(), "policy"]})
    pd.DataFrame(rank_rows).to_csv(out / "ranking_agreement.csv", index=False)
    meta = run_metadata(cfg, time.time() - t0)
    write_json({"meta": meta}, out / "run.json")
    return {"summary": agg, "diffs": diffs, "meta": meta}
