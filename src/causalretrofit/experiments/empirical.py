"""Empirical benchmark: the randomized default experiment of Cai, de Janvry & Sadoulet (2015).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats

from ..config import results_dir, run_metadata, write_json
from ..data.empirical import IV_CONTROLS, load_cai2015, village_dummies
from ..estimators.ate import aipw
from ..estimators.cate import dr_learner, foldwise_targeting
from ..estimators.linear import (
    anderson_rubin_closed_form,
    ols,
    reduced_form_first_stage,
    tf_critical_value,
    tsls,
)
from .common import n_jobs, pmap

BALANCE_COVARIATES = ["male", "age", "agpop", "log_ricearea", "literacy", "risk_averse", "disaster_prob"]
HTE_COVARIATES = ["age", "agpop", "log_ricearea", "disaster_prob", "male", "risk_averse", "literacy",
                  "default", "pre_takeup_rate"]


def _design(df: pd.DataFrame, controls: list[str]) -> tuple[np.ndarray, list[str]]:
    fe = village_dummies(df)
    W = pd.concat([pd.Series(1.0, index=df.index, name="const"), df[controls].astype(float), fe], axis=1)
    return W.to_numpy(), list(W.columns)


def _wald_p(coef: np.ndarray, cov: np.ndarray) -> tuple[float, int]:
    k = coef.size
    stat = float(coef @ np.linalg.pinv(cov) @ coef)
    return float(stats.chi2.sf(stat, k)), k


def _reg(df, y, regressors, controls, clusters):
    X, names = _design(df, controls)
    R = df[regressors].astype(float).to_numpy()
    D = np.column_stack([R, X])
    return ols(df[y].astype(float).to_numpy(), D, cov="CR1", clusters=clusters, names=regressors + names)


def _autoc_stat(y, z, X, e, groups, seed, reps, qs) -> float:
    """Honest fold-wise AUTOC averaged over ``reps`` nested cross-fitting repetitions."""
    vals = []
    for r_ in range(reps):
        f = dr_learner(y, z, X, np.random.default_rng(seed + 100 + r_), k=5, inner_k=4,
                       known_propensity=e, groups=groups)
        vals.append(foldwise_targeting(f["tau_oof"], f["scores"], f["folds"], qs)["AUTOC"])
    return float(np.mean(vals))


def run(cfg: dict) -> dict:
    t0 = time.time()
    out = results_dir(cfg, "results/empirical")
    seed = int(cfg.get("seed", 20151))
    rng = np.random.default_rng(seed)

    raw = load_cai2015()
    df = load_cai2015(complete_cases=True)
    clusters = df["address"].astype("category").cat.codes.to_numpy()
    y = df["takeup_survey"].to_numpy(float)

    # ---------------------------------------------------------------- 1. replication
    W, w_names = _design(df, IV_CONTROLS)
    iv = tsls(y, df["pre_takeup_rate"].to_numpy(), df["default"].to_numpy(), W, cov="CR1",
              clusters=clusters, w_names=w_names, d_name="pre_takeup_rate", z_name="default")
    b, se = iv.get("pre_takeup_rate")
    fs_b, fs_se = iv.first_stage.get("default")
    rf_b, rf_se = iv.reduced_form.get("default")
    target = cfg["replication_target"]
    replication = {
        "n": int(iv.n), "n_raw": int(len(raw)), "n_clusters": int(np.unique(clusters).size),
        "n_villages": int(df["village"].nunique()),
        "beta": b, "beta_se": se, "first_stage": fs_b, "first_stage_se": fs_se,
        "target": target,
        "abs_diff_beta": abs(b - target["beta"]), "abs_diff_beta_se": abs(se - target["beta_se"]),
        "abs_diff_first_stage": abs(fs_b - target["first_stage"]),
        "abs_diff_first_stage_se": abs(fs_se - target["first_stage_se"]),
        "reproduced": bool(abs(b - target["beta"]) < 5e-4 and abs(se - target["beta_se"]) < 5e-4
                           and abs(fs_b - target["first_stage"]) < 5e-4 and abs(fs_se - target["first_stage_se"]) < 5e-4
                           and iv.n == target["n"]),
    }

    # ---------------------------------------------------------------- 2. balance
    bal_rows = []
    for treat in ("default", "intensive"):
        for c in BALANCE_COVARIATES:
            d = df.dropna(subset=[c])
            cl = d["address"].astype("category").cat.codes.to_numpy()
            r = _reg(d, c, [treat], [], cl)
            est, s = r.get(treat)
            bal_rows.append({"treatment": treat, "covariate": c, "diff": est, "se": s,
                             "p": float(2 * stats.norm.sf(abs(est / s))),
                             "control_mean": float(d.loc[d[treat] == 0, c].mean())})
    balance = pd.DataFrame(bal_rows)
    joint = {}
    for treat in ("default", "intensive"):
        r = _reg(df, treat, BALANCE_COVARIATES, [], clusters)
        k = len(BALANCE_COVARIATES)
        p, _ = _wald_p(r.coef[:k], r.cov[:k, :k])
        joint[treat] = {"wald_p": p, "df": k}
    balance.to_csv(out / "balance.csv", index=False)

    # ---------------------------------------------------------------- 3. effects identified by randomization
    ctrl_wo_int = [c for c in IV_CONTROLS if c != "intensive"]
    r_rf_noctrl = _reg(df, "takeup_survey", ["default"], [], clusters)
    r_direct = _reg(df, "takeup_survey", ["intensive", "default"], ctrl_wo_int, clusters)
    r_direct_noctrl = _reg(df, "takeup_survey", ["intensive"], [], clusters)
    df["default_x_intensive"] = df["default"] * df["intensive"]
    r_inter = _reg(df, "takeup_survey", ["default", "intensive", "default_x_intensive"], ctrl_wo_int, clusters)
    effects = {
        "spillover_rf": {"est": rf_b, "se": rf_se, "controls": True},
        "spillover_rf_nocontrols": dict(zip(("est", "se"), r_rf_noctrl.get("default"))),
        "direct_intensive": dict(zip(("est", "se"), r_direct.get("intensive"))),
        "direct_intensive_nocontrols": dict(zip(("est", "se"), r_direct_noctrl.get("intensive"))),
        "interaction": {k: dict(zip(("est", "se"), r_inter.get(k))) for k in
                        ("default", "intensive", "default_x_intensive")},
        "control_mean_takeup": float(y[df["default"] == 0].mean()),
    }
    for v in list(effects.values()):
        if isinstance(v, dict) and "est" in v and "se" in v:
            v["ci_low"], v["ci_high"] = v["est"] - 1.96 * v["se"], v["est"] + 1.96 * v["se"]
            v["p"] = float(2 * stats.norm.sf(abs(v["est"] / v["se"])))
    for v in effects["interaction"].values():
        v["p"] = float(2 * stats.norm.sf(abs(v["est"] / v["se"])))

    # pre-specified heterogeneity of the spillover (Holm-adjusted)
    het_rows = []
    df["risk_averse_hi"] = (df["risk_averse"] > df["risk_averse"].median()).astype(int)
    df["disaster_hi"] = (df["disaster_prob"] > df["disaster_prob"].median()).astype(int)
    for mod in ("intensive", "literacy", "risk_averse_hi", "disaster_hi"):
        df["_inter"] = df["default"] * df[mod]
        ctrls = [c for c in ctrl_wo_int + ["intensive"] if c != mod and c not in ("risk_averse", "disaster_prob")]
        r = _reg(df, "takeup_survey", ["default", "_inter", mod], ctrls, clusters)
        est, s = r.get("_inter")
        het_rows.append({"moderator": mod, "interaction": est, "se": s,
                         "p": float(2 * stats.norm.sf(abs(est / s)))})
    het = pd.DataFrame(het_rows).sort_values("p").reset_index(drop=True)
    m = len(het)
    het["p_holm"] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * het["p"].to_numpy()))
    het.to_csv(out / "spillover_heterogeneity.csv", index=False)

    # ---------------------------------------------------------------- 4. weak IV
    joint_rf_fs = reduced_form_first_stage(y, df["pre_takeup_rate"].to_numpy(), df["default"].to_numpy(float),
                                           W, clusters)
    f_stat = (fs_b / fs_se) ** 2
    ar = anderson_rubin_closed_form(joint_rf_fs["rf"], joint_rf_fs["fs"], joint_rf_fs["V"])
    c_tf = tf_critical_value(f_stat)
    weak_iv = {"first_stage_F_cluster": f_stat, "lee_et_al_threshold_5pct": 104.7,
               "t_ratio": b / se, "tf_critical_value": c_tf,
               "tf_ci": [b - c_tf * se, b + c_tf * se], "tf_rejects_zero": bool(abs(b / se) > c_tf),
               "wald_ci": [b - 1.96 * se, b + 1.96 * se],
               "ar_ci": [ar["lower"], ar["upper"]], "ar_type": ar["type"],
               "ar_rejects_zero": bool(abs(rf_b / rf_se) > 1.959963984540054),
               "ar_p_zero": float(2 * stats.norm.sf(abs(rf_b / rf_se))),
               "note": "In the just-identified model the AR test of beta = 0 is the reduced-form t-test."}

    # ---------------------------------------------------------------- 5. exclusion sensitivity
    gammas = np.round(np.linspace(-0.04, 0.12, 65), 5)
    sens_rows = []
    for g in gammas:
        bb = (rf_b - g) / fs_b
        a = anderson_rubin_closed_form(joint_rf_fs["rf"], joint_rf_fs["fs"], joint_rf_fs["V"], gamma=float(g))
        sens_rows.append({"gamma": float(g), "gamma_share_of_rf": float(g / rf_b), "beta": bb,
                          "ar_low": a["lower"], "ar_high": a["upper"], "ar_type": a["type"]})
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(out / "exclusion_sensitivity.csv", index=False)
    z975 = 1.959963984540054
    exclusion = {
        "gamma_breakdown_significance": float(rf_b - z975 * rf_se),
        "gamma_breakdown_significance_share_of_rf": float((rf_b - z975 * rf_se) / rf_b),
        "gamma_breakdown_sign": float(rf_b),
        "beta_at_gamma_2pp": float((rf_b - 0.02) / fs_b),
        "note": "gamma = effect of the first-round default on second-round take-up through any channel "
                "other than the village's first-round take-up rate; beta(gamma) = (RF - gamma)/FS. "
                "The AR set for beta excludes zero while gamma < RF - 1.96 SE(RF).",
    }

    # ---------------------------------------------------------------- 6. leave-one-village-out
    loo = []
    for v in sorted(df["village"].unique()):
        d = df[df["village"] != v].reset_index(drop=True)
        Wd, wn = _design(d, IV_CONTROLS)
        cl = d["address"].astype("category").cat.codes.to_numpy()
        r = tsls(d["takeup_survey"].to_numpy(float), d["pre_takeup_rate"].to_numpy(), d["default"].to_numpy(),
                 Wd, cov="CR1", clusters=cl, w_names=wn, d_name="pre_takeup_rate")
        loo.append({"dropped_village": v, "beta": r.get("pre_takeup_rate")[0], "se": r.get("pre_takeup_rate")[1],
                    "first_stage": r.first_stage.coef[0]})
    loo = pd.DataFrame(loo)
    loo.to_csv(out / "leave_one_village_out.csv", index=False)

    # ---------------------------------------------------------------- 7. heterogeneity + targeting
    X = df[HTE_COVARIATES].to_numpy(float)
    z = df["intensive"].to_numpy(float)
    e_known = df.groupby("village")["intensive"].transform("mean").clip(0.05, 0.95).to_numpy()
    groups = df["address"].to_numpy()
    ate_aipw = aipw(y, z, X, rng, k=5, known_propensity=e_known, groups=groups)

    reps = int(cfg.get("hte_repetitions", 10))
    qs = np.linspace(0.05, 1.0, 20)
    fits = [dr_learner(y, z, X, np.random.default_rng(seed + 100 + r_), k=5, inner_k=4,
                       known_propensity=e_known, groups=groups) for r_ in range(reps)]

    def _metrics(idx=None):
        ms = [foldwise_targeting(f["tau_oof"], f["scores"], f["folds"], qs, idx) for f in fits]
        return {key: np.mean([m[key] for m in ms], axis=0) for key in ms[0]}

    point = _metrics()
    phi = np.mean([f["scores"] for f in fits], axis=0)
    # best linear projection of the CATE on standardized covariates (cluster-robust): joint test
    Xs = (X - X.mean(0)) / X.std(0)
    blp = ols(phi, np.column_stack([np.ones(len(phi)), Xs]), cov="CR1", clusters=groups,
              names=["const"] + HTE_COVARIATES)
    blp_p, _ = _wald_p(blp.coef[1:], blp.cov[1:, 1:])

    # natural-village bootstrap of the held-out evaluation; priorities stay fixed because each
    # was learned on folds that exclude the units it ranks (Yadlowsky et al., 2025)
    B = int(cfg.get("bootstrap", 499))
    labels = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in labels}
    brng = np.random.default_rng(seed + 7)
    boot = []
    for _ in range(B):
        draw = brng.choice(labels, size=labels.size, replace=True)
        boot.append(_metrics(np.concatenate([idx_by[g] for g in draw])))
    boot_autoc = np.array([m["AUTOC"] for m in boot])
    boot_top50 = np.array([m["top50"] for m in boot])
    boot_toc = np.array([m["toc"] for m in boot])
    tau_avg = np.mean([f["tau_oof"] for f in fits], axis=0)

    # Fisher randomization test of the sharp null of no intensive-session effect for anyone,
    # with the honest AUTOC as statistic (intensive is re-randomized within natural villages,
    # which leaves the village-level assignment shares and hence e_known unchanged)
    n_perm = int(cfg.get("permutations", 99))
    frt_reps = int(cfg.get("permutation_repetitions", 2))
    prng = np.random.default_rng(seed + 11)
    cells = list(df.groupby("address").indices.values())
    perm_z = []
    for _ in range(n_perm):
        zp = z.copy()
        for ix in cells:
            zp[ix] = prng.permutation(z[ix])
        perm_z.append(zp)
    obs_stat = _autoc_stat(y, z, X, e_known, groups, seed, frt_reps, qs)
    perm_stats = np.array(pmap(_autoc_stat, [(y, zp, X, e_known, groups, seed, frt_reps, qs) for zp in perm_z],
                               n_jobs(cfg)))
    pd.DataFrame({"autoc": perm_stats}).to_csv(out / "autoc_permutations.csv", index=False)
    targeting = {
        "ate_aipw": {"est": ate_aipw.est, "se": ate_aipw.se},
        "autoc": float(point["AUTOC"]), "autoc_ci": np.quantile(boot_autoc, [0.025, 0.975]).tolist(),
        "autoc_se": float(boot_autoc.std(ddof=1)),
        "qini": float(point["QINI"]),
        "top50_minus_all": float(point["top50"]),
        "top50_minus_all_ci": np.quantile(boot_top50, [0.025, 0.975]).tolist(),
        "value_treat_all": float(phi.mean()),
        "value_treat_if_positive": float(point["value_if_positive"]),
        "share_positive_cate": float((tau_avg > 0).mean()),
        "cate_sd": float(np.mean([f["tau_oof"].std() for f in fits])),
        "blp_joint_p": blp_p,
        "blp": {n_: {"coef": float(c), "se": float(s)} for n_, c, s in zip(blp.names, blp.coef, blp.se)},
        "repetitions": reps, "bootstrap": B, "folds": 5, "inner_folds": 4,
        "evaluation": "nested cross-fitting; metrics within outer folds, averaged over folds and repetitions",
        "frt": {"statistic": obs_stat, "p": float((1 + np.sum(perm_stats >= obs_stat)) / (1 + n_perm)),
                "permutations": n_perm, "repetitions": frt_reps,
                "null_mean": float(perm_stats.mean()), "null_sd": float(perm_stats.std(ddof=1))},
    }
    toc_df = pd.DataFrame({"q": qs, "toc": point["toc"],
                           "lo": np.quantile(boot_toc, 0.025, axis=0), "hi": np.quantile(boot_toc, 0.975, axis=0)})
    toc_df.to_csv(out / "toc_curve.csv", index=False)

    summary = {
        "replication": replication, "balance_joint": joint, "effects": effects, "weak_iv": weak_iv,
        "exclusion": exclusion,
        "first_stage_rf_joint": {"rf": joint_rf_fs["rf"], "fs": joint_rf_fs["fs"],
                                 "cov": joint_rf_fs["V"].tolist()},
        "loo": {"beta_min": float(loo["beta"].min()), "beta_max": float(loo["beta"].max()),
                "first_stage_min": float(loo["first_stage"].min()),
                "first_stage_max": float(loo["first_stage"].max())},
        "targeting": targeting,
        "descriptives": {"takeup_mean": float(y.mean()), "share_default": float(df["default"].mean()),
                         "share_intensive": float(df["intensive"].mean()),
                         "pre_takeup_mean": float(df["pre_takeup_rate"].mean()),
                         "households_per_cluster_median": float(df.groupby("address").size().median())},
        "meta": run_metadata(cfg, time.time() - t0),
    }
    write_json(summary, out / "summary.json")
    return summary
