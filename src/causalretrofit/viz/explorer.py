"""Data for the web explorer, built from the saved results.
"""

from __future__ import annotations

import json

import pandas as pd

from .. import sandbox
from ..config import ROOT, write_json

RES = ROOT / "results"
SITE = ROOT / "site"


def _records(df: pd.DataFrame, cols: list[str], digits: int = 5) -> list[dict]:
    out = df[cols].copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(digits)
    return json.loads(out.to_json(orient="records"))


def key_numbers() -> dict:
    emp = json.loads((RES / "empirical" / "summary.json").read_text())
    s1t = pd.read_csv(RES / "synthetic" / "s1" / "truth_summary.csv")
    s1 = pd.read_csv(RES / "synthetic" / "s1" / "summary.csv")
    e0 = pd.read_csv(RES / "synthetic" / "e0" / "summary.csv")
    s2 = pd.read_csv(RES / "synthetic" / "s2" / "summary.csv")
    s3 = pd.read_csv(RES / "synthetic" / "s3" / "summary.csv")
    d3 = pd.read_csv(RES / "synthetic" / "s3" / "paired_differences.csv")
    ra = pd.read_csv(RES / "synthetic" / "s3" / "ranking_agreement.csv")
    mt = pd.read_csv(RES / "synthetic" / "s3" / "missing_ties.csv")
    s1r = pd.read_csv(RES / "synthetic" / "s1" / "saturation_resolution.csv")

    def s3v(sc, tp, b, pol, col="incremental"):
        return float(s3[(s3.scenario == sc) & (s3.topology == tp) & (s3.budget == b) & (s3.policy == pol)][col].iloc[0])

    def diff(sc, tp, b, pol, ref="cate"):
        r = d3[(d3.scenario == sc) & (d3.topology == tp) & (d3.budget == b) & (d3.policy == pol) & (d3.reference == ref)]
        return {"diff": float(r["diff"].iloc[0]), "ci": [float(r.ci_low.iloc[0]), float(r.ci_high.iloc[0])]}

    dim_pv = s1[(s1.estimator == "diff_in_means_as_per_voucher")]
    dim_eate = s1[(s1.estimator == "diff_in_means")]
    spill = dim_pv[(dim_pv.theta > 0) | (dim_pv.delta > 0)]
    multipliers = s1t[(s1t.theta > 0) | (s1t.delta > 0)]["multiplier"]
    sat_sp = s1[(s1.estimator == "saturation_contrast") & (s1.topology == "spatial")]
    hj = s1[(s1.estimator == "hajek_overall")]
    sat_sw = s1[(s1.estimator == "saturation_contrast") & (s1.topology == "small_world") & ((s1.theta > 0) | (s1.delta > 0))]
    k = {
        "empirical": {
            "beta": emp["replication"]["beta"], "beta_se": emp["replication"]["beta_se"],
            "first_stage": emp["replication"]["first_stage"], "first_stage_se": emp["replication"]["first_stage_se"],
            "n": emp["replication"]["n"], "n_clusters": emp["replication"]["n_clusters"],
            "reproduced": emp["replication"]["reproduced"],
            "spillover_rf_pp": 100 * emp["effects"]["spillover_rf"]["est"],
            "spillover_rf_se_pp": 100 * emp["effects"]["spillover_rf"]["se"],
            "direct_pp": 100 * emp["effects"]["direct_intensive"]["est"],
            "direct_se_pp": 100 * emp["effects"]["direct_intensive"]["se"],
            "control_mean_pct": 100 * emp["effects"]["control_mean_takeup"],
            "first_stage_F": emp["weak_iv"]["first_stage_F_cluster"],
            "ar_ci": emp["weak_iv"]["ar_ci"], "wald_ci": emp["weak_iv"]["wald_ci"],
            "tf_ci": emp["weak_iv"]["tf_ci"], "tf_critical_value": emp["weak_iv"]["tf_critical_value"],
            "t_ratio": emp["weak_iv"]["t_ratio"], "ar_p_zero": emp["weak_iv"]["ar_p_zero"],
            "gamma_breakdown_sig_pp": 100 * emp["exclusion"]["gamma_breakdown_significance"],
            "gamma_breakdown_sig_share": emp["exclusion"]["gamma_breakdown_significance_share_of_rf"],
            "gamma_breakdown_sign_pp": 100 * emp["exclusion"]["gamma_breakdown_sign"],
            "autoc_pp": 100 * emp["targeting"]["autoc"], "autoc_ci_pp": [100 * v for v in emp["targeting"]["autoc_ci"]],
            "frt_p": emp["targeting"]["frt"]["p"], "frt_permutations": emp["targeting"]["frt"]["permutations"],
            "ate_intensive_aipw_pp": 100 * emp["targeting"]["ate_aipw"]["est"],
            "balance_default_p": emp["balance_joint"]["default"]["wald_p"],
            "balance_intensive_p": emp["balance_joint"]["intensive"]["wald_p"],
            "loo_beta_range": [emp["loo"]["beta_min"], emp["loo"]["beta_max"]],
            "blp_joint_p": emp["targeting"]["blp_joint_p"],
            "top50_minus_all_pp": 100 * emp["targeting"]["top50_minus_all"],
            "top50_ci_pp": [100 * v for v in emp["targeting"]["top50_minus_all_ci"]],
            "cate_sd_pp": 100 * emp["targeting"]["cate_sd"],
            "takeup_mean_pct": 100 * emp["descriptives"]["takeup_mean"],
        },
        "e0": {r.condition + "__" + r.estimator: {"bias_pp": 100 * r.bias, "mc_se_bias_pp": 100 * r.mc_se_bias,
                                                 "coverage": r.coverage, "mc_se_coverage": r.mc_se_coverage}
               for r in e0.itertuples()},
        "s1": {
            "dim_eate_abs_bias_max_pp": float(100 * dim_eate.bias.abs().max()),
            "dim_eate_abs_bias_z_max": float(dim_eate.bias_z.abs().max()),
            "dim_eate_share_within_2mcse": float((dim_eate.bias_z.abs() <= 2).mean()),
            "dim_eate_cells": int(len(dim_eate)),
            "mc_se_coverage_typical": float(dim_eate.mc_se_coverage.median()),
            "cross_block_pct": float(100 * s1r.loc[s1r.resolution == "blocks", "cross_cluster_edge_share"].mean()),
            "dim_eate_coverage_range": [float(dim_eate.coverage.min()), float(dim_eate.coverage.max())],
            "dim_pv_rel_bias_range_pct": [float(100 * spill.rel_bias.max()), float(100 * spill.rel_bias.min())],
            "multiplier_range": [float(multipliers.min()), float(multipliers.max())],
            "saturation_spatial_rel_bias_range_pct": [float(100 * sat_sp.rel_bias.max()), float(100 * sat_sp.rel_bias.min())],
            "saturation_small_world_rel_bias_range_pct": [float(100 * sat_sw.rel_bias.max()), float(100 * sat_sw.rel_bias.min())],
            "hajek_theta_only_abs_rel_bias_max_pct": float(100 * hj[(hj.delta == 0)].rel_bias.abs().max()),
            "hajek_strong_contagion_rel_bias_range_pct": [float(100 * hj[hj.delta == 1.2].rel_bias.max()),
                                                          float(100 * hj[hj.delta == 1.2].rel_bias.min())],
        },
        "s2": {r.world + "__" + r.estimator: {"rejection_rate": r.rejection_rate, "mean_est": r.mean_est}
               for r in s2.itertuples()},
        "s3": {
            "spatial_moderate_10": {p: s3v("moderate", "spatial", 0.10, p) for p in
                                    ["random", "needs", "response", "cate", "degree", "network", "oracle",
                                     "network_eq1.0", "direct_param"]},
            "spatial_moderate_10_low_share": {p: s3v("moderate", "spatial", 0.10, p, "low_share") for p in
                                              ["cate", "needs", "network", "network_eq1.0", "random"]},
            "network_vs_cate": {f"{sc}_{tp}_{b}": diff(sc, tp, b, "network") for sc, tp in
                                [("moderate", "spatial"), ("moderate", "small_world"), ("moderate", "scale_free"),
                                 ("none", "spatial"), ("strong", "spatial")] for b in (0.05, 0.10, 0.20)},
            "degree_vs_cate_scale_free_10": diff("moderate", "scale_free", 0.10, "degree"),
            "network_vs_direct": {f"{sc}_{tp}": diff(sc, tp, 0.10, "network", "direct_param") for sc, tp in
                                  [("moderate", "spatial"), ("moderate", "small_world"), ("moderate", "scale_free"),
                                   ("none", "spatial"), ("strong", "spatial")]},
            "direct_vs_cate": {f"{sc}_{tp}": diff(sc, tp, 0.10, "direct_param") for sc, tp in
                               [("moderate", "spatial"), ("moderate", "small_world"), ("moderate", "scale_free"),
                                ("none", "spatial"), ("strong", "spatial")]},
            "missing_ties": {f"{r.missing_ties:g}__{r.policy}": {"value": float(r.incremental), "se": float(r.se)}
                             for r in mt.itertuples()},
            "naive_picks_cate_share": float((ra.best_naive == "cate").mean()),
            "spearman_naive": {f"{sc}_{tp}": float(g.spearman_naive.mean())
                               for (sc, tp), g in ra[ra.budget == 0.10].groupby(["scenario", "topology"])},
            "spearman_network_model": {f"{sc}_{tp}": float(g.spearman_network_model.mean())
                                       for (sc, tp), g in ra[ra.budget == 0.10].groupby(["scenario", "topology"])},
        },
    }
    m = k["s3"]["spatial_moderate_10"]
    k["s3"]["network_gain_over_cate_pct"] = 100 * (m["network"] / m["cate"] - 1)
    k["s3"]["equity_cost_pct_lambda1"] = 100 * (1 - m["network_eq1.0"] / m["network"])
    return k


def site_payload() -> dict:
    emp = json.loads((RES / "empirical" / "summary.json").read_text())
    sens = pd.read_csv(RES / "empirical" / "exclusion_sensitivity.csv")
    toc = pd.read_csv(RES / "empirical" / "toc_curve.csv")
    loo = pd.read_csv(RES / "empirical" / "leave_one_village_out.csv")
    perm = pd.read_csv(RES / "empirical" / "autoc_permutations.csv")
    e0 = pd.read_csv(RES / "synthetic" / "e0" / "summary.csv")
    e0s = pd.read_csv(RES / "synthetic" / "e0" / "sensitivity.csv")
    e0c = pd.read_csv(RES / "synthetic" / "e0" / "cate_summary.csv")
    s1 = pd.read_csv(RES / "synthetic" / "s1" / "summary.csv")
    s1t = pd.read_csv(RES / "synthetic" / "s1" / "truth_summary.csv")
    s1r = pd.read_csv(RES / "synthetic" / "s1" / "saturation_resolution.csv")
    s2 = pd.read_csv(RES / "synthetic" / "s2" / "summary.csv")
    s3 = pd.read_csv(RES / "synthetic" / "s3" / "summary.csv")
    return {
        "empirical": {
            "replication": emp["replication"], "effects": emp["effects"], "weak_iv": emp["weak_iv"],
            "exclusion": emp["exclusion"], "targeting": {k: v for k, v in emp["targeting"].items() if k != "blp"},
            "descriptives": emp["descriptives"], "balance_joint": emp["balance_joint"], "loo": emp["loo"],
            "sensitivity": _records(sens, ["gamma", "beta", "ar_low", "ar_high"]),
            "loo_fits": _records(loo, ["dropped_village", "beta", "se"]),
            "permutations": _records(perm, ["autoc"]),
            "toc": _records(toc, ["q", "toc", "lo", "hi"]),
        },
        "e0": {"summary": _records(e0, ["condition", "estimator", "truth", "bias", "mc_se_bias", "sd", "coverage",
                                        "mc_se_coverage", "rmse"]),
               "sensitivity": _records(e0s, ["g_a", "estimator", "bias", "mc_se_bias", "coverage"]),
               "cate": _records(e0c, ["condition", "learner", "pehe", "sd_true"])},
        "s1": {"summary": _records(s1, ["topology", "theta", "delta", "design", "estimator", "target", "truth",
                                        "mean_est", "bias", "rel_bias", "mc_se_rel_bias", "sd", "rmse", "coverage",
                                        "mc_se_coverage"]),
               "truth": _records(s1t, ["topology", "theta", "delta", "baseline_rate", "EATE", "per_voucher", "SE0",
                                       "multiplier"]),
               "resolution": _records(s1r, ["theta", "delta", "resolution", "n_clusters", "cross_cluster_edge_share",
                                            "rel_bias", "mc_se_rel_bias", "coverage", "mc_se_coverage"])},
        "s2": _records(s2, ["world", "estimator", "mean_est", "sd_est", "rejection_rate", "mc_se_rejection",
                            "effect_exists"]),
        "s3": _records(s3, ["scenario", "topology", "budget", "policy", "incremental", "incremental_se",
                            "incremental_low", "low_share", "spill_share", "eur_per_adoption", "naive_predicted",
                            "network_model_predicted", "n_treated"]),
        "s3_diffs": _records(pd.read_csv(RES / "synthetic" / "s3" / "paired_differences.csv").query("budget == 0.1"),
                             ["scenario", "topology", "policy", "reference", "diff", "ci_low", "ci_high"]),
        "s3_missing": _records(pd.read_csv(RES / "synthetic" / "s3" / "missing_ties.csv"),
                               ["missing_ties", "policy", "incremental", "se"]),
        "key": key_numbers(),
    }


def export() -> None:
    write_json(site_payload(), SITE / "data" / "results.json")
    sandbox.export(SITE / "data", ROOT / "tests" / "js" / "parity_fixture.json")
    print("wrote site/data/results.json, site/data/sandbox.json, tests/js/parity_fixture.json")


if __name__ == "__main__":
    export()
