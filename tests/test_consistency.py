"""Headline numbers quoted in README.md and site/index.html must match site/data/results.json."""

import json
import re

import pytest

from causalretrofit.config import ROOT

DATA = ROOT / "site" / "data" / "results.json"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="explorer data not exported")


@pytest.fixture(scope="module")
def data():
    return json.loads(DATA.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def k(data):
    return data["key"]


def _expected_readme(k):
    e, s1, s2, s3 = k["empirical"], k["s1"], k["s2"], k["s3"]
    m = s3["spatial_moderate_10"]
    lo, hi = -s1["dim_pv_rel_bias_range_pct"][0], -s1["dim_pv_rel_bias_range_pct"][1]
    return [
        f"{e['beta']:.3f} (SE {e['beta_se']:.3f}), first stage {e['first_stage']:.3f} "
        f"(SE {e['first_stage_se']:.3f}), N = {e['n']:,}",
        f"+{e['spillover_rf_pp']:.1f} pp (SE {e['spillover_rf_se_pp']:.1f})",
        f"+{e['direct_pp']:.1f} pp, SE {e['direct_se_pp']:.1f}",
        f"F = {e['first_stage_F']:.1f}",
        f"[{e['ar_ci'][0]:.2f}, {e['ar_ci'][1]:.2f}]",
        f"default of **{e['gamma_breakdown_sig_pp']:.1f} pp**",
        f"maximum absolute bias is {s1['dim_eate_abs_bias_max_pp']:.2f} pp",
        f"{lo:.0f}-{hi:.0f}%",
        f"**{100 * s2['null_confounded__naive_peer']['rejection_rate']:.0f}%**",
        f"**{100 * s2['information__iv_peer']['rejection_rate']:.1f}%**",
        f"{m['network']:.1f} incremental adoptions, against {m['cate']:.1f} for CATE targeting "
        f"(+{s3['network_gain_over_cate_pct']:.0f}%)",
        f"{m['random']:.1f} for random allocation and {m['oracle']:.1f}",
        f"reaches {m['direct_param']:.1f}",
        f"adds **{s3['network_vs_direct']['moderate_spatial']['diff']:.1f}**",
        f"falls to **{s3['missing_ties']['0.75__network_minus_direct_param']['value']:.1f}**",
        f"from **{100 * s3['spatial_moderate_10_low_share']['network']:.0f}% to "
        f"{100 * s3['spatial_moderate_10_low_share']['network_eq1.0']:.0f}% at a cost of {s3['equity_cost_pct_lambda1']:.1f}%",
        f"in {100 * s3['naive_picks_cate_share']:.1f}% of replications",
    ]


def test_readme_numbers_match_results(k):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    missing = [s for s in _expected_readme(k) if s not in text]
    assert not missing, f"README out of date for: {missing}"


def test_site_static_numbers_match_results(data, k):
    """Numbers in the static HTML are fallbacks for data-k bindings; they must equal the results."""
    html = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    bound = re.findall(r'data-k="([^"|]+)\|(\d+)">([^<]*)</span>', html)
    assert bound, "no data-bound numbers found"
    for key, dec, shown in bound:
        v = k
        for part in key.split("."):
            v = v[part]
        assert shown == f"{v:.{int(dec)}f}", f"{key}: page shows {shown}, results give {v:.{int(dec)}f}"
    cross = [r["cross_cluster_edge_share"] for r in data["s1"]["resolution"] if r["resolution"] == "blocks"]
    assert 100 * sum(cross) / len(cross) == pytest.approx(k["s1"]["cross_block_pct"], abs=1e-3)


def test_replication_flag(k):
    assert k["empirical"]["reproduced"] is True
