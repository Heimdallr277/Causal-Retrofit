"""Sandbox reference implementation and quick end-to-end experiment runs."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from causalretrofit import cli, sandbox
from causalretrofit.config import ROOT, load_config
from causalretrofit.policy.allocation import MeanFieldValue, fill_budget, network_greedy


def test_mulberry32_known_values():
    g = sandbox.Mulberry32(1)
    vals = [g.next() for _ in range(3)]
    assert all(0 <= v < 1 for v in vals)
    g2 = sandbox.Mulberry32(1)
    assert vals == [g2.next() for _ in range(3)]


def test_sandbox_greedy_matches_package_greedy():
    data = sandbox.build_sandbox_data(n=120, block_size=20, seed=3)
    sb = sandbox.Sandbox(data, theta=1.5, delta=0.6)
    budget = 0.1 * sb.n * sb.cost.mean()
    z_ref = sb.fill(sb.greedy(budget), budget)
    vm = MeanFieldValue(adj=sb.A, a=sb.eta1, b=sb.tau, theta=1.5, c=sb.eta2, delta=0.6)
    z_pkg = fill_budget(network_greedy(vm, sb.cost, budget, batch=1), sb.cost, budget)
    assert np.array_equal(z_ref, z_pkg)


def test_site_sandbox_data_is_current():
    path = ROOT / "site" / "data" / "sandbox.json"
    if not path.exists():
        pytest.skip("site data not exported")
    on_disk = json.loads(path.read_text())
    fresh = sandbox.build_sandbox_data()
    for k in ("eta1", "eta2", "tau", "cost", "neighbors"):
        assert on_disk[k] == fresh[k]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_parity():
    res = subprocess.run(["node", str(ROOT / "tests/js/parity.test.mjs")], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr


def test_build_without_results_keeps_published_figures(monkeypatch):
    figures = sorted((ROOT / "site" / "figures").iterdir())
    monkeypatch.setattr(cli, "missing_results", lambda: ["s1"])
    with pytest.raises(SystemExit, match="run all"):
        cli.main(["build"])
    assert figures and sorted((ROOT / "site" / "figures").iterdir()) == figures


@pytest.mark.slow
@pytest.mark.parametrize("name", ["s1_interference", "s2_peer_effects", "s3_policy", "e0_validation"])
def test_quick_configs_run(name, tmp_path):
    import importlib

    cfg = load_config(ROOT / "configs" / f"{name}.yaml", quick=True)
    cfg["output_dir"] = str(tmp_path / name)
    importlib.import_module(f"causalretrofit.experiments.{name}").run(cfg)
    assert any(Path(cfg["output_dir"]).iterdir())
