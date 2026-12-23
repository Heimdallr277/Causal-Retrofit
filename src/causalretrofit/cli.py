"""Command-line entry point.

Examples
--------
    causalretrofit run empirical
    causalretrofit run s1 --config my_s1.yaml
    causalretrofit run all --quick     # every experiment with its small smoke-test settings
    causalretrofit build               # figures and explorer data from results/ (after `run all`)
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time

from .config import ROOT, load_config

EXPERIMENTS = {
    "empirical": ("causalretrofit.experiments.empirical", "configs/empirical.yaml"),
    "e0": ("causalretrofit.experiments.e0_validation", "configs/e0_validation.yaml"),
    "s1": ("causalretrofit.experiments.s1_interference", "configs/s1_interference.yaml"),
    "s2": ("causalretrofit.experiments.s2_peer_effects", "configs/s2_peer_effects.yaml"),
    "s3": ("causalretrofit.experiments.s3_policy", "configs/s3_policy.yaml"),
}


def run_experiment(name: str, config: str | None = None, quick: bool = False) -> None:
    module, default = EXPERIMENTS[name]
    config = config or default
    cfg = load_config(ROOT / config, quick=quick)  # an absolute config path overrides ROOT
    t0 = time.time()
    print(f"[causalretrofit] running {name} with {config}{' (quick)' if quick else ''} ...", flush=True)
    importlib.import_module(module).run(cfg)
    print(f"[causalretrofit] {name} finished in {time.time() - t0:.1f}s", flush=True)


def missing_results() -> list[str]:
    """Experiments without a saved full run in ``results/``."""
    out = {name: ROOT / load_config(ROOT / config)["output_dir"] for name, (_, config) in EXPERIMENTS.items()}
    return [name for name, path in out.items() if not any(path.glob("summary.*"))]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="causalretrofit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run an experiment")
    r.add_argument("experiment", choices=[*EXPERIMENTS, "all"])
    r.add_argument("--config", default=None, help="path to a YAML config (default: configs/<experiment>.yaml)")
    r.add_argument("--quick", action="store_true", help="apply the config's quick: overrides (small smoke test)")
    sub.add_parser("build", help="regenerate figures and explorer data from the saved results")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        if missing := missing_results():  # checked first: building replaces the figures in site/
            sys.exit(f"no saved results for {', '.join(missing)}; run `causalretrofit run all` first")
        from .viz import explorer, figures

        for name in figures.make_all(ROOT):
            print("wrote site/figures/" + name)
        explorer.export()
        return
    names = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    for n in names:
        run_experiment(n, args.config if args.experiment != "all" else None, args.quick)


if __name__ == "__main__":
    main()
