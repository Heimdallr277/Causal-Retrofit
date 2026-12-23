"""Figures for the report and README, drawn from the experiment outputs in ``results/``."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from . import style as S

S.apply()

SPILLOVERS = {"none": "No spillovers", "moderate": "Moderate", "strong": "Strong"}
REGIMES = [(th, de) for de in (0.0, 0.6, 1.2) for th in (0.0, 1.5, 3.0)]


# --------------------------------------------------------------------------- helpers
def _pct_label(v):
    """Whole percent, except rates that would round to 0 or 100."""
    return f"{v:.1f}" if (0 < v < 0.5 or 99.5 <= v < 100) else f"{v:.0f}"


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def _panel(ax, letter: str, title: str) -> None:
    ax.set_title(f"{letter}   {title}" if letter else title, loc="left")


def _scenario(sc: str, tp: str) -> str:
    return f"{SPILLOVERS[sc]}, {S.TOPOLOGY_LABELS[tp].lower()}"


def _zero(ax, axis: str = "x", v: float = 0.0) -> None:
    (ax.axvline if axis == "x" else ax.axhline)(v, color=S.INK2, lw=0.9, zorder=1)


def _interval(ax, y, est, lo, hi, hue, marker="o", ms=6.5, lw=2.2, alpha=1.0, hollow=False, z=3):
    ax.plot([lo, hi], [y, y], color=S.stroke(hue), lw=lw, solid_capstyle="round", alpha=alpha, zorder=z)
    ax.plot([est], [y], marker=marker, ms=ms, mfc="white" if hollow else S.stroke(hue), mec=S.stroke(hue),
            mew=1.6, zorder=z + 1, ls="none")


def _spread_labels(ax, items, x, min_gap=11.0, fontsize=7.8, ha="left", dx=6):
    """Place labels at data-y positions near ``x`` (data), nudged apart vertically in pixels."""
    fig = ax.figure
    fig.canvas.draw()
    tr = ax.transData
    pts = sorted([(tr.transform((x, y))[1], y, t) for y, t in items])
    placed = []
    for py, _, _t in pts:
        yv = py if not placed else max(py, placed[-1] + min_gap)
        placed.append(yv)
    # shift the stack down if it overflows the axes top
    top = ax.get_window_extent().y1
    over = placed[-1] - top + 4 if placed else 0
    if over > 0:
        placed = [p - over for p in placed]
    px = tr.transform((x, 0))[0]
    for (_py, _y, t), yv in zip(pts, placed):
        xd, yd = tr.inverted().transform((px + (dx if ha == "left" else -dx), yv))
        ax.text(xd, yd, t, ha=ha, va="center", fontsize=fontsize, color=S.INK, clip_on=False)


def _place_labels(ax, pts, fontsize=7.6, avoid=()):
    """Label scatter points without overlaps: try right, left, above and below each point.

    ``pts`` are (x, y, text) in data coordinates; ``avoid`` holds extra (x, y) data points whose
    marker area must stay free (e.g. points on a line that carries its own labels).
    """
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    tr = ax.transData
    ax_box = ax.get_window_extent()
    boxes = []
    for x, y in [(p[0], p[1]) for p in pts] + list(avoid):
        px, py = tr.transform((x, y))
        boxes.append((px - 6, py - 6, px + 6, py + 6))
    for t in ax.texts:
        bb = t.get_window_extent(rend)
        boxes.append((bb.x0, bb.y0, bb.x1, bb.y1))

    def free(b):
        inside = ax_box.x0 <= b[0] and b[2] <= ax_box.x1 + 60 and ax_box.y0 <= b[1] and b[3] <= ax_box.y1
        return inside and all(b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3] for o in boxes)

    for x, y, text in sorted(pts, key=lambda r: -r[1]):
        px, py = tr.transform((x, y))
        t = ax.text(0, 0, text, fontsize=fontsize, color=S.INK)
        bb = t.get_window_extent(rend)
        w, h = bb.width, bb.height
        cands = [(px + 8, py - h / 2), (px - 8 - w, py - h / 2), (px - w / 2, py + 8), (px - w / 2, py - 8 - h),
                 (px + 8, py + 4), (px + 8, py - h - 4), (px - 8 - w, py + 4), (px - 8 - w, py - h - 4)]
        for k in range(1, 6):
            cands += [(px + 8, py - h / 2 + 11 * k), (px + 8, py - h / 2 - 11 * k)]
        for cx, cy in cands:
            b = (cx - 1, cy - 1, cx + w + 1, cy + h + 1)
            if free(b):
                break
        xd, yd = tr.inverted().transform((cx, cy))
        t.set_position((xd, yd))
        t.set_va("bottom")
        boxes.append(b)


def _read(p: Path) -> dict:
    return json.loads(p.read_text())


# --------------------------------------------------------------------------- Fig 1 causal pathways
def fig_causal_pathways(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 4.3))
    ax.set_xlim(0, 106)
    ax.set_ylim(0, 44)
    ax.axis("off")
    boxes = {}

    def box(key, x, y, w, h, title, sub, hue, dashed=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                           fc=S.fill(hue) if hue != "white" else "white", ec=S.stroke(hue) if hue != "white" else S.INK2,
                           lw=1.3, ls="--" if dashed else "-", zorder=2)
        if hue != "white":
            p.set_facecolor((*plt.matplotlib.colors.to_rgb(S.fill(hue)), 0.30))
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=9.4, fontweight="bold", color=S.INK,
                zorder=3)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.8, color=S.INK2, zorder=3)
        boxes[key] = p

    def arrow(a, b, hue, label=None, lx=0.0, ly=0.0, dashed=False, rad=0.0):
        col = S.stroke(hue) if hue != "ink" else S.INK2
        ca = boxes[a].get_x() + boxes[a].get_width() / 2, boxes[a].get_y() + boxes[a].get_height() / 2
        cb = boxes[b].get_x() + boxes[b].get_width() / 2, boxes[b].get_y() + boxes[b].get_height() / 2
        ar = FancyArrowPatch(ca, cb, patchA=boxes[a], patchB=boxes[b],
                             arrowstyle="-|>,head_length=6,head_width=3.2", mutation_scale=1, color=col, lw=1.6,
                             ls="--" if dashed else "-", connectionstyle=f"arc3,rad={rad}", zorder=1,
                             shrinkA=2, shrinkB=2)
        ax.add_patch(ar)
        if label:
            mx, my = (ca[0] + cb[0]) / 2 + lx, (ca[1] + cb[1]) / 2 + ly
            ax.text(mx, my, label, ha="center", va="center", fontsize=10.5, color=col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"), zorder=4)

    box("zi", 1, 3, 19, 7.5, "Own voucher", "zᵢ", "white")
    box("zn", 1, 19, 19, 7.5, "Contacts' vouchers", "zⱼ", "white")
    box("S", 27, 19, 19, 7.5, "Share treated", "Sᵢ", "sage")
    box("Yj", 27, 34, 19, 7.5, "Contacts adopt early", "Yⱼ⁽¹⁾", "yellow")
    box("M", 55, 34, 20, 7.5, "Adopting contacts", "Mᵢ", "yellow")
    box("Y1", 55, 3, 20, 7.5, "Year-1 adoption", "Yᵢ⁽¹⁾", "blue")
    box("Y2", 84, 34, 20, 7.5, "Year-2 adoption", "Yᵢ⁽²⁾", "yellow")
    box("Y", 84, 15, 20, 7.5, "Adoption", "Yᵢ", "white")
    box("A", 55, 18.5, 20, 7.5, "Attitude, block shock", r"Aᵢ, $\mathregular{u_b}$", "rose", dashed=True)

    arrow("zi", "Y1", "blue", "τ", ly=2.2)
    arrow("zn", "S", "sage")
    arrow("S", "Y1", "sage", "θ", lx=-1.0, ly=1.0)
    arrow("zn", "Yj", "yellow", rad=-0.18)
    arrow("Yj", "M", "yellow")
    arrow("M", "Y2", "yellow", "δ", ly=2.0)
    arrow("Y1", "Y", "ink")
    arrow("Y2", "Y", "ink")
    arrow("A", "Y1", "rose", dashed=True)
    arrow("A", "Y2", "rose", dashed=True)
    arrow("A", "M", "rose", dashed=True)

    handles = [Patch(fc=(*plt.matplotlib.colors.to_rgb(S.fill(h)), 0.45), ec=S.stroke(h), lw=1.1, label=lab,
                     ls="--" if h == "rose" else "-")
               for h, lab in (("blue", "Direct effect"), ("sage", "Information spillover"),
                              ("yellow", "Contagion"), ("rose", "Homophily and shared shocks"))]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.1), ncol=4, fontsize=8.4,
              handlelength=1.6, columnspacing=2.0)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.12)
    _save(fig, out, "fig01_causal_pathways")


# --------------------------------------------------------------------------- Fig 2-4 empirical
def fig_empirical(res: Path, out: Path) -> None:
    d = res / "empirical"
    sm = _read(d / "summary.json")
    ef, wk, rep = sm["effects"], sm["weak_iv"], sm["replication"]

    # ---- Fig 2: what randomization identifies vs what the IV adds
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 3.0), gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.62})
    fig.subplots_adjust(left=0.2, right=0.97)
    rows = [("Direct effect\n(own intensive session)", ef["direct_intensive"], "blue"),
            ("Spillover\n(village default to buy)", ef["spillover_rf"], "sage")]
    for i, (_lab, e, h) in enumerate(rows[::-1]):
        _interval(a, i, 100 * e["est"], 100 * e["ci_low"], 100 * e["ci_high"], h)
        a.text(100 * e["ci_high"] + 0.8, i, f"{100 * e['est']:+.1f} pp", va="center", fontsize=8.2, color=S.INK)
    a.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    a.set_ylim(-0.6, 1.6)
    a.set_xlim(-8, 19)
    _zero(a)
    a.grid(axis="y", visible=False)
    a.set_xlabel("Effect on take-up (pp)")
    _panel(a, "A", "Randomized effects")

    b_ = rep["beta"]
    ivs = [("Wald", wk["wald_ci"], "gray"),
           ("tF", wk["tf_ci"], "yellow"),
           ("Anderson-Rubin", wk["ar_ci"], "blue")]
    for i, (_lab, (lo, hi), h) in enumerate(ivs[::-1]):
        _interval(b, i, b_, lo, hi, h, hollow=(h != "blue"))
        b.text(hi + 0.05, i, f"[{lo:.2f}, {hi:.2f}]", va="center", fontsize=8.0, color=S.INK)
    b.set_yticks(range(len(ivs)), [r[0] for r in ivs[::-1]])
    b.set_ylim(-0.6, 2.6)
    b.set_xlim(-0.35, 2.45)
    _zero(b)
    b.grid(axis="y", visible=False)
    b.set_xlabel("2SLS estimate β")
    _panel(b, "B", "IV ratio")
    _save(fig, out, "fig02_empirical_identification")

    # ---- Fig 3: exclusion sensitivity and leave-one-village-out
    sens = pd.read_csv(d / "exclusion_sensitivity.csv")
    loo = pd.read_csv(d / "leave_one_village_out.csv").sort_values("beta").reset_index(drop=True)
    ex = sm["exclusion"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 3.4), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.28})
    g = 100 * sens.gamma
    bounded = sens.ar_type == "bounded"
    lo = np.where(bounded, sens.ar_low, np.nan)
    hi = np.where(bounded, sens.ar_high, np.nan)
    a.fill_between(g, lo, hi, color=S.BLUE, alpha=0.28, lw=0, label="95% Anderson-Rubin set")
    a.plot(g, sens.beta, color=S.BLUE_D, lw=2.0, label="β(γ)")
    gs, g0 = 100 * ex["gamma_breakdown_significance"], 100 * ex["gamma_breakdown_sign"]
    a.axvspan(gs, g.max(), color=S.ROSE, alpha=0.12, lw=0)
    for gv, txt in ((gs, f"γ = {gs:.1f}"), (g0, f"γ = {g0:.1f}")):
        a.axvline(gv, color=S.ROSE_D, lw=1.1, ls="--")
        a.text(gv + 0.25, 2.55, txt, fontsize=7.8, color=S.ROSE_D, va="top")
    _zero(a, "y")
    a.axvline(0, color=S.AXIS, lw=0.8, ls=":")
    a.set_ylim(-1.1, 2.7)
    a.set_xlim(g.min(), g.max())
    a.set_xlabel("Exclusion violation γ (pp)")
    a.set_ylabel("β")
    a.legend(loc="lower left", fontsize=7.8)
    _panel(a, "A", "Exclusion sensitivity")

    x = np.arange(len(loo))
    b.vlines(x, loo.beta - 1.96 * loo.se, loo.beta + 1.96 * loo.se, color=S.BLUE, lw=1.6, alpha=0.45)
    b.plot(x, loo.beta, "o", ms=4.2, color=S.BLUE_D)
    b.axhline(rep["beta"], color=S.INK2, lw=0.9, ls="--")
    b.text(0, rep["beta"] + 0.05, "full sample", ha="left", va="bottom", fontsize=7.6, color=S.INK2)
    _zero(b, "y")
    b.set_xticks([])
    b.set_xlim(-1, len(loo))
    b.set_xlabel("Dropped village")
    b.set_ylabel("β")
    b.grid(axis="x", visible=False)
    _panel(b, "B", "Leave one village out")
    _save(fig, out, "fig03_empirical_robustness")

    # ---- Fig 4: held-out targeting evaluation
    toc = pd.read_csv(d / "toc_curve.csv")
    perm = pd.read_csv(d / "autoc_permutations.csv")
    t = sm["targeting"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 3.3), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.28})
    q = 100 * toc.q
    a.fill_between(q, 100 * toc.lo, 100 * toc.hi, color=S.BLUE, alpha=0.25, lw=0)
    a.plot(q, 100 * toc.toc, color=S.BLUE_D, lw=2.0)
    _zero(a, "y")
    a.set_xlim(0, 100)
    a.set_xlabel("Households prioritized (%)")
    a.set_ylabel("Gain over average effect (pp)")
    _panel(a, "A", "Targeting operator characteristic")

    fr = t["frt"]
    vals = 100 * perm.autoc
    bins = np.linspace(min(vals.min(), 100 * fr["statistic"]) - 0.5, max(vals.max(), 100 * fr["statistic"]) + 0.5, 18)
    b.hist(vals, bins=bins, color=S.GRAY, alpha=0.6, edgecolor="white", lw=1.2)
    b.axvline(100 * fr["statistic"], color=S.BLUE_D, lw=2.0)
    b.text(100 * fr["statistic"] + 0.3, b.get_ylim()[1] * 0.92, f"p = {fr['p']:.2f}", fontsize=8.0,
           color=S.INK, va="top")
    b.set_xlabel("AUTOC (pp)")
    b.set_ylabel("Permutations")
    b.grid(axis="x", visible=False)
    _panel(b, "B", "Randomization test")
    _save(fig, out, "fig04_empirical_targeting")


# --------------------------------------------------------------------------- Fig 5 E0
def fig_e0(res: Path, out: Path) -> None:
    d = res / "synthetic" / "e0"
    sm = pd.read_csv(d / "summary.csv")
    sens = pd.read_csv(d / "sensitivity.csv")
    conds = [("rct", "Randomized"), ("observed", "Observed confounding"), ("limited", "Limited overlap"),
             ("unobserved", "Hidden confounding")]
    ests = ["diff_in_means", "ols_adjusted", "ipw_hajek", "aipw_crossfit"]
    markers = {"diff_in_means": "o", "ols_adjusted": "s", "ipw_hajek": "D", "aipw_crossfit": "^"}
    fig = plt.figure(figsize=(10.6, 3.9))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 0.8, 0.16, 1.05], wspace=0.1)
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1], sharey=a)
    c = fig.add_subplot(gs[3])
    ypos, ylabels = [], []
    yy = 0
    for cond, clab in conds[::-1]:
        for e in ests[::-1]:
            r = sm[(sm.condition == cond) & (sm.estimator == e)].iloc[0]
            h = S.ESTIMATOR_HUE[e]
            m = 100 * r.bias
            sd = 100 * r.sd
            a.plot([m - sd, m + sd], [yy, yy], color=S.fill(h), lw=5, alpha=0.55, solid_capstyle="butt", zorder=2)
            _interval(a, yy, m, m - 196 * r.mc_se_bias, m + 196 * r.mc_se_bias, h, marker=markers[e], ms=5.5, lw=1.6)
            cov, mcs = 100 * r.coverage, 100 * r.mc_se_coverage
            b.plot([cov - 1.96 * mcs, cov + 1.96 * mcs], [yy, yy], color=S.stroke(h), lw=1.6)
            b.plot([cov], [yy], marker=markers[e], ms=5.5, color=S.stroke(h), ls="none")
            yy += 1
        ypos.append(yy - 2.5)
        ylabels.append(clab)
        yy += 1.2
    a.set_yticks(ypos, ylabels)
    a.tick_params(axis="y", labelsize=8.4)
    a.grid(axis="y", visible=False)
    _zero(a)
    a.set_xlabel("Bias (pp)")
    _panel(a, "A", "Bias")
    b.axvline(95, color=S.INK2, lw=0.9, ls=":")
    b.set_xlim(-3, 103)
    b.tick_params(axis="y", labelleft=False)
    b.grid(axis="y", visible=False)
    b.set_xlabel("Coverage (%)")
    _panel(b, "B", "Coverage")
    for e in ests:
        g_ = sens[sens.estimator == e].sort_values("g_a")
        h = S.ESTIMATOR_HUE[e]
        c.fill_between(g_.g_a, 100 * (g_.bias - 1.96 * g_.mc_se_bias), 100 * (g_.bias + 1.96 * g_.mc_se_bias),
                       color=S.fill(h), alpha=0.35, lw=0)
        c.plot(g_.g_a, 100 * g_.bias, color=S.stroke(h), lw=1.8, marker=markers[e], ms=4.5)
    c.set_xlim(-0.05, 1.55)
    _zero(c, "y")
    c.set_xlabel("Confounding strength")
    c.set_ylabel("Bias (pp)")
    _panel(c, "C", "Hidden confounding")
    handles = [Line2D([], [], color=S.stroke(S.ESTIMATOR_HUE[e]), marker=markers[e], lw=1.6, ms=5.5,
                      label=S.ESTIMATOR_LABELS[e]) for e in ests]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.1), ncol=4, fontsize=8.0)
    fig.subplots_adjust(left=0.13)
    _save(fig, out, "fig05_e0_validation")


# --------------------------------------------------------------------------- Fig 6-8 S1
def fig_s1(res: Path, out: Path) -> None:
    d = res / "synthetic" / "s1"
    sm = pd.read_csv(d / "summary.csv")
    tr = pd.read_csv(d / "truth_summary.csv")

    # ---- Fig 6: direct versus spillover components of the per-voucher effect
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.5), sharey=True, gridspec_kw={"wspace": 0.08})
    topo = "spatial"
    ymax = 1.15 * tr[tr.topology == topo].per_voucher.max()
    for ax, de in zip(axes, (0.0, 0.6, 1.2)):
        t = tr[(tr.topology == topo) & (tr.delta == de)].sort_values("theta").reset_index(drop=True)
        dim = sm[(sm.topology == topo) & (sm.delta == de) & (sm.estimator == "diff_in_means")
                 & (sm.target == "EATE")].sort_values("theta").reset_index(drop=True)
        x = np.arange(len(t))
        spill = t.per_voucher - t.EATE
        ax.bar(x, t.EATE, width=0.56, color=S.BLUE, alpha=0.75, edgecolor=S.BLUE_D, lw=1.0)
        ax.bar(x, spill, bottom=t.EATE, width=0.56, color=S.YELLOW, alpha=0.75, edgecolor=S.YELLOW_D, lw=1.0)
        for i in range(len(t)):
            ax.plot([i + 0.38] * 2, [dim.mean_est[i] - 1.96 * dim.sd[i], dim.mean_est[i] + 1.96 * dim.sd[i]],
                    color=S.INK, lw=1.4)
            ax.plot([i + 0.38], [dim.mean_est[i]], marker="D", ms=5, color="white", mec=S.INK, mew=1.4)
            ax.text(i, t.per_voucher[i] + 0.012, f"×{t.multiplier[i]:.1f}", ha="center", va="bottom", fontsize=8.0,
                    color=S.INK, fontweight="bold")
        ax.set_xticks(x, [f"θ = {v:g}" for v in t.theta])
        ax.set_ylim(0, ymax)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Contagion δ = {de:g}", loc="left")
    axes[0].set_ylabel("Incremental adoptions per voucher")
    handles = [Patch(fc=S.BLUE, alpha=0.75, ec=S.BLUE_D, label="Direct effect"),
               Patch(fc=S.YELLOW, alpha=0.75, ec=S.YELLOW_D, label="Spillover"),
               Line2D([], [], color=S.INK, marker="D", mfc="white", ms=5, lw=1.4,
                      label="Pilot estimate")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.1), ncol=3, fontsize=8.0)
    _save(fig, out, "fig06_s1_direct_vs_spillover")

    # ---- Fig 7: estimator bias for the per-voucher effect, across topologies
    ests = [("diff_in_means_as_per_voucher", "Difference in means"),
            ("exposure_regression", "Exposure regression"),
            ("hajek_overall", "Hájek exposure"),
            ("saturation_contrast", "Randomized saturation")]
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 3.6), sharey=True, gridspec_kw={"wspace": 0.07})
    x = np.arange(len(REGIMES))
    for ax, (e, lab) in zip(axes, ests):
        h = S.ESTIMATOR_HUE[e]
        ax.axhspan(-10, 10, color=S.SAGE, alpha=0.14, lw=0)
        for i, (th, de) in enumerate(REGIMES):
            r = sm[(sm.estimator == e) & (sm.theta == th) & (sm.delta == de)]
            v = 100 * r.rel_bias
            ax.plot([i, i], [v.min(), v.max()], color=S.fill(h), lw=5, alpha=0.75, solid_capstyle="round")
            ax.plot([i], [v.median()], "o", ms=4.8, color=S.stroke(h), mec="white", mew=0.8)
        _zero(ax, "y")
        for xb in (2.5, 5.5):
            ax.axvline(xb, color=S.GRID, lw=1.0)
        ax.set_xticks(x, [f"{th:g}" for th, _ in REGIMES], fontsize=7.6)
        for j, de in enumerate((0.0, 0.6, 1.2)):
            ax.text(3 * j + 1, -0.11, f"δ = {de:g}", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=7.6, color=S.INK2, fontweight="bold")
        ax.set_xlim(-0.6, len(REGIMES) - 0.4)
        ax.grid(axis="x", visible=False)
        ax.set_title(lab, fontsize=8.9)
    axes[0].set_ylabel("Relative bias (%)")
    axes[0].set_ylim(-90, 40)
    fig.text(0.512, -0.07, "Information spillover θ", ha="center",
             fontsize=8.4, color=S.INK2)
    _save(fig, out, "fig07_s1_estimators")

    # ---- Fig 8: saturation design resolution
    rs = pd.read_csv(d / "saturation_resolution.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 3.2), gridspec_kw={"wspace": 0.3})
    for (th, de), h, mk in zip(sorted(set(zip(rs.theta, rs.delta))), ["sage", "blue"], ["o", "s"]):
        g_ = rs[(rs.theta == th) & (rs.delta == de)].sort_values("cross_cluster_edge_share")
        xs = 100 * g_.cross_cluster_edge_share
        a.errorbar(xs, 100 * g_.rel_bias, yerr=196 * g_.mc_se_rel_bias, color=S.stroke(h), marker=mk, ms=5.5,
                   capsize=0, lw=1.8, elinewidth=1.2)
        a.text(xs.iloc[-1] + 0.8, 100 * g_.rel_bias.iloc[-1], f"θ = {th:g}, δ = {de:g}", fontsize=7.8, va="center",
               color=S.INK)
        g2 = g_.sort_values("n_clusters")
        b.errorbar(g2.n_clusters, 100 * g2.coverage, yerr=196 * g2.mc_se_coverage, color=S.stroke(h), marker=mk,
                   ms=5.5, capsize=0, lw=1.8, elinewidth=1.2)
        b.text(g2.n_clusters.iloc[-1] * 1.08, 100 * g2.coverage.iloc[-1], f"θ = {th:g}, δ = {de:g}", fontsize=7.8,
               va="center", color=S.INK)
    for _, r in rs.drop_duplicates("resolution").iterrows():
        a.annotate(f"{int(r.n_clusters)} clusters", (100 * r.cross_cluster_edge_share, -3), fontsize=7.4,
                   color=S.INK2, ha="center")
    _zero(a, "y")
    a.set_ylim(-60, 4)
    a.set_xlim(rs.cross_cluster_edge_share.min() * 100 - 3, rs.cross_cluster_edge_share.max() * 100 + 12)
    a.set_xlabel("Ties crossing clusters (%)")
    a.set_ylabel("Relative bias (%)")
    _panel(a, "A", "Bias")
    b.axhline(95, color=S.INK2, lw=0.9, ls=":")
    b.set_xscale("log")
    b.set_xticks([9, 16, 50], ["9", "16", "50"])
    b.xaxis.set_minor_locator(plt.NullLocator())
    b.set_xlim(7, 90)
    b.set_ylim(60, 100)
    b.set_xlabel("Number of clusters")
    b.set_ylabel("Coverage (%)")
    _panel(b, "B", "Coverage")
    _save(fig, out, "fig08_s1_saturation_resolution")


# --------------------------------------------------------------------------- Fig 9 S2
def fig_s2(res: Path, out: Path) -> None:
    sm = pd.read_csv(res / "synthetic" / "s2" / "summary.csv")
    worlds = [("null_clean", "No spillover"), ("null_confounded", "Homophily and shocks"),
              ("information", "Information spillover"), ("contagion", "Contagion")]
    ests = ["naive_peer", "naive_peer_fe", "lagged_peer", "exposure_rf", "iv_peer"]
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 3.2), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, (w, lab) in zip(axes, worlds):
        for i, e in enumerate(ests[::-1]):
            r = sm[(sm.world == w) & (sm.estimator == e)].iloc[0]
            h = "blue" if r.effect_exists else "rose"
            v = 100 * r.rejection_rate
            ax.barh(i, v, height=0.56, color=S.fill(h), alpha=0.8, edgecolor=S.stroke(h), lw=1.0)
            ax.plot([v - 196 * r.mc_se_rejection, v + 196 * r.mc_se_rejection], [i, i], color=S.INK, lw=1.0)
            if v > 80:
                ax.text(v - 3, i, f"{_pct_label(v)}%", va="center", ha="right", fontsize=7.8, color=S.INK)
            else:
                ax.text(v + 196 * r.mc_se_rejection + 2, i, f"{_pct_label(v)}%", va="center", fontsize=7.8, color=S.INK)
        ax.axvline(5, color=S.INK2, lw=0.9, ls=":")
        ax.set_xlim(0, 104)
        ax.set_xticks([0, 50, 100])
        ax.grid(axis="y", visible=False)
        ax.set_title(lab, fontsize=8.9)
    axes[0].set_yticks(range(len(ests)), [S.PEER_LABELS[e] for e in ests[::-1]])
    fig.text(0.512, -0.02, "Rejection rate (%)",
             ha="center", fontsize=8.4, color=S.INK2)
    handles = [Patch(fc=S.ROSE, alpha=0.8, ec=S.ROSE_D, label="False positive"),
               Patch(fc=S.BLUE, alpha=0.8, ec=S.BLUE_D, label="True effect")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.12, -0.16), ncol=2, fontsize=8.0)
    _save(fig, out, "fig09_s2_peer_effects")


# --------------------------------------------------------------------------- Fig 10-14 S3
POLICY_ROWS = ["oracle", "network", "direct_param", "cate", "needs", "response", "degree", "random"]
POLICY_MARKER = {"network": "o", "direct_param": "s", "cate": "D", "degree": "^", "needs": "v", "response": "<",
                 "random": "o", "oracle": "D"}


def fig_s3(res: Path, out: Path) -> None:
    d = res / "synthetic" / "s3"
    sm = pd.read_csv(d / "summary.csv")
    pdiff = pd.read_csv(d / "paired_differences.csv")

    # ---- Fig 10: policy values at a 10% budget
    panels = [("moderate", "spatial"), ("moderate", "small_world"), ("moderate", "scale_free"), ("strong", "spatial"),
              ("none", "spatial")]
    fig, axes = plt.subplots(1, len(panels), figsize=(11.0, 3.4), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (sc, tp) in zip(axes, panels):
        g = sm[(sm.scenario == sc) & (sm.topology == tp) & (sm.budget == 0.10)].set_index("policy")
        for i, pol in enumerate(POLICY_ROWS[::-1]):
            r = g.loc[pol]
            h = S.POLICY_HUE[pol]
            _interval(ax, i, r.incremental, r.incremental - 1.96 * r.incremental_se, r.incremental + 1.96 * r.incremental_se,
                      "gray" if h == "ink" else h, marker=POLICY_MARKER[pol], ms=5.6, lw=2.0,
                      hollow=pol in ("oracle", "random", "needs", "response"))
        ref = g.loc["random"].incremental
        ax.axvline(ref, color=S.GRAY, lw=0.8, ls=":")
        ax.grid(axis="y", visible=False)
        ax.set_title(_scenario(sc, tp).replace(", ", ",\n"), fontsize=8.9)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
    axes[0].set_yticks(range(len(POLICY_ROWS)), [S.POLICY_LABELS[p] for p in POLICY_ROWS[::-1]])
    fig.text(0.512, -0.04, "Incremental adoptions",
             ha="center", fontsize=8.4, color=S.INK2)
    _save(fig, out, "fig10_s3_policy_values")

    # ---- Fig 11: decomposing the network-aware advantage (matched comparison)
    contrasts = [("network", "direct_param", "A", "Network-aware vs direct-effect model"),
                 ("direct_param", "cate", "B", "Direct-effect model vs CATE")]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.1), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (pol, ref, letter, title) in zip(axes, contrasts):
        for i, (sc, tp) in enumerate(panels[::-1]):
            r = pdiff[(pdiff.scenario == sc) & (pdiff.topology == tp) & (pdiff.budget == 0.10) & (pdiff.policy == pol)
                      & (pdiff.reference == ref)].iloc[0]
            h = S.POLICY_HUE[pol]
            _interval(ax, i, r["diff"], r.ci_low, r.ci_high, h, marker=POLICY_MARKER[pol])
            ax.text(r.ci_high + 1.2, i, f"{r['diff']:+.1f}", va="center", fontsize=7.8, color=S.INK)
        _zero(ax)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Difference in adoptions")
        _panel(ax, letter, title)
        lo, hi = ax.get_xlim()
        ax.set_xlim(min(lo, -5), hi + 6)
    axes[0].set_yticks(range(len(panels)), [_scenario(*c) for c in panels[::-1]])
    _save(fig, out, "fig11_s3_value_decomposition")

    # ---- Fig 12: missing ties
    mt = pd.read_csv(d / "missing_ties.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.2), gridspec_kw={"wspace": 0.62, "width_ratios": [1.15, 1]})
    items = []
    for pol in ["network", "direct_param", "cate", "degree"]:
        g_ = mt[mt.policy == pol].sort_values("missing_ties")
        h = S.POLICY_HUE[pol]
        x = 100 * g_.missing_ties
        a.fill_between(x, g_.incremental - 1.96 * g_.se, g_.incremental + 1.96 * g_.se, color=S.fill(h), alpha=0.25, lw=0)
        a.plot(x, g_.incremental, color=S.stroke(h), marker=POLICY_MARKER[pol], ms=5, lw=1.8)
        items.append((g_.incremental.iloc[-1], S.POLICY_LABELS[pol]))
    a.set_xlim(-2, 77)
    _spread_labels(a, items, 77, fontsize=7.8)
    a.set_xticks([0, 25, 50, 75])
    a.set_xlabel("Missing ties (%)")
    a.set_ylabel("Incremental adoptions")
    _panel(a, "A", "Policy value")
    g_ = mt[mt.policy == "network_minus_direct_param"].sort_values("missing_ties")
    x = 100 * g_.missing_ties
    b.fill_between(x, g_.incremental - 1.96 * g_.se, g_.incremental + 1.96 * g_.se, color=S.BLUE, alpha=0.25, lw=0)
    b.plot(x, g_.incremental, color=S.BLUE_D, marker="o", ms=5)
    _zero(b, "y")
    b.set_xticks([0, 25, 50, 75])
    b.set_xlabel("Missing ties (%)")
    b.set_ylabel("Difference in adoptions")
    _panel(b, "B", "Network-aware vs direct-effect model")
    _save(fig, out, "fig12_s3_missing_ties")

    # ---- Fig 13: efficiency-equity frontier
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4), gridspec_kw={"wspace": 0.25})
    for ax, (sc, tp, title) in zip(axes, [("moderate", "spatial", "Moderate spillovers"),
                                          ("none", "spatial", "No spillovers")]):
        g = sm[(sm.scenario == sc) & (sm.topology == tp) & (sm.budget == 0.10)].set_index("policy")
        path = ["network", "network_eq0.5", "network_eq1.0", "network_eq2.0"]
        xs = [100 * g.loc[p].low_share for p in path]
        ys = [g.loc[p].incremental for p in path]
        ax.plot(xs, ys, "-", color=S.BLUE_D, lw=1.6, zorder=2)
        ax.scatter(xs, ys, s=36, color=S.BLUE_D, edgecolor="white", lw=1.2, zorder=3)
        for x_, y_, lam in zip(xs, ys, ["λ = 0", "0.5", "1", "2"]):
            ax.annotate(lam, (x_, y_), textcoords="offset points", xytext=(0, -13), fontsize=7.6, color=S.BLUE_D,
                        ha="center", fontweight="bold")
        items = []
        for pol in ["direct_param", "cate", "needs", "response", "degree", "random"]:
            r = g.loc[pol]
            h = S.POLICY_HUE[pol]
            ax.scatter(100 * r.low_share, r.incremental, s=34, color=S.stroke(h), marker=POLICY_MARKER[pol],
                       edgecolor="white", lw=0.8, zorder=3)
            items.append((100 * r.low_share, r.incremental, S.POLICY_LABELS[pol]))
        ax.axvline(100 / 3, color=S.INK2, lw=0.8, ls=":")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.1 * (hi - lo))
        xlo, xhi = ax.get_xlim()
        ax.set_xlim(xlo, xhi + 0.12 * (xhi - xlo))
        _place_labels(ax, items, fontsize=7.4, avoid=list(zip(xs, ys)))
        ax.set_xlabel("Low-income share (%)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Incremental adoptions")
    _save(fig, out, "fig13_s3_equity_frontier")

    # ---- Fig 14: what a no-interference evaluation gets wrong
    ra = pd.read_csv(d / "ranking_agreement.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.5), gridspec_kw={"wspace": 0.62, "width_ratios": [1, 1]})
    g = sm[(sm.scenario == "moderate") & (sm.topology == "spatial") & (sm.budget == 0.10)].set_index("policy")
    limx, limy = g.naive_predicted.max() * 1.7, g.incremental.max() * 1.12
    m45 = min(limx, limy)
    a.plot([0, m45], [0, m45], color=S.AXIS, lw=1)
    a.text(m45 * 0.93, m45 * 0.78, "1:1", fontsize=7.6, color=S.INK2, ha="right")
    pts = []
    for pol in ["network", "direct_param", "cate", "needs", "response", "degree", "random"]:
        r = g.loc[pol]
        h = S.POLICY_HUE[pol]
        a.scatter(r.naive_predicted, r.incremental, s=40, color=S.stroke(h), marker=POLICY_MARKER[pol],
                  edgecolor="white", lw=0.8, zorder=3)
        pts.append((r.naive_predicted, r.incremental, S.POLICY_LABELS[pol]))
    a.set_xlim(0, limx)
    a.set_ylim(0, limy)
    _place_labels(a, pts, fontsize=7.3)
    a.set_xlabel("Predicted without interference")
    a.set_ylabel("True incremental adoptions")
    _panel(a, "A", "Policy value")
    cases = [("none", "spatial"), ("moderate", "spatial"), ("moderate", "small_world"), ("moderate", "scale_free"),
             ("strong", "spatial")]
    for i, (sc, tp) in enumerate(cases[::-1]):
        r = ra[(ra.scenario == sc) & (ra.topology == tp) & (ra.budget == 0.10)]
        for col, h, mk, dy in (("spearman_naive", "rose", "o", 0.14), ("spearman_network_model", "blue", "s", -0.14)):
            v = r[col]
            m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            _interval(b, i + dy, m, m - 1.96 * se, m + 1.96 * se, h, marker=mk, ms=5.2, lw=1.8)
    b.set_yticks(range(len(cases)), [_scenario(*c) for c in cases[::-1]])
    _zero(b)
    b.set_xlim(-0.6, 1.05)
    b.grid(axis="y", visible=False)
    b.set_xlabel("Rank correlation with true values")
    _panel(b, "B", "Ranking agreement")
    b.legend(handles=[Line2D([], [], color=S.ROSE_D, marker="o", lw=1.8, label="No interference"),
                      Line2D([], [], color=S.BLUE_D, marker="s", lw=1.8, label="Network model")],
             loc="upper left", fontsize=7.2, handlelength=1.3, borderaxespad=0.2)
    _save(fig, out, "fig14_s3_evaluation")


# --------------------------------------------------------------------------- Fig 15 network sandbox
def fig_network(root: Path, out: Path) -> None:
    from ..sandbox import Sandbox, logistic_noise_stream

    data = json.loads((root / "site" / "data" / "sandbox.json").read_text())
    sb = Sandbox(data, theta=1.5, delta=0.6)
    budget = 0.10 * sb.n * sb.cost.mean()
    E1, E2 = logistic_noise_stream(sb.n, 3, data["noise_seed"])
    x, y = np.array(data["x"]), np.array(data["y"])
    blocks = np.array(data["block"])
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.0), gridspec_kw={"wspace": 0.08})
    for ax, strat, title in zip(axes, ["random", "network"], ["Random allocation", "Network-aware allocation"]):
        z = sb.fill(sb.order(strat, budget), budget)
        yz = sb.outcome(z, E1[0], E2[0])
        y0 = sb.outcome(np.zeros(sb.n), E1[0], E2[0])
        for i, nb in enumerate(data["neighbors"]):
            for j in nb:
                if j > i:
                    same = blocks[i] == blocks[j]
                    ax.plot([x[i], x[j]], [y[i], y[j]], color="#C9D1D8" if same else "#EEF1F4",
                            lw=0.6 if same else 0.45, zorder=1 if same else 0)
        cls = np.where(y0, "baseline", np.where(yz & (z == 1), "direct", np.where(yz, "spillover", "none")))
        spec = {"none": ("white", S.GRAY, 18, "Does not adopt"),
                "baseline": (S.GRAY, S.GRAY_D, 26, "Adopts anyway"),
                "direct": (S.BLUE, S.BLUE_D, 46, "Voucher, adopts"),
                "spillover": (S.YELLOW, S.YELLOW_D, 46, "No voucher, adopts via neighbors")}
        for k, (fc, ec, sz, lab) in spec.items():
            m = cls == k
            ax.scatter(x[m], y[m], s=sz, color=fc, edgecolor=ec, lw=0.9, zorder=3, label=lab)
        ring = (z == 1) & (cls != "direct")
        ax.scatter(x[ring], y[ring], s=58, facecolor="none", edgecolor=S.BLUE_D, lw=1.5, zorder=4,
                   label="Voucher, does not adopt")
        ax.text(0.0, 1.0, title, transform=ax.transAxes, fontsize=10, fontweight="bold", color=S.INK, va="bottom")
        ax.set_xlim(x.min() - 0.04, x.max() + 0.04)
        ax.set_ylim(y.min() - 0.04, y.max() + 0.06)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=5, fontsize=8.0,
               handletextpad=0.3, columnspacing=1.4)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.1, top=0.85)
    _save(fig, out, "fig15_network_sandbox")


def make_all(root: Path) -> list[str]:
    res = root / "results"
    out = root / "site" / "figures"
    for p in out.glob("fig*"):
        p.unlink()
    fig_causal_pathways(out)
    fig_empirical(res, out)
    fig_e0(res, out)
    fig_s1(res, out)
    fig_s2(res, out)
    fig_s3(res, out)
    fig_network(root, out)
    return sorted(p.name for p in out.glob("*.png"))


if __name__ == "__main__":
    from causalretrofit.config import ROOT

    for name in make_all(ROOT):
        print("wrote site/figures/" + name)
