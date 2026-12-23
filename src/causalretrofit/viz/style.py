"""Shared visual identity for figures and the web explorer.
"""

from __future__ import annotations

import matplotlib as mpl
from matplotlib import font_manager

# fills and darker strokes of the same hues
BLUE, SAGE, YELLOW, ROSE = "#6D8FA8", "#8FA99B", "#DCC184", "#B88C82"
BLUE_D, SAGE_D, YELLOW_D, ROSE_D = "#4C7795", "#5B7A6A", "#886E2C", "#966257"
GRAY, GRAY_D, GRAY_L = "#A7B0B8", "#6B7682", "#D9DEE3"
INK, INK2, GRID, AXIS = "#1E2A33", "#55636F", "#E6EAEE", "#B9C2CB"
SURFACE, PAGE = "#FFFFFF", "#F4F6F8"
FILL_ALPHA = 0.45

HUES = {"blue": (BLUE, BLUE_D), "sage": (SAGE, SAGE_D), "yellow": (YELLOW, YELLOW_D), "rose": (ROSE, ROSE_D),
        "gray": (GRAY, GRAY_D)}
DIVERGING = [ROSE_D, ROSE, "#EFE7E4", "#F4F6F8", "#E3EAF0", BLUE, BLUE_D]

ESTIMATOR_HUE = {
    "diff_in_means": "rose", "ols_adjusted": "yellow", "ipw_hajek": "sage", "aipw_crossfit": "blue",
    "lin_adjusted": "gray", "exposure_regression": "yellow", "hajek_overall": "sage", "saturation_contrast": "blue",
    "diff_in_means_as_per_voucher": "rose",
}
ESTIMATOR_LABELS = {
    "diff_in_means": "Difference in means", "lin_adjusted": "Lin regression adjustment",
    "ols_adjusted": "Additive OLS adjustment", "ipw_hajek": "IPW (Hájek)", "aipw_crossfit": "Cross-fitted AIPW",
    "exposure_regression": "Linear exposure regression", "hajek_overall": "Hájek 1-hop exposure",
    "saturation_contrast": "Randomized saturation", "diff_in_means_as_per_voucher": "Difference in means",
    "lin_adjusted_as_per_voucher": "Lin adjustment",
}
POLICY_HUE = {
    "network": "blue", "direct_param": "sage", "cate": "yellow", "degree": "rose",
    "needs": "gray", "response": "gray", "random": "gray", "oracle": "ink",
}
POLICY_LABELS = {
    "oracle": "Oracle", "network": "Network-aware", "direct_param": "Direct-effect model", "cate": "CATE",
    "needs": "Needs-based", "response": "Response", "degree": "Degree", "random": "Random",
}
PEER_LABELS = {
    "naive_peer": "Peer regression", "naive_peer_fe": "Peer regression, block FE", "lagged_peer": "Lagged peer regression",
    "exposure_rf": "Contacts' vouchers", "iv_peer": "IV",
}
TOPOLOGY_LABELS = {"spatial": "Spatial blocks", "sbm": "Stochastic block model",
                   "small_world": "Small world", "scale_free": "Scale-free", "erdos_renyi": "Erdős-Rényi"}


def fill(hue: str) -> str:
    return INK if hue == "ink" else HUES[hue][0]


def stroke(hue: str) -> str:
    return INK if hue == "ink" else HUES[hue][1]


def _font() -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Public Sans", "Inter", "Source Sans 3", "DejaVu Sans"):
        if cand in names:
            return cand
    return "sans-serif"


def apply() -> None:
    mpl.rcParams.update({
        "font.family": _font(),
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 8,
        "axes.titlecolor": INK,
        "axes.labelsize": 8.8,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 4,
        "ytick.major.pad": 4,
        "legend.frameon": False,
        "legend.fontsize": 8.2,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": 220,
        "figure.dpi": 110,
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "lines.solid_capstyle": "round",
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
