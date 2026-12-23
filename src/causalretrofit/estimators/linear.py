"""Least squares, two-stage least squares and sandwich covariance estimators.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OLSResult:
    coef: np.ndarray
    cov: np.ndarray
    resid: np.ndarray
    n: int
    k: int
    names: list[str] | None = None

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov), 0.0, None))

    def get(self, name: str) -> tuple[float, float]:
        i = self.names.index(name)
        return float(self.coef[i]), float(self.se[i])


def _sandwich(Xb: np.ndarray, resid: np.ndarray, bread: np.ndarray, cov: str,
              clusters: np.ndarray | None, leverage: np.ndarray | None) -> np.ndarray:
    n, k = Xb.shape
    if cov == "HC0":
        meat = (Xb * resid[:, None] ** 2).T @ Xb
        return bread @ meat @ bread
    if cov == "HC1":
        meat = (Xb * resid[:, None] ** 2).T @ Xb
        return bread @ meat @ bread * n / (n - k)
    if cov == "HC2":
        if leverage is None:
            raise ValueError("HC2 requires leverage")
        w = resid**2 / np.clip(1.0 - leverage, 1e-12, None)
        meat = (Xb * w[:, None]).T @ Xb
        return bread @ meat @ bread
    if cov == "CR1":
        if clusters is None:
            raise ValueError("CR1 requires clusters")
        _, inv = np.unique(clusters, return_inverse=True)
        g = inv.max() + 1
        scores = np.zeros((g, k))
        np.add.at(scores, inv, Xb * resid[:, None])
        meat = scores.T @ scores
        adj = g / (g - 1) * (n - 1) / (n - k)
        return bread @ meat @ bread * adj
    if cov == "classical":
        s2 = resid @ resid / (n - k)
        return bread * s2
    raise ValueError(f"unknown covariance type {cov!r}")


def ols(y: np.ndarray, X: np.ndarray, cov: str = "HC2", clusters: np.ndarray | None = None,
        names: list[str] | None = None) -> OLSResult:
    """OLS with robust covariance. ``X`` must already contain the intercept if desired."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    coef = XtX_inv @ X.T @ y
    resid = y - X @ coef
    lev = np.einsum("ij,jk,ik->i", X, XtX_inv, X) if cov == "HC2" else None
    V = _sandwich(X, resid, XtX_inv, cov, clusters, lev)
    return OLSResult(coef, V, resid, n, k, names)


@dataclass
class TSLSResult:
    coef: np.ndarray
    cov: np.ndarray
    names: list[str]
    n: int
    first_stage: OLSResult
    reduced_form: OLSResult

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov), 0.0, None))

    def get(self, name: str) -> tuple[float, float]:
        i = self.names.index(name)
        return float(self.coef[i]), float(self.se[i])


def tsls(y: np.ndarray, d: np.ndarray, instrument: np.ndarray, W: np.ndarray,
         cov: str = "CR1", clusters: np.ndarray | None = None,
         w_names: list[str] | None = None, d_name: str = "endog", z_name: str = "instrument") -> TSLSResult:
    """Just-identified 2SLS with one endogenous regressor and one excluded instrument.
    """
    y = np.asarray(y, float)
    d = np.asarray(d, float).reshape(-1, 1)
    zz = np.asarray(instrument, float).reshape(-1, 1)
    W = np.asarray(W, float)
    Xend = np.hstack([d, W])
    Zfull = np.hstack([zz, W])
    ZtZ_inv = np.linalg.pinv(Zfull.T @ Zfull)
    Pz_X = Zfull @ (ZtZ_inv @ (Zfull.T @ Xend))           # first-stage fitted regressors
    bread = np.linalg.pinv(Pz_X.T @ Pz_X)
    coef = bread @ Pz_X.T @ y
    resid = y - Xend @ coef
    V = _sandwich(Pz_X, resid, bread, cov, clusters, None)
    names = [d_name] + (w_names or [f"w{i}" for i in range(W.shape[1])])
    fs = ols(d.ravel(), Zfull, cov=cov, clusters=clusters, names=[z_name] + names[1:])
    rf = ols(y, Zfull, cov=cov, clusters=clusters, names=[z_name] + names[1:])
    return TSLSResult(coef, V, names, y.size, fs, rf)


def anderson_rubin_ci(y: np.ndarray, d: np.ndarray, instrument: np.ndarray, W: np.ndarray,
                      clusters: np.ndarray, grid: np.ndarray, alpha: float = 0.05) -> dict:
    """Weak-instrument-robust Anderson-Rubin confidence set by test inversion.
    """
    from scipy.stats import chi2

    crit = chi2.ppf(1 - alpha, 1)
    Z = np.column_stack([instrument, W])
    stats = np.empty(grid.size)
    for k, b0 in enumerate(grid):
        r = ols(y - b0 * d, Z, cov="CR1", clusters=clusters)
        stats[k] = (r.coef[0] / r.se[0]) ** 2
    accept = stats <= crit
    if not accept.any():
        return {"lower": np.nan, "upper": np.nan, "bounded": True, "empty": True, "stats": stats}
    lo, hi = grid[accept].min(), grid[accept].max()
    bounded = not (accept[0] or accept[-1])
    contiguous = bool(np.all(np.diff(np.flatnonzero(accept)) == 1))
    return {"lower": float(lo), "upper": float(hi), "bounded": bounded, "empty": False,
            "contiguous": contiguous, "stats": stats}


def reduced_form_first_stage(y: np.ndarray, d: np.ndarray, instrument: np.ndarray, W: np.ndarray,
                             clusters: np.ndarray) -> dict:
    """Reduced form and first stage with their joint CR1 covariance.
    """
    Z = np.column_stack([instrument, W])
    n, k = Z.shape
    ZtZ_inv = np.linalg.pinv(Z.T @ Z)
    coef_y = ZtZ_inv @ Z.T @ np.asarray(y, float)
    coef_d = ZtZ_inv @ Z.T @ np.asarray(d, float)
    e_y, e_d = y - Z @ coef_y, d - Z @ coef_d
    _, inv = np.unique(clusters, return_inverse=True)
    g = inv.max() + 1
    a = ZtZ_inv[0]                              # row of the bread for the instrument coefficient
    infl = Z @ a                                # contribution of each unit to that coefficient
    sy = np.bincount(inv, weights=infl * e_y, minlength=g)
    sd = np.bincount(inv, weights=infl * e_d, minlength=g)
    adj = g / (g - 1) * (n - 1) / (n - k)
    V = adj * np.array([[sy @ sy, sy @ sd], [sd @ sy, sd @ sd]])
    return {"rf": float(coef_y[0]), "fs": float(coef_d[0]), "V": V, "n_clusters": int(g)}


def anderson_rubin_closed_form(rf: float, fs: float, V: np.ndarray, gamma: float = 0.0,
                               alpha: float = 0.05) -> dict:
    """Anderson-Rubin confidence set for beta in the just-identified model.
    """
    from scipy.stats import norm

    c2 = norm.ppf(1 - alpha / 2) ** 2
    r = rf - gamma
    vrr, vrf, vff = V[0, 0], V[0, 1], V[1, 1]
    # (r - b fs)^2 - c2 (vrr - 2 b vrf + b^2 vff) <= 0  ->  A b^2 + B b + C <= 0
    A = fs**2 - c2 * vff
    B = -2 * r * fs + 2 * c2 * vrf
    C = r**2 - c2 * vrr
    disc = B**2 - 4 * A * C
    if A > 0:
        if disc < 0:
            return {"type": "empty", "lower": np.nan, "upper": np.nan}
        s = np.sqrt(disc)
        lo, hi = sorted(((-B - s) / (2 * A), (-B + s) / (2 * A)))
        return {"type": "bounded", "lower": float(lo), "upper": float(hi)}
    if disc < 0:
        return {"type": "real_line", "lower": -np.inf, "upper": np.inf}
    s = np.sqrt(disc)
    lo, hi = sorted(((-B - s) / (2 * A), (-B + s) / (2 * A)))
    return {"type": "union", "lower": float(lo), "upper": float(hi)}  # (-inf, lo] U [hi, inf)


#: 5% tF critical values c(F) from Lee, McCrary, Moreira & Porter (2022), Table 3, Panel A
#: (rows for first-stage F between 8.2 and 16.6, plus the plateau at F = 104.67).
TF_TABLE_5PCT = np.array([
    [8.196, 3.880], [8.473, 3.793], [8.773, 3.707], [9.098, 3.624], [9.451, 3.542],
    [9.835, 3.463], [10.253, 3.385], [10.711, 3.309], [11.214, 3.234], [11.766, 3.161],
    [12.374, 3.090], [13.048, 3.021], [13.796, 2.953], [14.631, 2.886], [15.566, 2.821],
    [16.618, 2.758],
])


def tf_critical_value(F: float) -> float:
    """5% tF critical value for the 2SLS t-ratio given the first-stage F (Lee et al., 2022).
    """
    if F >= 104.67:
        return 1.96
    f, c = TF_TABLE_5PCT[:, 0], TF_TABLE_5PCT[:, 1]
    if F < f[0] or F > f[-1]:
        return float("nan")
    return float(np.interp(F, f, c))
