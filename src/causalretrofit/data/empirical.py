"""Acquisition and validation of the empirical benchmark data.

Source
------
Cai, J., de Janvry, A. & Sadoulet, E. (2015). Social networks and the decision to insure.
*American Economic Journal: Applied Economics*, 7(2), 81-108.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

CAI2015_SHA256 = "406fa993a612e5786b181a703bb90d20b7eb5c509f0a83b7a522b73307cf7f06"
CAUSALDATA_VERSION = "0.1.5"

#: Variables used in the published IV specification (Huntington-Klein, 2021, ch. 19).
IV_CONTROLS = ["male", "age", "agpop", "ricearea_2010", "literacy", "intensive", "risk_averse", "disaster_prob"]
IV_COLUMNS = ["takeup_survey", "pre_takeup_rate", "default", "village", "address"] + IV_CONTROLS

VARIABLE_LABELS = {
    "takeup_survey": "Purchased weather insurance (1 = yes)",
    "pre_takeup_rate": "Overall first-round take-up rate in the natural village (endogenous, village level)",
    "default": "Natural village's first-round sessions used a default to buy (randomized, village level)",
    "intensive": "Own session was intensive information session (randomized)",
    "male": "Household head is male",
    "age": "Age of household head",
    "agpop": "Household size",
    "ricearea_2010": "Rice production area (mu)",
    "literacy": "Household head literate",
    "risk_averse": "Risk aversion score (0-1)",
    "disaster_prob": "Perceived probability of disaster next year (%)",
    "village": "Administrative village (44)",
    "address": "Natural village (166); cluster unit",
}


def _package_csv() -> Path:
    try:
        import causaldata  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without the dependency
        raise ImportError(
            "The empirical data are obtained from the 'causaldata' package: "
            f"pip install causaldata=={CAUSALDATA_VERSION}"
        ) from exc
    import causaldata

    return Path(causaldata.__file__).parent / "social_insure" / "Cai_2015.csv"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cai2015(path: str | Path | None = None, verify: bool = True, complete_cases: bool = False) -> pd.DataFrame:
    """Load the Cai et al. (2015) second-round sample.

    Parameters
    ----------
    path : optional local CSV path (defaults to the file shipped in ``causaldata``).
    verify : check the SHA-256 checksum against :data:`CAI2015_SHA256`.
    complete_cases : drop rows with missing values in the published IV specification
        (yields the N = 1,378 estimation sample).
    """
    p = Path(path) if path is not None else _package_csv()
    if not p.exists():
        raise FileNotFoundError(f"empirical data not found at {p}")
    if verify:
        digest = sha256(p)
        if digest != CAI2015_SHA256:
            raise ValueError(f"checksum mismatch for {p}: {digest} != {CAI2015_SHA256}")
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    for col in ("takeup_survey", "default", "intensive"):
        df[col] = df[col].astype(int)
    if complete_cases:
        df = df.dropna(subset=IV_COLUMNS).reset_index(drop=True)
    df["log_ricearea"] = np.log(df["ricearea_2010"])
    return df


def village_dummies(df: pd.DataFrame, col: str = "village") -> pd.DataFrame:
    """Fixed-effect dummies (first level dropped), deterministic column order."""
    return pd.get_dummies(df[col].astype(str), prefix=col, drop_first=True, dtype=float).sort_index(axis=1)
