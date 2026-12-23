"""Integration tests on the empirical benchmark (skipped if the data package is absent)."""

import numpy as np
import pytest

pytest.importorskip("causaldata")

from causalretrofit.data.empirical import IV_CONTROLS, load_cai2015, village_dummies  # noqa: E402
from causalretrofit.estimators.linear import tsls  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return load_cai2015(complete_cases=True)


def test_checksum_and_sample(df):
    assert len(df) == 1378
    assert df["address"].nunique() == 166
    assert df["village"].nunique() == 44


def test_reproduces_published_2sls(df):
    """Huntington-Klein (2021, ch. 19): 0.791 (0.273); first stage 0.118 (0.034); N = 1,378."""
    W = np.column_stack([np.ones(len(df)), df[IV_CONTROLS].to_numpy(float), village_dummies(df).to_numpy()])
    cl = df["address"].astype("category").cat.codes.to_numpy()
    r = tsls(df["takeup_survey"].to_numpy(float), df["pre_takeup_rate"].to_numpy(), df["default"].to_numpy(),
             W, cov="CR1", clusters=cl)
    assert round(r.coef[0], 3) == 0.791
    assert round(r.se[0], 3) == 0.273
    assert round(r.first_stage.coef[0], 3) == 0.118
    assert round(r.first_stage.se[0], 3) == 0.034


def test_default_constant_within_natural_village(df):
    assert df.groupby("address")["default"].nunique().max() == 1
    assert df.groupby("address")["pre_takeup_rate"].nunique().max() == 1


def test_endogenous_variable_is_village_level_first_round_rate(df):
    """pre_takeup_rate is the natural village's overall first-round take-up rate (Cai et al., 2015,
    Table 6), so it cannot vary between households of a village, and the default raises it."""
    v = df.groupby("address")[["pre_takeup_rate", "default"]].first()
    assert v["pre_takeup_rate"].between(0, 1).all()
    assert v.loc[v["default"] == 1, "pre_takeup_rate"].mean() > v.loc[v["default"] == 0, "pre_takeup_rate"].mean()
