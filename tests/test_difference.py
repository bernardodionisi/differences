from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from differences import ATTgt


@pytest.fixture
def split_panel():
    # 400 units over 8 periods, cohorts 4 and 6 plus never treated, and a
    # unit-level variable that splits the units into two samples of
    # different sizes (about 30% and 70%)
    rng = np.random.default_rng(1)
    n_units, n_periods = 400, 8
    ids = np.repeat(np.arange(n_units), n_periods)
    t = np.tile(np.arange(1, n_periods + 1), n_units)
    g = rng.choice([0, 4, 6], n_units, p=[0.4, 0.3, 0.3])
    grp = (rng.random(n_units) < 0.3).astype(int)
    cohort = np.where(g[ids] == 0, np.nan, g[ids]).astype(float)
    treated = (g[ids] > 0) & (t >= g[ids])
    y = (
        rng.normal(size=n_units)[ids]
        + 0.2 * t
        + (1 + grp[ids]) * treated
        + rng.normal(size=n_units * n_periods)
    )
    df = pd.DataFrame(
        {"id": ids, "t": t, "cohort": cohort, "y": y, "grp": grp[ids].astype(str)}
    )
    return df.set_index(["id", "t"])


@pytest.mark.parametrize("agg", ["simple", "event"])
def test_sample_difference_se(split_panel, agg):
    att_gt = ATTgt(data=split_panel, cohort_column="cohort")
    att_gt.fit(formula="y", sample_split_column="grp", progress_bar=False)

    est = att_gt.aggregate(agg)
    diff = att_gt.aggregate(agg, difference=["grp = 0", "grp = 1"])

    # columns: ATT, std_error (first level index: sample name / difference)
    first = est.loc[["grp = 0"]].iloc[:, :2].to_numpy(dtype=float)
    second = est.loc[["grp = 1"]].iloc[:, :2].to_numpy(dtype=float)
    diff = diff.iloc[:, :2].to_numpy(dtype=float)

    # the two samples are disjoint sets of units, so the estimates are
    # independent: the difference has the sum of the two variances
    np.testing.assert_allclose(diff[:, 0], first[:, 0] - second[:, 0], rtol=1e-10)
    np.testing.assert_allclose(
        diff[:, 1], np.sqrt(first[:, 1] ** 2 + second[:, 1] ** 2), rtol=1e-10
    )
