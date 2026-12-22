"""Cross-check against xclim (test-only dependency; skipped if not installed).

xclim computes ECA&D/ETCCDI indices with resampling to months ("MS"). Runs and
counts are then cut at the month boundaries, as in climagg. RX5day differs on
purpose: xclim assigns a 5-day window to the month of its last day (windows may
start in the previous month); climagg keeps only windows entirely inside the month.
"""
import numpy as np
import pytest

from climagg import CATALOGUE, compute

pd = pytest.importorskip("pandas")
xr = pytest.importorskip("xarray")
xclim = pytest.importorskip("xclim")
from xclim import indicators as xi  # noqa: E402
from xclim.core.options import set_options  # noqa: E402

T0 = 273.15


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    time = pd.date_range("2001-01-01", "2002-12-31", freq="D")
    n, npt = len(time), 6
    doy = time.dayofyear.values[:, None]
    tg = T0 + 5 - 12 * np.cos(2 * np.pi * doy / 365) + rng.normal(0, 4, (n, npt))
    tx = tg + 2 + rng.gamma(2, 2, (n, npt))
    tn = tg - 2 - rng.gamma(2, 2, (n, npt))
    rr = np.where(rng.random((n, npt)) < 0.45, rng.gamma(0.8, 8, (n, npt)), 0.0)
    rr[(time.month == 7) & (time.year == 2001), 0] = 0.0          # a dry month at point 0
    da = lambda a, units, name: xr.DataArray(a, dims=("time", "pt"), coords={"time": time},
                                             name=name, attrs={"units": units})
    return time, da(tg, "K", "tas"), da(tx, "K", "tasmax"), da(tn, "K", "tasmin"), da(rr, "mm/d", "pr")


def ours(name, time, arrays):
    var = CATALOGUE[name]
    out = []
    for (y, m), idx in pd.Series(np.arange(len(time)), index=time).groupby([time.year, time.month]):
        out.append(compute(var, {k: a[idx.values] for k, a in zip(var.inputs, arrays)}))
    return np.array(out)


def theirs(ind, **kw):
    with set_options(check_missing="skip", data_validation="log", cf_compliance="log"):
        out = ind(**kw, freq="MS")
    if isinstance(out, tuple):
        out = out[0]
    if isinstance(out, xr.Dataset):
        out = out[list(out.data_vars)[0]]
    return np.asarray(out.values, dtype=np.float64)


def test_against_xclim(data):
    time, tg, tx, tn, pr = data
    TG, TX, TN, RR = (a.values for a in (tg, tx, tn, pr))
    cases = [
        ("FD", [TN], xi.atmos.frost_days, dict(tasmin=tn)),
        ("ID", [TX], xi.atmos.ice_days, dict(tasmax=tx)),
        ("SU", [TX], xi.atmos.tx_days_above, dict(tasmax=tx, thresh="25 degC")),
        ("TXx", [TX], xi.atmos.tx_max, dict(tasmax=tx)),
        ("TXn", [TX], xi.atmos.tx_min, dict(tasmax=tx)),
        ("TNx", [TN], xi.atmos.tn_max, dict(tasmin=tn)),
        ("TNn", [TN], xi.atmos.tn_min, dict(tasmin=tn)),
        ("DTR", [TX, TN], xi.atmos.daily_temperature_range, dict(tasmax=tx, tasmin=tn)),
        ("HD17", [TG], xi.atmos.heating_degree_days, dict(tas=tg, thresh="17 degC")),
        ("CFD", [TN], xi.atmos.consecutive_frost_days, dict(tasmin=tn)),
        ("R10mm", [RR], xi.atmos.wetdays, dict(pr=pr, thresh="10 mm/d")),
        ("R1mm", [RR], xi.atmos.wetdays, dict(pr=pr, thresh="1 mm/d")),
        ("RX1day", [RR], xi.atmos.max_1day_precipitation_amount, dict(pr=pr)),
        ("PRCPTOT", [RR], xi.atmos.wet_precip_accumulation, dict(pr=pr, thresh="1 mm/d")),
        ("CDD", [RR], xi.atmos.maximum_consecutive_dry_days, dict(pr=pr, thresh="1 mm/d")),
        ("CWD", [RR], xi.atmos.maximum_consecutive_wet_days, dict(pr=pr, thresh="1 mm/d")),
    ]
    for name, arrays, ind, kw in cases:
        a = ours(name, time, arrays)
        b = theirs(ind, **kw)
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-3, err_msg=name)


def test_sdii_against_xclim(data):
    time, _, _, _, pr = data
    a = ours("SDII", time, [pr.values])
    b = theirs(xi.atmos.daily_pr_intensity, pr=pr, thresh="1 mm/d")
    wet = np.isfinite(b) & (b > 0)
    np.testing.assert_allclose(a[wet], b[wet], rtol=1e-5)
    assert a[6, 0] == 0.0                                    # dry July 2001: climagg gives 0
