"""Hand-made series for every rule and index."""
import datetime as dt

import numpy as np
import pytest

from climagg import CATALOGUE, compute, mean_variable, month_window, rules as R, valid_month

T0 = 273.15
nan = np.nan


def col(values):
    """daily series of one point, shape (ndays, 1)"""
    return np.asarray(values, dtype=np.float64)[:, None]


def v(x):
    return float(np.asarray(x).ravel()[0])


def test_basic_rules_and_missing():
    a = col([1, 2, nan, 5])
    assert v(R.mean(a)) == pytest.approx(8 / 3)
    assert v(R.total(a)) == 8                       # not rescaled
    assert v(R.maximum(a)) == 5 and v(R.minimum(a)) == 1
    allnan = col([nan, nan])
    for f in (R.mean, R.total, R.maximum, R.minimum):
        assert np.isnan(v(f(allnan)))
    assert R.mean(a).dtype == np.float32


def test_shapes_grid_and_stations():
    rng = np.random.default_rng(1)
    grid = rng.normal(size=(31, 4, 5))
    assert R.mean(grid).shape == (4, 5)
    assert R.longest_run(grid > 0, grid).shape == (4, 5)
    assert R.max_window_sum(grid, 5).shape == (4, 5)
    st = rng.normal(size=(30, 7))
    assert R.rx5day(st).shape == (7,)
    np.testing.assert_allclose(R.mean(grid), grid.mean(axis=0), rtol=1e-6)


def test_vector_direction():
    # wind from the north: v < 0
    assert v(R.vector_direction(col([0, 0]), col([-3, -5]))) == pytest.approx(0.0)
    # wind from the west: u > 0  -> 270
    assert v(R.vector_direction(col([2, 4]), col([0, 0]))) == pytest.approx(270.0)
    # 359 deg and 1 deg winds average to north, not south
    u = col([np.sin(np.radians(359)) * -1, np.sin(np.radians(1)) * -1])
    w = col([np.cos(np.radians(359)) * -1, np.cos(np.radians(1)) * -1])
    d = v(R.vector_direction(u, w))
    assert min(d, 360 - d) < 1e-3


def test_temperature_counts_and_runs():
    tn = col([T0 - 1, T0 - 2, T0 + 1, T0 - 3, T0 - 1, T0 - 1, T0])   # 0 degC is not a frost day
    assert v(R.fd(tn)) == 5
    assert v(R.cfd(tn)) == 3
    tx = col([T0 + 26, T0 + 25, T0 + 30, T0 + 31, T0 - 1])            # 25 degC is not a summer day
    assert v(R.su(tx)) == 3 and v(R.csu(tx)) == 2 and v(R.id_(tx)) == 1


def test_missing_day_breaks_runs_and_never_counts():
    tn = col([T0 - 1, T0 - 1, nan, T0 - 1, T0 - 1, T0 - 1])
    assert v(R.fd(tn)) == 5
    assert v(R.cfd(tn)) == 3


def test_dtr_and_hd17():
    tx, tn = col([T0 + 10, T0 + 12, nan]), col([T0, T0 + 4, T0])
    assert v(R.dtr(tx, tn)) == pytest.approx(9.0)                    # (10 + 8) / 2, day 3 skipped
    tg = col([T0 + 10, T0 + 20, T0 + 17, nan])
    assert v(R.hd17(tg)) == pytest.approx(7.0)                       # 7 + 0 + 0, warm day counts 0


def test_precipitation_indices():
    rr = col([0, 0.5, 1.0, 12, 25, 0, 0, 0, 3, 0.9])
    assert v(R.r_days(rr, 1.0)) == 4
    assert v(R.r_days(rr, 10.0)) == 2
    assert v(R.r_days(rr, 20.0)) == 1
    assert v(R.rx1day(rr)) == 25
    assert v(R.prcptot(rr)) == pytest.approx(41.0)                   # 0.5 and 0.9 are not wet days
    assert v(R.sdii(rr)) == pytest.approx(41.0 / 4)
    assert v(R.cwd(rr)) == 3
    assert v(R.cdd(rr)) == 3
    assert v(R.rx5day(rr)) == pytest.approx(0.5 + 1 + 12 + 25 + 0)   # days 2-6 = 38.5


def test_sdii_dry_month_is_zero():
    assert v(R.sdii(col([0, 0.2, 0.9]))) == 0.0


def test_rx5day_windows_inside_month_and_missing():
    assert np.isnan(v(R.rx5day(col([10, 10, 10, 10]))))              # no full window
    rr = col([1, 1, 1, 1, 1, 50, 1, 1, 1, 1])
    assert v(R.rx5day(rr)) == pytest.approx(54)
    rr_m = col([1, 1, 1, 1, 1, 50, nan, 1, 1, 1])
    assert v(R.rx5day(rr_m)) == pytest.approx(54)                    # windows 1-5 ... 2-6 still valid
    assert np.isnan(v(R.rx5day(col([1, 1, nan, 1, 1, 1, 1]))))         # every window holds day 3
    assert v(R.rx5day(col([1, 1, nan, 1, 1, 1, 1, 1]))) == pytest.approx(5)  # only days 4-8


def test_valid_month_and_compute():
    good = col([T0 - 1] * 27 + [nan] * 3)
    bad = col([T0 - 1] * 26 + [nan] * 4)
    both = np.concatenate([good, bad], axis=1)
    np.testing.assert_array_equal(valid_month([both]), [True, False])
    fd = compute(CATALOGUE["FD"], {"mn2t": both})
    assert fd[0] == 27 and np.isnan(fd[1])
    # days absent from the array count as missing when ndays is given
    assert not valid_month([col([1.0] * 27)], ndays=31)[0]
    assert valid_month([col([1.0] * 28)], ndays=31)[0]
    # no rule
    assert compute(CATALOGUE["FD"], {"mn2t": both}, max_missing=None)[1] == 26


def test_month_windows():
    assert month_window("0606", 2020, 3) == (dt.datetime(2020, 2, 29, 6), dt.datetime(2020, 3, 31, 6))
    assert month_window("1818", 2021, 1) == (dt.datetime(2020, 12, 31, 18), dt.datetime(2021, 1, 31, 18))
    assert month_window("0000", 2021, 12) == (dt.datetime(2021, 12, 1), dt.datetime(2022, 1, 1))


def test_catalogue():
    for name, var in CATALOGUE.items():
        assert var.definition in ("0606", "1818", "0000"), name
        assert var.units and var.long_name and var.cell_methods
    assert {CATALOGUE[n].definition for n in ("t2m", "tp", "RX5day", "SDII", "HD17")} == {"0606"}
    assert {CATALOGUE[n].definition for n in ("mx2t", "mn2t", "FD", "TNn", "DTR")} == {"1818"}
    assert CATALOGUE["msl"].definition == "0000" and CATALOGUE["wdir10"].inputs == ("u10", "v10")
    assert CATALOGUE["FD"].is_count and not CATALOGUE["t2m"].is_count
    # every catalogue variable runs on a 31-day grid
    rng = np.random.default_rng(0)
    for var in CATALOGUE.values():
        daily = {n: T0 + rng.normal(0, 5, (31, 3, 2)) for n in var.inputs}
        assert compute(var, daily).shape == (3, 2), var.name
    z = mean_variable("z_500", "m2 s-2", "Geopotential at 500 hPa")
    assert z.definition == "0000" and z.inputs == ("z_500",)


def test_block_processing_equals_whole():
    rng = np.random.default_rng(3)
    rr = np.where(rng.random((31, 7, 9)) < 0.4, rng.gamma(0.8, 8, (31, 7, 9)), 0.0)
    rr[2, 1, 1] = nan
    for name in ("RX5day", "CDD", "SDII", "tp"):
        a = compute(CATALOGUE[name], {"tp": rr})
        b = compute(CATALOGUE[name], {"tp": rr}, block=10)
        np.testing.assert_array_equal(a, b, err_msg=name)
        assert b.shape == (7, 9)
