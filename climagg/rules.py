"""Monthly rules and climate indices on daily arrays.

Every function takes daily values of ONE month as an array with time on axis 0,
shape (ndays, ...) where "..." is any number of point dimensions (a grid (y, x), a
station list (n,), ...), and returns one value per point, shape (...).

Missing days are NaN. The functions never decide whether a month has too many
missing days: that is `climagg.monthly.valid_month` (at most 3 missing days). For a
valid month a missing day
  * is left out of means and sums (sums are NOT rescaled),
  * never counts in a count (FD, R10mm, ...),
  * breaks a run (CDD, CWD, CFD, CSU),
  * makes every 5-day window that contains it invalid (RX5day).
A point whose days are all missing gives NaN.

Temperatures are in K, precipitation in kg m-2 (= mm).
"""
from __future__ import annotations

import numpy as np

T0 = 273.15          # 0 degC in K
WET_DAY = 1.0        # kg m-2: a wet day has RR >= 1 mm


def _f(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim < 1:
        raise ValueError("daily array needs time on axis 0")
    return a


def _all_missing(a: np.ndarray) -> np.ndarray:
    return np.all(np.isnan(a), axis=0)


def _out(val, a: np.ndarray) -> np.ndarray:
    """float32 result, NaN where every day is missing."""
    val = np.asarray(val, dtype=np.float64)
    return np.where(_all_missing(a), np.nan, val).astype(np.float32)


# --------------------------------------------------------------------------- basic rules
def mean(daily) -> np.ndarray:
    """Mean of the available days."""
    a = _f(daily)
    n = np.sum(~np.isnan(a), axis=0)
    s = np.nansum(a, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _out(s / n, a)


def total(daily) -> np.ndarray:
    """Sum of the available days (not rescaled for missing days)."""
    a = _f(daily)
    return _out(np.nansum(a, axis=0), a)


def maximum(daily) -> np.ndarray:
    a = _f(daily)
    with np.errstate(invalid="ignore"):
        return _out(np.nanmax(np.where(np.isnan(a), -np.inf, a), axis=0), a)


def minimum(daily) -> np.ndarray:
    a = _f(daily)
    return _out(np.nanmin(np.where(np.isnan(a), np.inf, a), axis=0), a)


def vector_direction(u_daily, v_daily) -> np.ndarray:
    """Direction the monthly mean wind blows FROM, degrees clockwise from north
    (0 = N, 90 = E), from daily eastward u and northward v. Calm (u = v = 0) -> 0."""
    u, v = mean(u_daily).astype(np.float64), mean(v_daily).astype(np.float64)
    d = np.mod(np.degrees(np.arctan2(-u, -v)), 360.0)
    return np.where(np.isnan(u) | np.isnan(v), np.nan, d).astype(np.float32)


# --------------------------------------------------------------------------- counts and runs
def count(condition: np.ndarray, daily) -> np.ndarray:
    """Number of days where `condition` (bool, same shape as daily) holds."""
    a = _f(daily)
    c = np.asarray(condition, dtype=bool) & ~np.isnan(a)
    return _out(np.sum(c, axis=0), a)


def longest_run(condition: np.ndarray, daily) -> np.ndarray:
    """Longest run of consecutive days where `condition` holds, inside the month
    (runs are cut at the month boundaries; a missing day breaks a run)."""
    a = _f(daily)
    c = np.asarray(condition, dtype=bool) & ~np.isnan(a)
    run = np.zeros(c.shape[1:], dtype=np.int32)
    best = np.zeros_like(run)
    for k in range(c.shape[0]):
        run = np.where(c[k], run + 1, 0)
        np.maximum(best, run, out=best)
    return _out(best, a)


def max_window_sum(daily, n: int) -> np.ndarray:
    """Largest sum over n consecutive days, only windows that lie entirely inside
    the month and have no missing day. NaN if there is no such window."""
    a = _f(daily)
    if a.shape[0] < n:
        return np.full(a.shape[1:], np.nan, dtype=np.float32)
    z = np.zeros((1,) + a.shape[1:])
    miss = np.isnan(a)
    c = np.cumsum(np.concatenate([z, np.where(miss, 0.0, a)], axis=0), axis=0)
    m = np.cumsum(np.concatenate([z, miss.astype(np.float64)], axis=0), axis=0)
    w = np.where(m[n:] - m[:-n] > 0, np.nan, c[n:] - c[:-n])   # windows with a missing day are invalid
    with np.errstate(invalid="ignore"):
        best = np.max(np.where(np.isnan(w), -np.inf, w), axis=0)
    return np.where(np.isfinite(best), best, np.nan).astype(np.float32)


# --------------------------------------------------------------------------- ECA&D / ETCCDI indices
# Temperature (daily TG, TX, TN in K)
def fd(tn):
    """FD: frost days, TN < 0 degC."""
    return count(_f(tn) < T0, tn)


def id_(tx):
    """ID: ice days, TX < 0 degC."""
    return count(_f(tx) < T0, tx)


def su(tx):
    """SU: summer days, TX > 25 degC."""
    return count(_f(tx) > T0 + 25.0, tx)


def cfd(tn):
    """CFD: longest run of frost days (TN < 0 degC) within the month."""
    return longest_run(_f(tn) < T0, tn)


def csu(tx):
    """CSU: longest run of summer days (TX > 25 degC) within the month."""
    return longest_run(_f(tx) > T0 + 25.0, tx)


def dtr(tx, tn):
    """DTR: mean of TX - TN of the same day (a day counts only if both exist)."""
    return mean(_f(tx) - _f(tn))


def hd17(tg):
    """HD17: heating degree days, sum of max(0, 17 degC - TG) (K day)."""
    a = _f(tg)
    return total(np.where(np.isnan(a), np.nan, np.maximum(0.0, T0 + 17.0 - a)))


# Precipitation (daily RR in kg m-2)
def r_days(rr, threshold: float):
    """Rnnmm: days with RR >= threshold."""
    return count(_f(rr) >= threshold, rr)


def rx1day(rr):
    """RX1day: highest daily RR."""
    return maximum(rr)


def rx5day(rr):
    """RX5day: highest 5-day RR sum, windows entirely inside the month."""
    return max_window_sum(rr, 5)


def prcptot(rr):
    """PRCPTOT: total RR on wet days (RR >= 1 mm)."""
    a = _f(rr)
    return total(np.where(np.isnan(a), np.nan, np.where(a >= WET_DAY, a, 0.0)))


def sdii(rr):
    """SDII: mean RR on wet days (RR >= 1 mm); 0 for a month without wet days."""
    a = _f(rr)
    wet = (a >= WET_DAY) & ~np.isnan(a)
    n = np.sum(wet, axis=0)
    s = np.sum(np.where(wet, a, 0.0), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _out(np.where(n > 0, s / np.maximum(n, 1), 0.0), a)


def cdd(rr):
    """CDD: longest run of dry days (RR < 1 mm) within the month."""
    return longest_run(_f(rr) < WET_DAY, rr)


def cwd(rr):
    """CWD: longest run of wet days (RR >= 1 mm) within the month."""
    return longest_run(_f(rr) >= WET_DAY, rr)
