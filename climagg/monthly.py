"""Monthly variables: catalogue, completeness rule, month windows.

A monthly variable is computed from the daily values of the days whose LABEL falls
in the month, taken from one day definition:

  definition  daily window of label day D     monthly window of month m
  0606        (D-1 06 UTC, D 06 UTC]          (last day of m-1 06 UTC, last day of m 06 UTC]
  1818        (D-1 18 UTC, D 18 UTC]          (last day of m-1 18 UTC, last day of m 18 UTC]
  0000        (D 00 UTC, D+1 00 UTC]          (1st of m 00 UTC, 1st of m+1 00 UTC]

The catalogue fixes, for every monthly variable, the daily input(s) and the day
definition: daily t2m and tp (and their indices) from 0606, mx2t and mn2t (and their
indices) from 1818 -- the definitions of the station observations (TG, RR: 06->06;
TX, TN: 18->18) -- and every other variable from 0000 (calendar month).

Usage (one month, any points):
    from climagg import CATALOGUE, compute
    v = CATALOGUE["FD"]                   # v.inputs == ("mn2t",), v.definition == "1818"
    fd = compute(v, {"mn2t": tn_daily})   # tn_daily: (ndays, ...) in K, NaN = missing

Variables not in the catalogue (pressure levels, extra fields) are made with
`mean_variable` / `sum_variable`.
"""
from __future__ import annotations

import calendar
import datetime as dt
from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np

from . import rules as R

MAX_MISSING_DAYS = 3

# definition -> end of the daily window relative to label day D 00 UTC
DEFINITIONS = {
    "0606": dt.timedelta(hours=6),
    "1818": dt.timedelta(hours=18),
    "0000": dt.timedelta(hours=24),
}


@dataclass(frozen=True)
class MonthlyVariable:
    name: str
    func: Callable
    inputs: tuple            # daily variable names, in the order func takes them
    definition: str          # day definition of the daily inputs
    units: str
    long_name: str
    cell_methods: str
    kind: str                # "mean", "sum", "extreme", "count", "direction", "index"
    eca_code: str = ""       # ECA&D / ETCCDI code, if any
    attrs: dict = field(default_factory=dict)

    @property
    def is_count(self) -> bool:
        """Whole numbers of days (counts and runs): store exactly."""
        return self.kind == "count"


def compute(var: MonthlyVariable, daily: Mapping[str, np.ndarray],
            max_missing: int | None = MAX_MISSING_DAYS, ndays: int | None = None,
            block: int | None = None) -> np.ndarray:
    """Monthly value of `var` from the daily arrays (ndays, ...) of one month.

    `daily` maps each name in var.inputs to the daily values of the label days of the
    month, from definition var.definition, NaN for missing days. Points with more
    than `max_missing` missing days in any input are NaN (None = no rule). `ndays`
    = days of the month, if the arrays hold only the days that exist. `block` =
    number of points per block (the point dimensions are flattened and processed in
    blocks, to limit memory on large grids; None = all at once).
    """
    arrays = [np.asarray(daily[n]) for n in var.inputs]
    if block is not None:
        shape = arrays[0].shape[1:]
        flat = [a.reshape(a.shape[0], -1) for a in arrays]
        npt = flat[0].shape[1]
        out = np.empty(npt, dtype=np.float32)
        for i in range(0, npt, block):
            part = {n: a[:, i:i + block] for n, a in zip(var.inputs, flat)}
            out[i:i + block] = compute(var, part, max_missing, ndays, None)
        return out.reshape(shape)
    out = var.func(*arrays)
    if max_missing is not None:
        ok = valid_month(arrays, max_missing, ndays)
        out = np.where(ok, out, np.nan).astype(np.float32)
    return out


def valid_month(arrays, max_missing: int = MAX_MISSING_DAYS, ndays: int | None = None) -> np.ndarray:
    """True where every input has at most `max_missing` missing days (NaN, or days
    absent from the array when `ndays` is given)."""
    ok = None
    for a in arrays:
        a = np.asarray(a)
        miss = np.sum(np.isnan(a), axis=0) + (0 if ndays is None else ndays - a.shape[0])
        o = miss <= max_missing
        ok = o if ok is None else (ok & o)
    return ok


def label_days(year: int, month: int) -> list:
    """The label days of a month (the same for every definition)."""
    return [dt.date(year, month, d) for d in range(1, calendar.monthrange(year, month)[1] + 1)]


def month_window(definition: str, year: int, month: int) -> tuple:
    """(start, end) of the monthly window, as naive UTC datetimes."""
    days = label_days(year, month)
    end_off = DEFINITIONS[definition]
    first = dt.datetime(days[0].year, days[0].month, days[0].day)
    last = dt.datetime(days[-1].year, days[-1].month, days[-1].day)
    return first + end_off - dt.timedelta(days=1), last + end_off


def window_text(definition: str) -> str:
    return {"0606": "(last day of the previous month 06 UTC, last day of the month 06 UTC]",
            "1818": "(last day of the previous month 18 UTC, last day of the month 18 UTC]",
            "0000": "(first day of the month 00 UTC, first day of the next month 00 UTC]"}[definition]


def mean_variable(name: str, units: str, long_name: str, definition: str = "0000",
                  daily_name: str | None = None) -> MonthlyVariable:
    """Monthly mean of a daily variable (e.g. pressure-level fields)."""
    return MonthlyVariable(name, R.mean, (daily_name or name,), definition, units,
                           f"Monthly mean of daily {long_name[0].lower()}{long_name[1:]}",
                           "time: mean (mean of the daily values of the month)", "mean")


def sum_variable(name: str, units: str, long_name: str, definition: str = "0000",
                 daily_name: str | None = None) -> MonthlyVariable:
    """Monthly sum of a daily variable."""
    return MonthlyVariable(name, R.total, (daily_name or name,), definition, units,
                           f"Monthly total of daily {long_name[0].lower()}{long_name[1:]}",
                           "time: sum (sum of the daily values of the month)", "sum")


def _v(name, func, inputs, definition, units, long_name, cell_methods, kind, eca=""):
    return MonthlyVariable(name, func, tuple(inputs), definition, units, long_name, cell_methods, kind, eca)


_DAYS = "days"
_CM_MEAN = "time: mean (mean of the daily values of the month)"
_CM_SUM = "time: sum (sum of the daily values of the month)"

_LIST = [
    # ---- 0606: daily mean temperature and precipitation (station TG, RR are 06->06)
    _v("t2m", R.mean, ["t2m"], "0606", "K", "Monthly mean of daily mean 2 metre temperature", _CM_MEAN, "mean", "TG"),
    _v("HD17", R.hd17, ["t2m"], "0606", "K day", "Heating degree days: sum of max(0, 17 degC - TG)",
       "time: sum", "index", "HD17"),
    _v("tp", R.total, ["tp"], "0606", "kg m-2", "Monthly total precipitation", _CM_SUM, "sum", "RR"),
    _v("R1mm", lambda rr: R.r_days(rr, 1.0), ["tp"], "0606", _DAYS, "Number of days with RR >= 1 mm",
       "time: sum (count of days)", "count", "R1mm"),
    _v("R10mm", lambda rr: R.r_days(rr, 10.0), ["tp"], "0606", _DAYS, "Number of days with RR >= 10 mm",
       "time: sum (count of days)", "count", "R10mm"),
    _v("R20mm", lambda rr: R.r_days(rr, 20.0), ["tp"], "0606", _DAYS, "Number of days with RR >= 20 mm",
       "time: sum (count of days)", "count", "R20mm"),
    _v("RX1day", R.rx1day, ["tp"], "0606", "kg m-2", "Highest daily precipitation amount",
       "time: maximum", "extreme", "RX1day"),
    _v("RX5day", R.rx5day, ["tp"], "0606", "kg m-2",
       "Highest 5-day precipitation amount (5-day windows entirely inside the month)",
       "time: maximum (of 5-day sums)", "extreme", "RX5day"),
    _v("SDII", R.sdii, ["tp"], "0606", "kg m-2", "Simple daily intensity index: mean precipitation on wet "
       "days (RR >= 1 mm); 0 if there is no wet day", "time: mean (over wet days)", "index", "SDII"),
    _v("PRCPTOT", R.prcptot, ["tp"], "0606", "kg m-2", "Total precipitation on wet days (RR >= 1 mm)",
       "time: sum (over wet days)", "sum", "PRCPTOT"),
    _v("CDD", R.cdd, ["tp"], "0606", _DAYS, "Longest run of dry days (RR < 1 mm) within the month",
       "time: maximum (run length)", "count", "altCDD"),
    _v("CWD", R.cwd, ["tp"], "0606", _DAYS, "Longest run of wet days (RR >= 1 mm) within the month",
       "time: maximum (run length)", "count", "altCWD"),
    # ---- 1818: daily maximum and minimum temperature (station TX, TN are 18->18)
    _v("mx2t", R.mean, ["mx2t"], "1818", "K", "Monthly mean of daily maximum 2 metre temperature", _CM_MEAN,
       "mean", "TXm"),
    _v("mn2t", R.mean, ["mn2t"], "1818", "K", "Monthly mean of daily minimum 2 metre temperature", _CM_MEAN,
       "mean", "TNm"),
    _v("TXx", R.maximum, ["mx2t"], "1818", "K", "Highest daily maximum temperature", "time: maximum",
       "extreme", "TXx"),
    _v("TXn", R.minimum, ["mx2t"], "1818", "K", "Lowest daily maximum temperature", "time: minimum",
       "extreme", "TXn"),
    _v("TNx", R.maximum, ["mn2t"], "1818", "K", "Highest daily minimum temperature", "time: maximum",
       "extreme", "TNx"),
    _v("TNn", R.minimum, ["mn2t"], "1818", "K", "Lowest daily minimum temperature", "time: minimum",
       "extreme", "TNn"),
    _v("FD", R.fd, ["mn2t"], "1818", _DAYS, "Frost days: number of days with TN < 0 degC",
       "time: sum (count of days)", "count", "FD"),
    _v("ID", R.id_, ["mx2t"], "1818", _DAYS, "Ice days: number of days with TX < 0 degC",
       "time: sum (count of days)", "count", "ID"),
    _v("SU", R.su, ["mx2t"], "1818", _DAYS, "Summer days: number of days with TX > 25 degC",
       "time: sum (count of days)", "count", "SU"),
    _v("CFD", R.cfd, ["mn2t"], "1818", _DAYS, "Longest run of frost days (TN < 0 degC) within the month",
       "time: maximum (run length)", "count", "CFD"),
    _v("CSU", R.csu, ["mx2t"], "1818", _DAYS, "Longest run of summer days (TX > 25 degC) within the month",
       "time: maximum (run length)", "count", "CSU"),
    _v("DTR", R.dtr, ["mx2t", "mn2t"], "1818", "K", "Mean diurnal temperature range (TX - TN)", _CM_MEAN,
       "index", "DTR"),
    # ---- 0000: everything else (calendar month)
    _v("msl", R.mean, ["msl"], "0000", "Pa", "Monthly mean of daily mean sea level pressure", _CM_MEAN, "mean"),
    _v("sp", R.mean, ["sp"], "0000", "Pa", "Monthly mean of daily surface pressure", _CM_MEAN, "mean"),
    _v("q2m", R.mean, ["q2m"], "0000", "kg kg-1", "Monthly mean of daily 2 metre specific humidity", _CM_MEAN,
       "mean"),
    _v("tcc", R.mean, ["tcc"], "0000", "1", "Monthly mean of daily total cloud cover", _CM_MEAN, "mean"),
    _v("tcwv", R.mean, ["tcwv"], "0000", "kg m-2", "Monthly mean of daily total column water vapour",
       _CM_MEAN, "mean"),
    _v("sd", R.mean, ["sd"], "0000", "kg m-2", "Monthly mean of daily snow water equivalent", _CM_MEAN, "mean"),
    _v("u10", R.mean, ["u10"], "0000", "m s-1", "Monthly mean of daily 10 metre eastward wind", _CM_MEAN, "mean"),
    _v("v10", R.mean, ["v10"], "0000", "m s-1", "Monthly mean of daily 10 metre northward wind", _CM_MEAN, "mean"),
    _v("si10", R.mean, ["si10"], "0000", "m s-1", "Monthly mean of daily 10 metre wind speed", _CM_MEAN, "mean"),
    _v("wdir10", R.vector_direction, ["u10", "v10"], "0000", "degree",
       "Direction the monthly mean 10 metre wind blows from (clockwise from north)",
       "time: mean (direction of the monthly mean u10, v10)", "direction"),
    _v("fg10", R.mean, ["fg10"], "0000", "m s-1", "Monthly mean of daily maximum 10 metre wind gust", _CM_MEAN,
       "mean"),
    _v("fg10x", R.maximum, ["fg10"], "0000", "m s-1", "Highest daily maximum 10 metre wind gust",
       "time: maximum", "extreme"),
    _v("sf", R.total, ["sf"], "0000", "kg m-2", "Monthly total solid precipitation", _CM_SUM, "sum"),
    _v("ssrd", R.total, ["ssrd"], "0000", "J m-2", "Monthly total surface downwelling shortwave radiation",
       _CM_SUM, "sum"),
    _v("strd", R.total, ["strd"], "0000", "J m-2", "Monthly total surface downwelling longwave radiation",
       _CM_SUM, "sum"),
    _v("e", R.total, ["e"], "0000", "kg m-2", "Monthly total water evaporation amount (source sign convention)",
       _CM_SUM, "sum"),
    _v("es", R.total, ["es"], "0000", "kg m-2", "Monthly total snow sublimation amount (source sign convention)",
       _CM_SUM, "sum"),
]

CATALOGUE: dict = {v.name: v for v in _LIST}
if len(CATALOGUE) != len(_LIST):
    raise RuntimeError("duplicate names in the climagg catalogue")
