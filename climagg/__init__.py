"""climagg: monthly aggregation and climate indices from daily values.

Shared by NORA3_postproc, gradpop (ERA5, 20CRv3) and stone (station files), so that
model sources and observation targets use identical definitions.
"""
from . import rules
from .monthly import (CATALOGUE, DEFINITIONS, MAX_MISSING_DAYS, MonthlyVariable, compute, label_days,
                      mean_variable, month_window, sum_variable, valid_month, window_text)

__version__ = "0.1.0"

__all__ = ["rules", "CATALOGUE", "DEFINITIONS", "MAX_MISSING_DAYS", "MonthlyVariable", "compute",
           "label_days", "mean_variable", "month_window", "sum_variable", "valid_month", "window_text",
           "__version__"]
