# climagg

Monthly aggregation and climate indices (ECA&D / ETCCDI) from daily values.

One implementation shared by every dataset, so that model data (sources) and station
observations (targets) are aggregated with identical definitions:

* NORA3_postproc: NORA3 monthly files,
* gradpop: ERA5 and 20CRv3 monthly files,
* stone: monthly station files.

The package does arithmetic only: numpy arrays in, numpy arrays out. Reading and
writing files stays in each repo.

## Install

Python >= 3.10, numpy only. Pin a tag in every repo that uses it:

```bash
uv pip install "climagg @ git+ssh://git@github.com/cristianlussana/climagg@v0.1.0"
# or, without uv
python3 -m pip install "climagg @ git+ssh://git@github.com/cristianlussana/climagg@v0.1.0"
```

Every output file should record the version used (global attribute
`climagg_version = climagg.__version__`).

## Use

```python
import numpy as np
from climagg import CATALOGUE, compute, month_window

v = CATALOGUE["FD"]           # frost days
v.inputs, v.definition        # ("mn2t",), "1818": daily minimum temperature, 18->18 days
fd = compute(v, {"mn2t": tn}) # tn: daily values of the month, shape (ndays, ...), K, NaN = missing
month_window(v.definition, 2020, 3)   # (2020-02-29 18:00, 2020-03-31 18:00)
```

* Daily arrays hold the days whose **label** falls in the month, with time on axis 0.
  Any point dimensions follow: a grid `(ndays, ny, nx)`, stations `(ndays, nstations)`.
* `compute` returns float32, one value per point. For large grids pass
  `block=100_000`: the points are processed in blocks. On the NORA3 grid (962 196
  points, 31 days) this adds almost no memory beyond the input and takes about 0.2 s
  per variable.
* Variables outside the catalogue, such as pressure levels, are made with
  `mean_variable("z_500", "m2 s-2", "Geopotential at 500 hPa")` or `sum_variable(...)`.
  The day definition defaults to 0000.

## Day definitions

Each catalogue variable takes its daily input from one day definition. These are the
definitions of the station observations used as targets:

| Daily input | Day definition | Why |
|---|---|---|
| `t2m` (TG), `tp` (RR) and their indices | 0606: (D−1 06, D 06 UTC], label = end date | station TG and RR are 06→06 (MET Norway / NGCD) |
| `mx2t` (TX), `mn2t` (TN) and their indices | 1818: (D−1 18, D 18 UTC], label = end date | station TX and TN are 18→18 |
| everything else | 0000: calendar day | no station counterpart |

Month m = the label days 1 … last day of m. So the 0606 month runs from the last day
of m−1 at 06 UTC to the last day of m at 06 UTC (`month_window`, `window_text`).
Store the monthly value at 00 UTC on the 1st, and give each variable's window in its
metadata.

## Missing days

* `compute` applies the completeness rule: a point is NaN if any input has **more
  than 3 missing days** (`MAX_MISSING_DAYS`; `max_missing=None` turns the rule off).
  Days missing from the array count as missing when `ndays` is given.
* In a valid month, a missing day:
  * is left out of means and sums (sums are **not** rescaled);
  * never counts in a count;
  * breaks a run;
  * invalidates every 5-day window that contains it (RX5day).

## Catalogue (v0.1.0)

Thresholds: 0 °C = 273.15 K, 17 °C = 290.15 K, 25 °C = 298.15 K. Wet day = RR ≥ 1 mm.
Runs and counts are cut at the month boundaries; for CDD and CWD these are ECA&D's
"alt" versions. HD17 counts a day warmer than 17 °C as 0. SDII is 0 for a month
without wet days. RX5day uses only 5-day windows that lie entirely inside the month.

| Name | ECA&D code | Daily input | Day definition | Units | Description |
|---|---|---|---|---|---|
| `t2m` | TG | `t2m` | 0606 | K | Monthly mean of daily mean 2 metre temperature |
| `HD17` | HD17 | `t2m` | 0606 | K day | Heating degree days: sum of max(0, 17 degC - TG) |
| `tp` | RR | `tp` | 0606 | kg m-2 | Monthly total precipitation |
| `R1mm` | R1mm | `tp` | 0606 | days | Number of days with RR >= 1 mm |
| `R10mm` | R10mm | `tp` | 0606 | days | Number of days with RR >= 10 mm |
| `R20mm` | R20mm | `tp` | 0606 | days | Number of days with RR >= 20 mm |
| `RX1day` | RX1day | `tp` | 0606 | kg m-2 | Highest daily precipitation amount |
| `RX5day` | RX5day | `tp` | 0606 | kg m-2 | Highest 5-day precipitation amount (5-day windows entirely inside the month) |
| `SDII` | SDII | `tp` | 0606 | kg m-2 | Simple daily intensity index: mean precipitation on wet days (RR >= 1 mm); 0 if there is no wet day |
| `PRCPTOT` | PRCPTOT | `tp` | 0606 | kg m-2 | Total precipitation on wet days (RR >= 1 mm) |
| `CDD` | altCDD | `tp` | 0606 | days | Longest run of dry days (RR < 1 mm) within the month |
| `CWD` | altCWD | `tp` | 0606 | days | Longest run of wet days (RR >= 1 mm) within the month |
| `mx2t` | TXm | `mx2t` | 1818 | K | Monthly mean of daily maximum 2 metre temperature |
| `mn2t` | TNm | `mn2t` | 1818 | K | Monthly mean of daily minimum 2 metre temperature |
| `TXx` | TXx | `mx2t` | 1818 | K | Highest daily maximum temperature |
| `TXn` | TXn | `mx2t` | 1818 | K | Lowest daily maximum temperature |
| `TNx` | TNx | `mn2t` | 1818 | K | Highest daily minimum temperature |
| `TNn` | TNn | `mn2t` | 1818 | K | Lowest daily minimum temperature |
| `FD` | FD | `mn2t` | 1818 | days | Frost days: number of days with TN < 0 degC |
| `ID` | ID | `mx2t` | 1818 | days | Ice days: number of days with TX < 0 degC |
| `SU` | SU | `mx2t` | 1818 | days | Summer days: number of days with TX > 25 degC |
| `CFD` | CFD | `mn2t` | 1818 | days | Longest run of frost days (TN < 0 degC) within the month |
| `CSU` | CSU | `mx2t` | 1818 | days | Longest run of summer days (TX > 25 degC) within the month |
| `DTR` | DTR | `mx2t`, `mn2t` | 1818 | K | Mean diurnal temperature range (TX - TN) |
| `msl` |  | `msl` | 0000 | Pa | Monthly mean of daily mean sea level pressure |
| `sp` |  | `sp` | 0000 | Pa | Monthly mean of daily surface pressure |
| `q2m` |  | `q2m` | 0000 | kg kg-1 | Monthly mean of daily 2 metre specific humidity |
| `tcc` |  | `tcc` | 0000 | 1 | Monthly mean of daily total cloud cover |
| `tcwv` |  | `tcwv` | 0000 | kg m-2 | Monthly mean of daily total column water vapour |
| `sd` |  | `sd` | 0000 | kg m-2 | Monthly mean of daily snow water equivalent |
| `u10` |  | `u10` | 0000 | m s-1 | Monthly mean of daily 10 metre eastward wind |
| `v10` |  | `v10` | 0000 | m s-1 | Monthly mean of daily 10 metre northward wind |
| `si10` |  | `si10` | 0000 | m s-1 | Monthly mean of daily 10 metre wind speed |
| `wdir10` |  | `u10`, `v10` | 0000 | degree | Direction the monthly mean 10 metre wind blows from (clockwise from north) |
| `fg10` |  | `fg10` | 0000 | m s-1 | Monthly mean of daily maximum 10 metre wind gust |
| `fg10x` |  | `fg10` | 0000 | m s-1 | Highest daily maximum 10 metre wind gust |
| `sf` |  | `sf` | 0000 | kg m-2 | Monthly total solid precipitation |
| `ssrd` |  | `ssrd` | 0000 | J m-2 | Monthly total surface downwelling shortwave radiation |
| `strd` |  | `strd` | 0000 | J m-2 | Monthly total surface downwelling longwave radiation |
| `e` |  | `e` | 0000 | kg m-2 | Monthly total water evaporation amount (source sign convention) |
| `es` |  | `es` | 0000 | kg m-2 | Monthly total snow sublimation amount (source sign convention) |

Percentile indices (TN10p, TX90p, R95pTOT, CSDI, WSDI, …) are not included yet.

## Tests

```bash
python3 -m pytest
```

* `tests/test_rules.py` checks every rule and index on hand-made series, including
  missing days, the month windows and the catalogue.
* `tests/test_xclim.py` compares 17 indices with [xclim](https://github.com/Ouranosinc/xclim)
  on two years of synthetic daily data at monthly frequency: FD, ID, SU, TXx, TXn, TNx,
  TNn, DTR, HD17, CFD, R1mm, R10mm, RX1day, PRCPTOT, CDD, CWD and SDII. They agree.
  The test is skipped if xclim is not installed (`pip install xclim`; tested with
  xclim 1.0.2).
* RX5day differs from xclim on purpose: xclim assigns a 5-day window to the month of
  its last day, so a window may start in the previous month.

## Versions

A change to any definition gets a new tag (v0.2.0, …), and each repo adopts it
deliberately by changing its pin.
