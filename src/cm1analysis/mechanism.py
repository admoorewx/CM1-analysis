"""From environment to surface wind: the size of each step, per metre of line, for one run.

The chain being tested::

    updraft air -> condensate lifted -> cooling -> cold pool -> surface pressure rise
        -> low-level jet -> surface wind -> severe wind swath

:data:`STAGES` measures each step from the front-relative sums of
:mod:`cm1analysis.frontal`; :data:`EXTRAS` holds quantities that say *why* a step
is strong or weak (cooling by type, tilt, storm speed, how much of the jet
reaches the surface). Between two runs, the step whose change is much larger or
smaller than the step before it is where their chains part.

Zones, by distance from the gust front: updrafts, condensate, cooling and
downdrafts from ``near_ahead_km`` ahead to ``line_km`` behind; the cold pool
within ``line_km`` behind; wind within ``lead_km`` behind, where nearly all
severe surface wind occurs. Amounts are per metre of line.

These are associations across simulations. A step that follows the one before it
is consistent with the chain and does not prove it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .diagnostics import CP, P00, RD, G
from .frontal import COOLING_TERMS, SPECIES, Reduced
from .sections import storm_motion

DEFAULTS: dict[str, Any] = {
    "near_ahead_km": 10.0,
    "lead_km": 20.0,
    "motion_window_s": 3600.0,
}


@dataclass(frozen=True)
class Quantity:
    label: str
    units: str


STAGES: dict[str, Quantity] = {
    "air_up": Quantity("Updraft air mass flux", "10$^3$ kg m$^{-1}$ s$^{-1}$"),
    "condensate_up": Quantity("Upward condensate flux", "kg m$^{-1}$ s$^{-1}$"),
    "cooling": Quantity("Cold-pool cooling (evap., melt., subl.)", "MW m$^{-1}$"),
    "air_down": Quantity("Downdraft air mass flux (0-3 km)", "10$^3$ kg m$^{-1}$ s$^{-1}$"),
    "cold_pool_c": Quantity("Cold pool intensity C", "m s$^{-1}$"),
    "pressure_rise": Quantity("Surface pressure rise at the front", "hPa"),
    "jet": Quantity("Strongest wind in lowest 3 km", "m s$^{-1}$"),
    "sfc_wind": Quantity("Lowest-level wind", "m s$^{-1}$"),
    "severe_width": Quantity("Width of severe wind behind the front", "km"),
    "swath_rate": Quantity("Severe swath growth", "10$^3$ km$^2$ h$^{-1}$"),
}
EXTRAS: dict[str, Quantity] = {
    "cooling_evap": Quantity("Cooling by rain evaporation", "MW m$^{-1}$"),
    "cooling_melt": Quantity("Cooling by graupel and hail melting", "MW m$^{-1}$"),
    "cooling_subl": Quantity("Cooling by graupel and hail sublimation", "MW m$^{-1}$"),
    "cooling_low": Quantity("Cooling below 3 km", "MW m$^{-1}$"),
    "mp_cooling": Quantity("Net microphysical cooling (mptend < 0)", "MW m$^{-1}$"),
    "graupel_hail": Quantity("Graupel and hail mass", "10$^3$ kg m$^{-1}$"),
    "condensate_per_air": Quantity("Condensate per updraft air", "g kg$^{-1}$"),
    "cooling_per_condensate": Quantity("Cooling per condensate lifted", "MJ kg$^{-1}$"),
    "cold_pool_depth": Quantity("Cold pool depth", "km"),
    "sfc_thpert": Quantity("Lowest-level theta'", "K"),
    "wind_1km": Quantity("Wind at 1 km", "m s$^{-1}$"),
    "sfc_to_1km": Quantity("Lowest-level wind / wind at 1 km", ""),
    "stability_1km": Quantity("theta at 1 km minus lowest level", "K"),
    "eddy_down_500m": Quantity("Resolved downward eddy momentum flux at 500 m", "N m$^{-2}$"),
    "storm_speed": Quantity("Apex speed", "m s$^{-1}$"),
    "jet_minus_speed": Quantity("Strongest low-level wind minus apex speed", "m s$^{-1}$"),
    "rear_inflow": Quantity("Rear inflow, mean peak u minus apex speed 20-50 km behind", "m s$^{-1}$"),
    "rear_inflow_km": Quantity("Height of the rear inflow peak", "km"),
    "updraft_tilt_km": Quantity("Rearward shift of updraft, 1.5 to 7 km", "km"),
    "shear_over_c": Quantity("0-3 km shear / C", ""),
    "line_km": Quantity("Line length along the front", "km"),
    "span_km": Quantity("Line length, north-south", "km"),
}
QUANTITIES = STAGES | EXTRAS
PARTS = ("line", "core")
# Swath growth and storm speed belong to the whole system, not to a part of the line.


def series(r: Reduced, opt: Mapping[str, Any], part: str = "line") -> dict[str, np.ndarray]:
    """Every quantity at every output time (NaN without a front); ``part`` is the line or its core."""
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}, got {part!r}")

    def pick(name: str) -> np.ndarray:  # drops the part axis, always next to last
        a = r.data[name]
        return a.sum(axis=-2) if part == "line" else a[..., 1, :]

    lo, hi = r.edges_km[:-1], r.edges_km[1:]
    line = (lo >= 0) & (hi <= opt["line_km"])
    zone = (lo >= -opt["near_ahead_km"]) & (hi <= opt["line_km"])
    lead = (lo >= 0) & (hi <= opt["lead_km"])
    rear = (lo >= opt["lead_km"]) & (hi <= opt["line_km"])
    ahead = hi <= -opt["near_ahead_km"]
    for name, bins in (("lead_km", lead), ("the rear of the line zone", rear), ("ahead_km", ahead)):
        if not bins.any():
            raise ValueError(f"no distance bins inside {name}; check the zone options against bin_km")
    n = pick("n")
    with np.errstate(divide="ignore", invalid="ignore"):
        length_m = n[:, line].sum(axis=1) * r.cell_m2 / (opt["line_km"] * 1000.0)
        per_m = np.where(length_m > 0, r.cell_m2 / length_m, np.nan)  # sum over points -> per metre of line

        def mean(name: str, bins: np.ndarray, level: int | None = None) -> np.ndarray:
            a = pick(name) if level is None else pick(name)[:, level]
            return a[..., bins].sum(axis=-1) / (
                n[:, bins].sum(axis=-1) if a.ndim == 2 else n[:, None, bins].sum(axis=-1)
            )

        def profile(name: str) -> np.ndarray:  # (time, z), per metre of line
            return pick(name)[..., zone].sum(axis=-1) * per_m[:, None]

        def column(name: str, top_km: float = np.inf) -> np.ndarray:
            return (profile(name) * r.dz_m)[:, r.z_km <= top_km].sum(axis=1)

        near = lambda z: int(np.argmin(np.abs(r.z_km - z)))  # noqa: E731
        species = [q for q in SPECIES if f"up_{q}" in r.data]
        terms = [t for t in COOLING_TERMS if t in r.data]

        def cooling(names: Sequence[str], top_km: float = np.inf) -> np.ndarray:
            have = [column(t, top_km) for t in names if t in terms]
            return sum(have) / 1e6 if have else np.full(r.seconds.size, np.nan)

        out: dict[str, np.ndarray] = {}
        out["air_up"] = profile("air_up").max(axis=1) / 1e3
        absent = np.full(r.seconds.size, np.nan)  # for quantities whose fields were not written
        lifted = sum(profile(f"up_{q}") for q in species).max(axis=1) if species else absent
        out["condensate_up"] = lifted
        out["cooling"] = cooling(COOLING_TERMS)
        out["air_down"] = -profile("air_down")[:, r.z_km <= 3.0].min(axis=1) / 1e3
        out["cold_pool_c"] = mean("cpc", line)
        surface_p = pick("prspert")[:, 0]
        behind = surface_p[:, line] / n[:, line]
        behind = np.where(np.isfinite(behind), behind, -np.inf).max(axis=1)
        out["pressure_rise"] = (
            np.where(np.isfinite(behind), behind, np.nan) - mean("prspert", ahead, 0)
        ) / 100.0
        out["jet"] = mean("jet", lead)
        out["sfc_wind"] = mean("sfc_wind", lead)
        out["severe_width"] = pick("severe0")[:, zone].sum(axis=1) * per_m / 1000.0
        out["swath_rate"] = growth(r.seconds, r.data["swath_km2"][:, 0]) / 1e3

        out["cooling_evap"] = cooling(["cbudevp"])
        out["cooling_melt"] = cooling(["cbudmltg", "cbudmlth"])
        out["cooling_subl"] = cooling(["cbudsubg", "cbudsubh"])
        out["cooling_low"] = cooling(COOLING_TERMS, 3.0)
        out["mp_cooling"] = (
            column("mp_cooling") / 1e6 if "mp_cooling" in r.data else np.full_like(length_m, np.nan)
        )
        ice = [column(f"path_{q}") for q in ("qg", "qhl", "qh") if f"path_{q}" in r.data]
        out["graupel_hail"] = sum(ice) / 1e3 if ice else np.full_like(length_m, np.nan)
        out["condensate_per_air"] = out["condensate_up"] / out["air_up"]
        out["cooling_per_condensate"] = out["cooling"] / out["condensate_up"]
        out["cold_pool_depth"] = mean("cph", line) / 1000.0
        out["sfc_thpert"] = mean("thpert", line, 0)
        k1, k5 = near(1.0), near(0.5)
        out["wind_1km"] = mean("speed", lead, k1)
        out["sfc_to_1km"] = out["sfc_wind"] / out["wind_1km"]
        theta0 = r.base["th0"]
        out["stability_1km"] = mean("thpert", lead, k1) - mean("thpert", lead, 0) + theta0[k1] - theta0[0]
        out["eddy_down_500m"] = mean("rho_w", lead, k5) * mean("u", lead, k5) - mean("rho_w_u", lead, k5)
        speeds = storm_motion(
            [
                (t, None if np.isnan(x) else float(x))
                for t, x in zip(r.seconds, r.data["apex_x"], strict=True)
            ],
            opt["motion_window_s"],
        )
        c_x = np.array([np.nan if s is None else s for s in speeds])
        out["storm_speed"] = c_x
        out["jet_minus_speed"] = out["jet"] - c_x
        low = r.z_km <= 8.0
        inflow = mean("u", rear)[:, low] - c_x[:, None]
        peak = np.where(np.isfinite(inflow), inflow, -np.inf).argmax(axis=1)
        out["rear_inflow"] = inflow[np.arange(peak.size), peak]
        out["rear_inflow_km"] = np.where(np.isfinite(out["rear_inflow"]), r.z_km[low][peak], np.nan)
        flux = pick("air_up")[..., zone]
        center = (flux * r.centers_km[zone]).sum(axis=-1) / flux.sum(axis=-1)
        out["updraft_tilt_km"] = center[:, near(7.0)] - center[:, near(1.5)]
        out["shear_over_c"] = environment(r.base)["shear_0_3km"] / out["cold_pool_c"]
        out["line_km"] = np.where(length_m > 0, length_m / 1000.0, np.nan)
        out["span_km"] = np.where(length_m > 0, r.data["span_km"], np.nan)
    return {name: out[name] for name in QUANTITIES}


def growth(seconds: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Growth per hour over the interval ending at each time; NaN at the first."""
    out = np.full(area.shape, np.nan)
    out[1:] = np.diff(area) / (np.diff(seconds) / 3600.0)
    return out


@dataclass(frozen=True)
class Summary:
    """Period means of one run."""

    mean: dict[str, float]
    error: dict[str, float]  # standard error from hourly means: variability in time, not between storms
    hours: float  # time with a front inside the period
    covered: bool  # the output spans the whole period


def summarize(seconds: np.ndarray, values: Mapping[str, np.ndarray], period_s: Sequence[float]) -> Summary:
    start, end = (float(v) for v in period_s)
    if end <= start:
        raise ValueError(f"period_s must be [start, end] with end after start, got {list(period_s)}")
    # Interval quantities (swath growth) belong to the interval ending at each time.
    inside = (seconds > start) & (seconds <= end)
    front = inside & np.isfinite(values["line_km"])
    step = float(np.median(np.diff(seconds))) if seconds.size > 1 else 0.0
    hour = ((seconds - start - 1e-6) // 3600).astype(int)
    mean, error = {}, {}
    for name, v in values.items():
        ok = front & np.isfinite(v)
        mean[name] = float(v[ok].mean()) if ok.any() else np.nan
        blocks = [v[ok & (hour == h)].mean() for h in np.unique(hour[ok])]
        error[name] = float(np.std(blocks, ddof=1) / np.sqrt(len(blocks))) if len(blocks) > 2 else np.nan
    covered = bool(seconds.size and seconds[0] <= start + step and seconds[-1] >= end - 1.0)
    return Summary(mean, error, front.sum() * step / 3600.0, covered)


# -------------------------------------------------------------- environment
ENVIRONMENT: dict[str, Quantity] = {
    "cape": Quantity("CAPE, air from the lowest level", "J kg$^{-1}$"),
    "lapse_700_500": Quantity("700-500 hPa lapse rate", "K km$^{-1}$"),
    "lapse_3_6km": Quantity("3-6 km lapse rate", "K km$^{-1}$"),
    "qv_sfc": Quantity("Lowest-level vapor", "g kg$^{-1}$"),
    "rh_3_6km": Quantity("3-6 km relative humidity", "%"),
    "shear_0_3km": Quantity("0-3 km shear", "m s$^{-1}$"),
    "shear_0_6km": Quantity("0-6 km shear", "m s$^{-1}$"),
    "mean_wind_0_6km": Quantity("0-6 km mean wind", "m s$^{-1}$"),
    "u_sfc": Quantity("Lowest-level wind u", "m s$^{-1}$"),
}


def saturation_mixing_ratio(temp: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Over liquid water, kg/kg (Bolton 1980)."""
    es = 611.2 * np.exp(17.67 * (temp - 273.15) / (temp - 29.65))
    return 0.622 * es / np.maximum(p - es, 1.0)


def environment(base: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Parameters of the initial state."""
    z, p = base["z"], base["p0"]
    temp = base["th0"] * (p / P00) ** (RD / CP)

    def at(profile: np.ndarray, km: float) -> float:
        return float(np.interp(km, z, profile))

    def shear(km: float) -> float:
        return float(np.hypot(at(base["u0"], km) - base["u0"][0], at(base["v0"], km) - base["v0"][0]))

    def height(hpa: float) -> float:
        return float(np.interp(-hpa * 100.0, -p, z))

    z7, z5 = height(700.0), height(500.0)
    rh = 100.0 * base["qv0"] / saturation_mixing_ratio(temp, p)
    fine = np.linspace(z[0], min(6.0, z[-1]), 200)
    mid = np.linspace(3.0, 6.0, 61)
    lapse = lambda a, b: (at(temp, a) - at(temp, b)) / (b - a) if b > a else np.nan  # noqa: E731
    return {
        "cape": cape(z, p, temp, base["qv0"]),
        "lapse_700_500": lapse(z7, z5),
        "lapse_3_6km": lapse(3.0, 6.0) if z[-1] >= 6.0 else np.nan,
        "qv_sfc": 1000.0 * float(base["qv0"][0]),
        "rh_3_6km": float(np.interp(mid, z, rh).mean()) if z[-1] >= 6.0 else np.nan,
        "shear_0_3km": shear(3.0),
        "shear_0_6km": shear(6.0),
        "mean_wind_0_6km": float(
            np.hypot(np.interp(fine, z, base["u0"]), np.interp(fine, z, base["v0"])).mean()
        ),
        "u_sfc": float(base["u0"][0]),
    }


def cape(z_km: np.ndarray, p: np.ndarray, temp: np.ndarray, qv: np.ndarray) -> float:
    """Undiluted pseudoadiabatic CAPE (J/kg) of lowest-level air, with virtual temperature.

    The parcel keeps its theta and vapor to saturation, then Bolton's (1980) theta-e.
    """
    zf = np.arange(z_km[0], z_km[-1], 0.05)
    pf = np.exp(np.interp(zf, z_km, np.log(p)))
    tf, qf = np.interp(zf, z_km, temp), np.interp(zf, z_km, qv)
    e = qv[0] * p[0] / (0.622 + qv[0]) / 100.0
    if e <= 0:
        return 0.0
    t_lcl = 2840.0 / (3.5 * np.log(temp[0]) - np.log(e) - 4.805) + 55.0

    def theta_e(t: np.ndarray, pressure: np.ndarray, r: np.ndarray, lcl: np.ndarray) -> np.ndarray:
        theta = t * (P00 / pressure) ** (0.2854 * (1.0 - 0.28 * r))
        return theta * np.exp((3.376 / lcl - 0.00254) * 1000.0 * r * (1.0 + 0.81 * r))

    target = theta_e(temp[0], p[0], qv[0], t_lcl)
    lo, hi = np.full(zf.size, 150.0), np.full(zf.size, 330.0)
    for _ in range(40):
        t = 0.5 * (lo + hi)
        warm = theta_e(t, pf, saturation_mixing_ratio(t, pf), t) > target
        lo, hi = np.where(warm, lo, t), np.where(warm, t, hi)
    dry = temp[0] * (pf / p[0]) ** (RD / CP)
    moist = dry < t_lcl
    parcel = np.where(moist, 0.5 * (lo + hi), dry)
    q = np.where(moist, saturation_mixing_ratio(parcel, pf), qv[0])
    virtual = lambda t, r: t * (1.0 + 0.61 * r)  # noqa: E731
    b = G * (virtual(parcel, q) / virtual(tf, qf) - 1.0)
    return float(np.maximum(b, 0.0)[moist].sum() * 50.0)


# --------------------------------------------------------------- comparison
LINKS: tuple[tuple[str, str], ...] = (
    ("air_up", "condensate_up"),
    ("condensate_up", "cooling"),
    ("cooling", "cold_pool_c"),
    # Net microphysical cooling stands in for the terms above in runs that did not write them.
    ("air_up", "mp_cooling"),
    ("mp_cooling", "cold_pool_c"),
    ("cold_pool_c", "pressure_rise"),
    ("cold_pool_c", "jet"),
    ("jet", "sfc_wind"),
    ("sfc_wind", "severe_width"),
    ("severe_width", "swath_rate"),
)


@dataclass(frozen=True)
class Fit:
    """ln y = slope ln x + intercept across runs; slope 1 means y changes in proportion to x."""

    slope: float
    intercept: float
    rank_r: float
    n: int

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.exp(self.intercept + self.slope * np.log(x))


def fit_link(x: np.ndarray, y: np.ndarray) -> Fit | None:
    """Theil-Sen line in log space, so one run off the line does not pull it. None below 4 usable runs."""
    from scipy.stats import spearmanr, theilslopes

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < 4 or np.ptp(x[ok]) == 0:
        return None
    lx, ly = np.log(x[ok]), np.log(y[ok])
    slope = float(theilslopes(ly, lx)[0])
    rank = float(spearmanr(lx, ly)[0]) if np.ptp(ly) > 0 else np.nan
    return Fit(slope, float(np.median(ly - slope * lx)), rank, int(ok.sum()))


def duplicates(means: Mapping[str, Mapping[str, float]], names: Callable = STAGES.keys) -> dict[str, str]:
    """{run: earlier run with identical stages}: the same simulation listed twice, counted once in fits."""
    seen: dict[tuple, str] = {}
    out = {}
    for run, values in means.items():
        key = tuple(round(values[s], 9) if np.isfinite(values[s]) else None for s in names())
        if all(v is None for v in key):
            continue
        if key in seen:
            out[run] = seen[key]
        else:
            seen[key] = run
    return out
