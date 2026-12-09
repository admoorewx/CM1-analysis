"""Timeseries of domain-reduced and storm-following quantities.

Ported from the legacy ``statistics/derecho_timeseries.py`` (the four
domain extremes), plus three metrics from the momentum-transport papers:

- ``system_speed``: the system speed c_x, placed and fit exactly as for the
  cross sections (:mod:`cm1analysis.sections`, settings from the
  ``cross_section`` config block).
- ``severe_coverage``: grid cells with low-level wind above ``severe_mps``
  (50 kt) as a percentage of the storm area (composite reflectivity above
  ``storm_dbz``), Mahoney and Lackmann (2011, section 4a).
- ``cold_pool_wind``: the mean, over the leading ``lead_extent_km`` behind the
  gust front and across the section band, of each column's maximum zonal wind
  below ``lead_depth_km``; Mahoney et al. (2009, Fig. 7) compare it with the
  system speed. Needs a full 3-D read of u per time.

Section means (``flux_up_<q>``, ``flux_down_<q>``, ``cooling_<term>``, each
also ``_total``) average over exactly the slice the cross-section plots draw:
the placed window, the band of rows across the line and the levels up to the
``cross_section`` ``top_km``. Points are weighted by their layer thickness, so
the stretched vertical grid does not overweight the lowest levels. The
hydrometeor mass flux is rho q w (g m-2 s-1, transport by the air motion only,
as in ``hydrometeor_flux_section``); its upward and downward parts are the
positive and negative values summed over the slice and divided by every point
in it, so upward + downward is the net mean flux. Cooling is minus the mean of
CM1's ``cbud*`` terms, in K h-1 (positive cools). ``section_fluxes`` and
``section_cooling`` draw them for one run, ``compare_section_*`` for every run
of an experiment.

All metrics are computed in one pass per run, reading each field once, and
shared by every timeseries plot. They are also saved per output file under
``<output_dir>/.cache/series`` (``--no-cache`` turns this off), so later jobs,
such as each experiment group that compares against the control run, and a job
resubmitted after running out of time, reuse them instead of reading the files
again. Changing the run's files, the metric options or the metric code starts
a fresh cache. Each figure is written with a CSV of its
values. Times come from the files' own ``time`` variable. ``extent_km``
restricts the domain reductions (not the storm-following metrics).
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .. import diagnostics
from .. import sections as sections_module
from ..io import CM1File
from ..pipeline import ExperimentContext, Frame, RunContext, RunInput, window_for
from ..registry import Category, Scope, category_options, common_options, register, satisfied
from ..sections import PLACEMENT_KEYS, Placement, Section, placements
from ._common import SPECIES_NAMES
from .cross_section import COOLING_TERMS

log = logging.getLogger(__name__)
TIMESERIES = Category.TIMESERIES

DEFAULT_METRICS = [
    "max_sws",
    "max_wind",
    "min_thpert",
    "max_sus",
    "system_speed",
    "severe_coverage",
    "cold_pool_wind",
]
common_options(
    TIMESERIES,
    {
        "extent_km": None,
        "metrics": DEFAULT_METRICS,
        "severe_mps": 25.7,  # 50 kt, the NWS severe criterion used by Mahoney and Lackmann (2011)
        "storm_dbz": 30.0,  # storm area for severe_coverage
        "lead_extent_km": 40.0,  # cold_pool_wind: leading part of the cold pool
        "lead_depth_km": 3.0,
    },
)


@dataclass(frozen=True)
class Metric:
    title: str
    ylabel: str
    requires: tuple  # each a raw field, a derived quantity, or a tuple of alternatives
    compute: Callable[[Frame, Placement | None, Mapping[str, Any]], float]
    placed: bool = False  # needs the storm-following section placement


def _nanmax(a: np.ndarray) -> float:
    return float(np.nanmax(a)) if np.isfinite(a).any() else float("nan")


def _nanmin(a: np.ndarray) -> float:
    return float(np.nanmin(a)) if np.isfinite(a).any() else float("nan")


def _severe_coverage(f: Frame, _place, opt) -> float:
    storm = np.count_nonzero(f.read("cref") > opt["storm_dbz"])
    if storm == 0:
        return float("nan")
    return 100.0 * np.count_nonzero(f.wind().speed > opt["severe_mps"]) / storm


def _system_speed(_f, place: Placement, _opt) -> float:
    return float("nan") if place.storm_u is None else place.storm_u


def _cold_pool_wind(f: Frame, place: Placement, opt) -> float:
    gx = place.gust_x_km
    if gx is None:
        return float("nan")
    sec = Section(f.cm1, place, opt["lead_depth_km"], opt["section"]["average_km"])
    cols = (sec.x >= gx - opt["lead_extent_km"]) & (sec.x <= gx)
    rows = sec.z <= opt["lead_depth_km"]
    if not cols.any() or not rows.any():
        return float("nan")
    u = sec.u_band()[rows][:, :, cols]  # (nz, nrows, ncols)
    return float(np.nanmean(np.nanmax(u, axis=0)))


METRICS: dict[str, Metric] = {
    "max_sws": Metric(
        "Maximum wind speed on the {lowest} since previous output (CM1 sws)",
        "Wind speed (m s$^{-1}$)",
        ("sws",),
        lambda f, p, o: _nanmax(f.read("sws")),
    ),
    "max_wind": Metric(
        "Maximum {wind} wind speed",
        "Wind speed (m s$^{-1}$)",
        ("low_level_wind",),
        lambda f, p, o: _nanmax(f.wind().speed),
    ),
    "min_thpert": Metric(
        r"Minimum $\theta'$ on the {lowest}",
        r"$\theta'$ (K)",
        ("thpert",),
        lambda f, p, o: _nanmin(f.read("thpert", level=0)),
    ),
    "max_sus": Metric(
        "Maximum vertical velocity at 5 km AGL (sus)",
        "Vertical velocity (m s$^{-1}$)",
        ("sus",),
        lambda f, p, o: _nanmax(f.read("sus")),
    ),
    "system_speed": Metric(
        "System speed $c_x$", "Speed (m s$^{-1}$)", ("thpert", "cref"), _system_speed, placed=True
    ),
    "severe_coverage": Metric(
        "Severe {wind} wind coverage",
        "Share of storm area (%)",
        ("low_level_wind", "cref"),
        _severe_coverage,
    ),
    "cold_pool_wind": Metric(
        "Leading cold-pool wind (mean column-max u)",
        "Speed (m s$^{-1}$)",
        ("thpert", "cref", ("uinterp", "u")),
        _cold_pool_wind,
        placed=True,
    ),
}


# ----------------------------------------------------------- section means
HYDROMETEORS = ("qc", "qr", "qi", "qs", "qg", "qhl", "qh")
SECTION_KEYS = (*PLACEMENT_KEYS, "average_km", "top_km")
FLUX_UNITS = "g m$^{-2}$ s$^{-1}$"
_SLICE: dict[tuple, dict[str, float]] = {}  # the last frame's section means, per group


def _weighted_mean(values: np.ndarray, dz: np.ndarray) -> float:
    """Mean of a (nz, nrows, nx) array over its finite points, each weighted by its layer thickness."""
    weights = np.broadcast_to(dz[:, None, None], values.shape)
    ok = np.isfinite(values)
    total = weights[ok].sum()
    return float((values[ok] * weights[ok]).sum() / total) if total > 0 else float("nan")


def _flux_means(sec: Section, dz: np.ndarray) -> dict[str, float]:
    species = [q for q in HYDROMETEORS if sec.cm1.has(q)]
    rho_w = 1000.0 * sec.density_band() * sec.w_band()  # g m-2 s-1 per (kg/kg); row by row, then averaged
    out: dict[str, float] = {}
    total = None
    for q in species:
        flux = rho_w * sec.band(q)
        out[f"flux_up_{q}"] = _weighted_mean(np.where(flux > 0, flux, 0.0), dz)
        out[f"flux_down_{q}"] = _weighted_mean(np.where(flux < 0, flux, 0.0), dz)
        total = flux if total is None else total + flux
    if total is not None:
        out["flux_up_total"] = _weighted_mean(np.where(total > 0, total, 0.0), dz)
        out["flux_down_total"] = _weighted_mean(np.where(total < 0, total, 0.0), dz)
    return out


def _cooling_means(sec: Section, dz: np.ndarray) -> dict[str, float]:
    terms = [t for t in COOLING_TERMS if sec.cm1.has(t)]
    out = {f"cooling_{t}": -3600.0 * _weighted_mean(sec.band(t).astype(np.float64), dz) for t in terms}
    if terms:
        out["cooling_total"] = sum(out[f"cooling_{t}"] for t in terms)
    return out


def _slice_means(f: Frame, place: Placement, opt, group: str) -> dict[str, float]:
    """Section means of one group ("flux" or "cooling") at one time, computed once for all its metrics."""
    s = opt["section"]
    key = (
        group,
        str(f.cm1.path),
        f.time,
        place.j,
        place.xs.start,
        place.xs.stop,
        s["top_km"],
        s["average_km"],
    )
    if key not in _SLICE:
        for old in [k for k in _SLICE if k[0] == group]:
            del _SLICE[old]
        sec = Section(f.cm1, place, s["top_km"], s["average_km"])
        dz = np.diff(f.cm1.zf_km)[: sec.ktop]
        _SLICE[key] = (_flux_means if group == "flux" else _cooling_means)(sec, dz)
    return _SLICE[key]


def _slice_metric(name: str, group: str):
    return lambda f, place, opt: _slice_means(f, place, opt, group).get(name, float("nan"))


_PLACED = ("thpert", "cref")
FLUX_REQUIRES = [*_PLACED, "air_density", "w_scalar", HYDROMETEORS]
COOLING_REQUIRES = [*_PLACED, tuple(COOLING_TERMS)]
FLUX_METRICS: list[str] = []
COOLING_METRICS: list[str] = []
for _q in (*HYDROMETEORS, "total"):
    _what = "all hydrometeors" if _q == "total" else f"{SPECIES_NAMES.get(_q, _q).lower()} ({_q})"
    for _dir in ("up", "down"):
        _name = f"flux_{_dir}_{_q}"
        METRICS[_name] = Metric(
            f"Section-mean {_dir}ward mass flux of {_what}",
            f"Mass flux ({FLUX_UNITS})",
            tuple(FLUX_REQUIRES[:-1]) + ((HYDROMETEORS if _q == "total" else _q),),
            _slice_metric(_name, "flux"),
            placed=True,
        )
        FLUX_METRICS.append(_name)
for _t in (*COOLING_TERMS, "total"):
    _name = f"cooling_{_t}"
    METRICS[_name] = Metric(
        "Section-mean " + ("total microphysical cooling" if _t == "total" else COOLING_TERMS[_t][0].lower()),
        "Cooling rate (K h$^{-1}$)",
        (*_PLACED, tuple(COOLING_TERMS) if _t == "total" else _t),
        _slice_metric(_name, "cooling"),
        placed=True,
    )
    COOLING_METRICS.append(_name)


# ------------------------------------------------------------- computation
@dataclass(frozen=True)
class Series:
    """Metric values for one run: times in seconds and one array per metric."""

    times: np.ndarray
    values: dict[str, np.ndarray]


def metric_options(ctx) -> dict[str, Any]:
    """The plot's options plus the cross-section placement settings (shared with the section plots)."""
    opt = dict(ctx.options)
    opt["section"] = category_options(
        Category.CROSS_SECTION, ctx.settings.plot_config.get("cross_section", {})
    )
    return opt


def series(
    run: RunInput, metrics: Sequence[str], opt: Mapping[str, Any], cache_dir: Path | None = None
) -> Series:
    """Metric values of a run. With ``cache_dir``, values are kept on disk per output file and reused."""
    unknown = [m for m in metrics if m not in METRICS]
    if unknown:
        raise ValueError(f"unknown metric(s) {unknown}; choose from {sorted(METRICS)}")
    extent = None if opt.get("extent_km") is None else tuple(float(v) for v in opt["extent_km"])
    keys = ("severe_mps", "storm_dbz", "lead_extent_km", "lead_depth_km")
    scalars = tuple((k, opt.get(k)) for k in keys)
    section = tuple((k, _freeze(opt.get("section", {}).get(k))) for k in SECTION_KEYS)
    return _series(tuple(run.files), tuple(metrics), extent, scalars, section, cache_dir)


def _freeze(value):
    return tuple(value) if isinstance(value, list) else value


@lru_cache(maxsize=32)
def _series(
    files: tuple[Path, ...], metrics: tuple[str, ...], extent, scalars, section, cache_dir: Path | None = None
) -> Series:
    opt = dict(scalars)
    opt["section"] = dict(section)
    with CM1File(files[0]) as first:
        usable = [m for m in metrics if _available(first, METRICS[m])]
    for m in sorted(set(metrics) - set(usable)):
        log.warning("metric %s skipped: %s lacks %s", m, files[0].name, METRICS[m].requires)
    store = None if cache_dir is None else SeriesStore(cache_dir, files, (extent, scalars, section))
    places = None  # computed only if a file needs a placed metric that is not stored
    times, values = [], {m: [] for m in usable}
    reused = 0
    for path in files:
        stored = store.load(path) if store else None
        missing = usable if stored is None else [m for m in usable if m not in stored.values]
        if missing:
            if places is None and any(METRICS[m].placed for m in missing):
                places = placements(files, opt["section"])
            fresh = _file_series(path, missing, extent, places, opt)
            if stored is None or not np.array_equal(stored.times, fresh.times):
                if stored is not None:  # file's times changed under the same key; start over
                    fresh = _file_series(path, usable, extent, places, opt)
                stored = fresh
            else:
                stored.values.update(fresh.values)
            if store:
                store.save(path, stored)
        else:
            reused += 1
        times.extend(stored.times.tolist())
        for m in usable:
            values[m].extend(stored.values[m].tolist())
    if store:
        log.info("timeseries metrics: %d of %d file(s) reused from %s", reused, len(files), store.directory)
    order = np.argsort(times, kind="stable")
    return Series(np.asarray(times)[order], {m: np.asarray(v, dtype=float)[order] for m, v in values.items()})


def _file_series(path: Path, metrics: Sequence[str], extent, places, opt) -> Series:
    """Metrics at every time of one output file, in the file's order."""
    times, values = [], {m: [] for m in metrics}
    with CM1File(path) as cm1:
        window = window_for(cm1, extent)
        for index, seconds in enumerate(cm1.times):
            frame = Frame(cm1, index, float(seconds), window)
            place = places.get((path, index)) if places else None
            times.append(float(seconds))
            for m in metrics:
                values[m].append(METRICS[m].compute(frame, place, opt))
    return Series(np.asarray(times, dtype=float), {m: np.asarray(v, dtype=float) for m, v in values.items()})


# ------------------------------------------------------------ disk cache
# Metric values depend on this code too; editing any of these modules starts a new cache.
_CACHE_SOURCES = (Path(__file__), Path(diagnostics.__file__), Path(sections_module.__file__))


@lru_cache(maxsize=1)
def _code_hash() -> str:
    h = hashlib.sha1()
    for src in _CACHE_SOURCES:
        h.update(src.read_bytes())
    return h.hexdigest()[:12]


class SeriesStore:
    """Metric values of one run under one set of options, a ``.npz`` per output file.

    The key covers every file of the run (path, size, modification time), since
    section placement fits the storm motion across files; the options that the
    metrics read; and the source of the modules that compute them. A file's
    entry is written as soon as it is done, so a job that runs out of time
    keeps what it finished.
    """

    def __init__(self, cache_dir: Path, files: Sequence[Path], options: Any):
        inputs = []
        for f in files:
            st = Path(f).stat()
            inputs.append([str(Path(f).resolve()), st.st_size, st.st_mtime_ns])
        key = json.dumps({"files": inputs, "options": options, "code": _code_hash()}, default=str)
        digest = hashlib.sha1(key.encode()).hexdigest()[:16]
        run = Path(files[0]).resolve().parent.name
        self.directory = Path(cache_dir) / "series" / f"{run}-{digest}"

    def _path(self, file: Path) -> Path:
        return self.directory / f"{Path(file).stem}.npz"

    def load(self, file: Path) -> Series | None:
        try:
            with np.load(self._path(file)) as data:
                values = {k[2:]: data[k] for k in data.files if k.startswith("m_")}
                return Series(data["times"], values)
        except (OSError, ValueError, KeyError):
            return None

    def save(self, file: Path, data: Series) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(file)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, times=data.times, **{f"m_{k}": v for k, v in data.values.items()})
        os.replace(tmp, path)  # atomic, so concurrent jobs never read half a file


def _available(cm1: CM1File, metric: Metric) -> bool:
    return all(any(satisfied(cm1, n) for n in ((r,) if isinstance(r, str) else r)) for r in metric.requires)


def write_csv(path: Path, columns: dict[str, np.ndarray], times: np.ndarray) -> Path:
    """time_s plus one column per entry, rows in time order (blank where a value is missing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", *columns])
        for n, t in enumerate(times):
            row = [f"{t:g}"]
            for col in columns.values():
                v = col[n]
                row.append("" if not np.isfinite(v) else f"{v:.6g}")
            writer.writerow(row)
    return path


def _hours(times: np.ndarray) -> np.ndarray:
    return np.asarray(times) / 3600.0


def _style_axes(ax, ctx, ylabel: str, xlabel: bool = True) -> None:
    if xlabel:
        ax.set_xlabel("Time (h)", fontsize=ctx.fonts["axis_label"])
    ax.set_ylabel(ylabel, fontsize=ctx.fonts["axis_label"])
    ax.tick_params(labelsize=ctx.fonts["tick"])
    ax.grid(True, alpha=0.3)


def metric_title(metric: Metric, run: RunInput) -> str:
    """The metric's title, saying whether its wind is diagnosed (10-m) or on the lowest model level."""
    title = metric.title
    with CM1File(run.files[0]) as cm1:
        if "{wind}" in title and satisfied(cm1, "low_level_wind"):
            title = title.replace("{wind}", diagnostics.wind_label(cm1))
        title = title.replace("{lowest}", f"lowest model level ({cm1.z_km[0] * 1000:.0f} m)")
    return diagnostics.capitalized(title.replace("{wind}", "low-level"))


ANY_METRIC = [("sws", "low_level_wind", "thpert", "sus")]


# ------------------------------------------------------------------- plots
@register("timeseries", TIMESERIES, scope=Scope.RUN, requires=ANY_METRIC)
def timeseries(ctx: RunContext) -> None:
    """One panel per metric for a single run, with the values written to CSV."""
    data = series(ctx.run, ctx.options["metrics"], metric_options(ctx), ctx.settings.cache_dir)
    names = list(data.values)
    if not names:
        raise ValueError("none of the requested metrics can be computed from this run")
    fig, axs = plt.subplots(
        len(names), 1, figsize=(10, 3.0 * len(names)), sharex=True, layout="constrained", squeeze=False
    )
    for n, (ax, name) in enumerate(zip(axs[:, 0], names, strict=True)):
        metric = METRICS[name]
        ax.plot(_hours(data.times), data.values[name], color=ctx.run.color, lw=1.6)
        ax.set_title(metric_title(metric, ctx.run), fontsize=ctx.fonts["title"])
        _style_axes(ax, ctx, metric.ylabel, xlabel=n == len(names) - 1)
    fig.suptitle(ctx.run.display_name, fontsize=ctx.fonts["suptitle"])
    png = ctx.save(fig)
    write_csv(png.with_suffix(".csv"), data.values, data.times)


@register(
    "speed_vs_cold_pool_wind", TIMESERIES, scope=Scope.RUN, requires=["thpert", "cref", ("uinterp", "u")]
)
def speed_vs_cold_pool_wind(ctx: RunContext) -> None:
    """System speed c_x beside the leading cold-pool wind, as in Mahoney et al. (2009, Fig. 7).

    If the system moves at about the speed of the winds in the forward part of
    its cold pool, the two lines track each other.
    """
    data = series(ctx.run, ["system_speed", "cold_pool_wind"], metric_options(ctx), ctx.settings.cache_dir)
    if set(data.values) != {"system_speed", "cold_pool_wind"}:
        raise ValueError("needs both system_speed and cold_pool_wind")
    opt = ctx.options
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    hours = _hours(data.times)
    ax.plot(hours, data.values["system_speed"], color="k", lw=2.2, label="System speed $c_x$")
    ax.plot(
        hours,
        data.values["cold_pool_wind"],
        color="C3",
        lw=1.8,
        ls="--",
        label=f"Mean column-max u, lowest {opt['lead_depth_km']:g} km of the leading "
        f"{opt['lead_extent_km']:g} km of the cold pool",
    )
    both = np.isfinite(data.values["system_speed"]) & np.isfinite(data.values["cold_pool_wind"])
    if both.sum() >= 3:
        a, b = data.values["system_speed"][both], data.values["cold_pool_wind"][both]
        rmse = float(np.sqrt(np.mean((a - b) ** 2)))
        stats = f"RMS difference = {rmse:.1f} m s$^{{-1}}$"
        if np.std(a) > 0 and np.std(b) > 0:
            stats = f"r = {np.corrcoef(a, b)[0, 1]:.2f}, " + stats
        ax.text(
            0.01,
            0.98,
            stats,
            transform=ax.transAxes,
            va="top",
            fontsize=ctx.fonts["legend"],
        )
    ax.set_title(
        f"{ctx.run.display_name}: system speed and leading cold-pool wind", fontsize=ctx.fonts["title"]
    )
    _style_axes(ax, ctx, "Speed (m s$^{-1}$)")
    ax.legend(fontsize=ctx.fonts["legend"], loc="lower right")
    png = ctx.save(fig)
    write_csv(png.with_suffix(".csv"), data.values, data.times)


@register(
    "compare_timeseries", TIMESERIES, scope=Scope.EXPERIMENT, requires=ANY_METRIC, options={"markers": False}
)
def compare_timeseries(ctx: ExperimentContext) -> None:
    """One figure per metric with a line per run (reference first), colored as in the config."""
    runs = ctx.all_runs
    opt = metric_options(ctx)
    data = {run.name: series(run, ctx.options["metrics"], opt, ctx.settings.cache_dir) for run in runs}
    all_times = np.unique(np.concatenate([d.times for d in data.values()]))
    for name in ctx.options["metrics"]:
        have = [run for run in runs if name in data[run.name].values]
        if not have:
            log.warning("metric %s: no run can provide it", name)
            continue
        metric = METRICS[name]
        fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
        columns = {}
        for run in have:
            d = data[run.name]
            ax.plot(
                _hours(d.times),
                d.values[name],
                color=run.color,
                lw=1.6,
                label=run.display_name,
                marker=run.marker if ctx.options["markers"] else None,
                markersize=4,
            )
            col = np.full(all_times.size, np.nan)
            col[np.searchsorted(all_times, d.times)] = d.values[name]
            columns[run.name] = col
        ax.set_title(f"{ctx.tag}: {metric_title(metric, have[0])}", fontsize=ctx.fonts["title"])
        _style_axes(ax, ctx, metric.ylabel)
        ax.legend(fontsize=ctx.fonts["legend"])
        png = ctx.save(fig, suffix=name)
        write_csv(png.with_suffix(".csv"), columns, all_times)


# ------------------------------------------------------ section-mean panels
def _available_metrics(run: RunInput, names: Sequence[str]) -> list[str]:
    with CM1File(run.files[0]) as cm1:
        return [m for m in names if _available(cm1, METRICS[m])]


def _slice_note(opt: Mapping[str, Any]) -> str:
    s = opt["section"]
    return (
        f"Mean over the cross-section slice: {s['window_km']:g} km along the line, "
        f"{s['average_km']:g} km across it, 0-{s['top_km']:g} km AGL (thickness-weighted)"
    )


def _section_panels(ctx, runs: Sequence[RunInput], group: str) -> None:
    """The total, then a panel per species or term; a line per run (upward solid, downward dashed)."""
    flux = group == "flux"
    opt = metric_options(ctx)
    names = FLUX_METRICS if flux else COOLING_METRICS
    cache = ctx.settings.cache_dir
    data = {run.name: series(run, _available_metrics(run, names), opt, cache) for run in runs}
    keys = ["total", *HYDROMETEORS] if flux else ["total", *COOLING_TERMS]
    panels = []  # (title, [(metric, linestyle)])
    for key in keys:
        if flux:
            lines = [(f"flux_up_{key}", "-"), (f"flux_down_{key}", "--")]
            title = "All hydrometeors" if key == "total" else f"{SPECIES_NAMES.get(key, key)} ({key})"
        else:
            lines = [(f"cooling_{key}", "-")]
            title = "Total (all terms)" if key == "total" else COOLING_TERMS[key][0]
        if any(m in d.values for d in data.values() for m, _ in lines):
            panels.append((title, lines))
    if not panels:
        raise ValueError(f"no run has the fields for section-mean {'fluxes' if flux else 'cooling'}")

    ncols = 2 if len(panels) > 3 else 1
    nrows = -(-len(panels) // ncols)
    fig, axs = plt.subplots(
        nrows, ncols, figsize=(8 * ncols, 3.2 * nrows + 1.0), sharex=True, layout="constrained", squeeze=False
    )
    all_times = np.unique(np.concatenate([d.times for d in data.values()]))
    columns: dict[str, np.ndarray] = {}
    for n, (ax, (title, lines)) in enumerate(zip(axs.flat, panels, strict=False)):
        for run in runs:
            d = data[run.name]
            for metric, ls in lines:
                if metric not in d.values:
                    continue
                ax.plot(_hours(d.times), d.values[metric], color=run.color, ls=ls, lw=1.6)
                col = np.full(all_times.size, np.nan)
                col[np.searchsorted(all_times, d.times)] = d.values[metric]
                columns[metric if len(runs) == 1 else f"{run.name}:{metric}"] = col
        if flux:
            ax.axhline(0.0, color="0.5", lw=0.8)
        ax.set_title(title, fontsize=ctx.fonts["title"])
        last_row = n + ncols >= len(panels)  # lowest panel of its column
        _style_axes(ax, ctx, f"Mass flux ({FLUX_UNITS})" if flux else "Cooling (K h$^{-1}$)", xlabel=last_row)
        if last_row:
            ax.tick_params(labelbottom=True)
    for ax in axs.flat[len(panels) :]:
        ax.set_visible(False)

    handles = (
        [Line2D([], [], color=run.color, lw=1.6, label=run.display_name) for run in runs]
        if len(runs) > 1
        else []
    )
    if flux:
        handles += [
            Line2D([], [], color="0.3", lw=1.6, ls="-", label="Upward"),
            Line2D([], [], color="0.3", lw=1.6, ls="--", label="Downward"),
        ]
    if handles:
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncols=min(len(handles), 6),
            fontsize=ctx.fonts["legend"],
        )
    what = "Hydrometeor vertical mass flux" if flux else "Microphysical cooling (positive cools)"
    who = runs[0].display_name if len(runs) == 1 else ctx.tag
    fig.suptitle(f"{who}: {what}\n{_slice_note(opt)}", fontsize=ctx.fonts["suptitle"])
    png = ctx.save(fig)
    write_csv(png.with_suffix(".csv"), columns, all_times)


@register("section_fluxes", TIMESERIES, scope=Scope.RUN, requires=FLUX_REQUIRES)
def section_fluxes(ctx: RunContext) -> None:
    """Upward (solid) and downward (dashed) hydrometeor mass flux, mean over the cross-section slice."""
    _section_panels(ctx, (ctx.run,), "flux")


@register("section_cooling", TIMESERIES, scope=Scope.RUN, requires=COOLING_REQUIRES)
def section_cooling(ctx: RunContext) -> None:
    """Microphysical cooling of each cbud term and their total, mean over the cross-section slice."""
    _section_panels(ctx, (ctx.run,), "cooling")


@register("compare_section_fluxes", TIMESERIES, scope=Scope.EXPERIMENT, requires=FLUX_REQUIRES)
def compare_section_fluxes(ctx: ExperimentContext) -> None:
    """Section-mean upward (solid) and downward (dashed) mass flux, a line per run, a panel per species."""
    _section_panels(ctx, ctx.all_runs, "flux")


@register("compare_section_cooling", TIMESERIES, scope=Scope.EXPERIMENT, requires=COOLING_REQUIRES)
def compare_section_cooling(ctx: ExperimentContext) -> None:
    """Section-mean cooling, a line per run, a panel per cbud term plus the total."""
    _section_panels(ctx, ctx.all_runs, "cooling")
