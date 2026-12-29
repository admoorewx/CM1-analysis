"""Convection trailing the line: regions, share of the wind swath, and intensity.

The definitions and the swath attribution are in :mod:`cm1analysis.trailing`.
The run plots share one pass over the files, and each writes its values to CSV.
Pass the whole run where possible: peaks set before the first file cannot be
attributed.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from .. import trailing as tr
from ..io import iter_times
from ..pipeline import RunContext, RunInput, TimeContext
from ..registry import Category, Scope, common_options, register
from ..stats import cliffs_delta, cliffs_label
from ..style import SEVERE_WIND, SIG_SEVERE_WIND
from ..trailing import Region
from ._common import FIELD_STYLES, WIND, colorbar, km_axes, opaque, panel_grid, planview, time_label

TRAILING = Category.TRAILING
common_options(
    TRAILING,
    {
        **tr.DEFAULTS,
        "thresholds_mps": [SEVERE_WIND, SIG_SEVERE_WIND],
        "core_mps": 10.0,  # weakest updraft counted as a core
        "trailing_km_tests": [80.0, 150.0, 200.0],
        "near_km_tests": [10.0, 30.0],
    },
)
REQUIRES = ["sws", "thpert", "cref", "w_scalar", ("uinterp", "u")]

NAMES = {
    Region.BEFORE: "Before first file",
    Region.AHEAD: "Ahead / no line",
    Region.LINE: "Leading line",
    Region.FLANK: "Rear of line",
    Region.SHIELD: "Trailing convection, in shield",
    Region.BAND: "Trailing convection, rear band",
    Region.QUIET: "Trailing, no convection near",
}
COLORS = {
    Region.BEFORE: "0.85",
    Region.AHEAD: "#c7b299",
    Region.LINE: "#4477aa",
    Region.FLANK: "#99c5e3",
    Region.SHIELD: "#ee7733",
    Region.BAND: "#aa1144",
    Region.QUIET: "#777777",
}
CMAP = ListedColormap([COLORS[r] for r in Region])
NORM = BoundaryNorm(np.arange(len(Region) + 1) - 0.5, len(Region))


def result(run: RunInput, options: Mapping) -> tr.Result:
    frozen = tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in options.items()))
    return _result(run.files, frozen)


@lru_cache(maxsize=2)
def _result(files: tuple[Path, ...], frozen: tuple) -> tr.Result:
    o = dict(frozen)
    return tr.analyze(
        ((cm1, index) for cm1, index, _ in iter_times(files)),
        {k: o[k] for k in tr.DEFAULTS},
        o["thresholds_mps"],
        o["core_mps"],
        o["trailing_km_tests"],
        o["near_km_tests"],
    )


def write_rows(path: Path, rows: Sequence[Mapping]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})


def _named(row: Mapping) -> dict:
    return {**row, "region": Region(int(row["region"])).name.lower()}


def _extent(ax, r: tr.Result, mask: np.ndarray, pad_km: float = 20.0) -> None:
    j, i = np.nonzero(mask)
    if j.size:
        ax.set_xlim(max(r.x[i.min()] - pad_km, r.x[0]), min(r.x[i.max()] + pad_km, r.x[-1]))
        ax.set_ylim(max(r.y[j.min()] - pad_km, r.y[0]), min(r.y[j.max()] + pad_km, r.y[-1]))


@register("trailing_regions", TRAILING, requires=REQUIRES)
def trailing_regions(ctx: TimeContext) -> None:
    """Reflectivity and the regions used for attribution, to check the definitions by eye."""
    snap = tr.read_snapshot(ctx.cm1, ctx.time, {k: ctx.options[k] for k in tr.DEFAULTS})
    region = snap.regions()
    x, y = ctx.cm1.x_km, ctx.cm1.y_km
    fig, axs = panel_grid(1, 2, (9.0, 7.5))
    style = opaque(FIELD_STYLES["cref"])
    cref = np.where(snap.cref >= 5.0, snap.cref, np.nan)
    colorbar(fig, planview(axs[0, 0], x, y, cref, style), axs[0, 0], style, ctx.fonts)
    axs[0, 0].set_title("Composite reflectivity", fontsize=ctx.fonts["title"])
    axs[0, 1].pcolormesh(x, y, region, cmap=CMAP, norm=NORM, shading="nearest", rasterized=True)
    axs[0, 1].set_title("Regions; convection in black", fontsize=ctx.fonts["title"])
    j, i = np.nonzero(snap.convection)
    axs[0, 1].plot(x[i], y[j], "k,")
    rows = np.flatnonzero(snap.edge >= 0)
    jj, ii = np.nonzero((snap.cref >= 20.0) | (snap.dist <= 20.0))
    for ax in axs[0]:
        if rows.size:
            ax.plot(x[snap.edge[rows]], y[rows], color="m", lw=1.5)
        ax.set_aspect("equal")
        if jj.size:
            ax.set_xlim(x[ii.min()], x[ii.max()])
            ax.set_ylim(y[jj.min()], y[jj.max()])
        km_axes(ax, ctx.fonts)
    handles = [Patch(color=COLORS[r], label=NAMES[r]) for r in list(Region)[1:]]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=ctx.fonts["legend"])
    fig.suptitle(f"{ctx.tag}, {time_label(ctx.seconds)}", fontsize=ctx.fonts["suptitle"])
    ctx.save(fig, ctx.seconds)


@register("trailing_swath", TRAILING, requires=REQUIRES, scope=Scope.RUN)
def trailing_swath(ctx: RunContext) -> None:
    """Wind swath with and without trailing convection, what set each peak, and the difference."""
    r = result(ctx.run, ctx.options)
    s = r.swath
    limit = ctx.options["thresholds_mps"][0]
    fig, axs = panel_grid(2, 2, (9.5, 6.5))
    fonts = ctx.fonts
    for ax, data, title in (
        (axs[0, 0], s.total, "Swath"),
        (axs[0, 1], s.without, "Swath without peaks set by trailing convection"),
    ):
        colorbar(fig, planview(ax, r.x, r.y, data, WIND), ax, WIND, fonts)
        ax.set_title(title, fontsize=fonts["title"])
    ax = axs[1, 0]
    shown = np.ma.masked_where(s.total < limit, s.setter)
    ax.pcolormesh(r.x, r.y, shown, cmap=CMAP, norm=NORM, shading="nearest", rasterized=True)
    ax.set_title(f"What set the peak, where it is at least {limit:g} m s$^{{-1}}$", fontsize=fonts["title"])
    present = [q for q in Region if np.any(shown.compressed() == q)]
    ax.legend(handles=[Patch(color=COLORS[q], label=NAMES[q]) for q in present], fontsize=9, loc="lower left")
    ax = axs[1, 1]
    gain = np.ma.masked_less_equal(s.total - s.without, 0.0)
    mesh = ax.pcolormesh(r.x, r.y, gain, cmap="plasma_r", vmin=0, vmax=20, shading="nearest", rasterized=True)
    colorbar(fig, mesh, ax, "Increase (m s$^{-1}$)", fonts)
    ax.set_title("Increase due to trailing convection", fontsize=fonts["title"])
    for ax in axs.flat:
        ax.set_aspect("equal")
        _extent(ax, r, s.total >= 15.0)
        km_axes(ax, fonts)
    f = tr.footprint(s, [limit], r.cell_km2)[0]
    fig.suptitle(
        f"{ctx.run.display_name}, lowest model level ({r.level_m:.0f} m, CM1 sws), "
        f"attributed from {r.times[0]:.0f} to {r.times[-1]:.0f} s\n"
        f"Area >= {limit:g} m/s: {f['total_km2']:,.0f} km$^2$, {f['added_km2']:,.0f} of it added "
        f"in this period, {f['trailing_added_km2']:,.0f} only by trailing convection",
        fontsize=fonts["suptitle"],
    )
    png = ctx.save(fig)
    write_rows(png.with_suffix(".csv"), r.sensitivity)


@register("trailing_wind_area", TRAILING, requires=REQUIRES, scope=Scope.RUN)
def trailing_wind_area(ctx: RunContext) -> None:
    """Area of strong wind at each output, and swath area added per interval, by region."""
    r = result(ctx.run, ctx.options)
    limits = ctx.options["thresholds_mps"]
    fig, axs = plt.subplots(
        2, len(limits), figsize=(7.5 * len(limits), 8.5), sharex=True, layout="constrained", squeeze=False
    )
    hours = r.times / 3600.0
    regions = [
        q
        for q in list(Region)[1:]
        if any(d["instant_km2"] + d["new_km2"] for d in r.rows if d["region"] == q)
    ]
    for c, limit in enumerate(limits):
        for ax, key, title in (
            (axs[0, c], "instant_km2", f"Area with wind >= {limit:g} m s$^{{-1}}$ now"),
            (axs[1, c], "new_km2", f"Area first reaching {limit:g} m s$^{{-1}}$ since last output"),
        ):
            series = [
                [d[key] for d in r.rows if d["region"] == q and d["threshold"] == limit] for q in regions
            ]
            first = 0 if key == "instant_km2" else 1  # no interval ends at the first output
            if regions:
                ax.stackplot(
                    hours[first:],
                    np.asarray(series)[:, first:],
                    colors=[COLORS[q] for q in regions],
                    labels=[NAMES[q] for q in regions],
                )
            ax.set_title(title, fontsize=ctx.fonts["title"])
            ax.set_ylabel("Area (km$^2$)", fontsize=ctx.fonts["axis_label"])
        axs[1, c].set_xlabel("Time (h)", fontsize=ctx.fonts["axis_label"])
    if regions:
        fig.legend(
            *axs[0, 0].get_legend_handles_labels(),
            loc="outside lower center",
            ncols=3,
            fontsize=ctx.fonts["legend"],
        )
    fig.suptitle(
        f"{ctx.run.display_name}: wind on the lowest model level ({r.level_m:.0f} m)",
        fontsize=ctx.fonts["suptitle"],
    )
    png = ctx.save(fig)
    write_rows(png.with_suffix(".csv"), [_named(d) for d in r.rows])


CORE_PANELS = (
    ("w_max", "Peak updraft (m s$^{-1}$)"),
    ("w_min_low", "Strongest downdraft, 0-3 km (m s$^{-1}$)"),
    ("wind_max", "Strongest lowest-level wind (m s$^{-1}$)"),
    ("base_km", "Updraft base (km)"),
)


@register("trailing_intensity", TRAILING, requires=REQUIRES, scope=Scope.RUN)
def trailing_intensity(ctx: RunContext) -> None:
    """Updraft cores of the trailing convection against those of the leading line."""
    r = result(ctx.run, ctx.options)
    groups = [Region.LINE, Region.FLANK, Region.SHIELD, Region.BAND]
    groups = [g for g in groups if np.any(r.cores["region"] == g)]
    if not groups:
        raise ValueError(f"no updraft core reaches {ctx.options['core_mps']:g} m/s")
    fig, axs = plt.subplots(1, 4, figsize=(22, 6), layout="constrained")
    rows = []
    for ax, (key, label) in zip(axs, CORE_PANELS, strict=True):
        samples = [r.cores[key][r.cores["region"] == g] for g in groups]
        box = ax.boxplot(samples, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.6)
        for patch, g in zip(box["boxes"], groups, strict=True):
            patch.set_facecolor(COLORS[g])
        for line in box["medians"]:
            line.set_color("k")
        ax.set_xticks(
            range(1, len(groups) + 1),
            [f"{g.name.lower()}\nn={s.size}" for g, s in zip(groups, samples, strict=True)],
        )
        ax.set_ylabel(label, fontsize=ctx.fonts["axis_label"])
        ax.grid(True, axis="y", alpha=0.3)
        line = r.cores[key][r.cores["region"] == Region.LINE]
        for g, sample in zip(groups, samples, strict=True):
            q = np.percentile(sample, [5, 50, 95])
            delta = cliffs_delta(sample, line) if line.size else float("nan")
            rows.append(
                {
                    "quantity": key,
                    "region": g.name.lower(),
                    "n": sample.size,
                    "p5": float(q[0]),
                    "median": float(q[1]),
                    "p95": float(q[2]),
                    "min": float(sample.min()),
                    "max": float(sample.max()),
                    "cliffs_delta_vs_line": delta,
                    "effect": cliffs_label(delta),
                }
            )
    fig.suptitle(
        f"{ctx.run.display_name}: updraft cores >= {ctx.options['core_mps']:g} m/s at {r.times.size} "
        "output times (box: quartiles; whiskers: 5th-95th percentile)",
        fontsize=ctx.fonts["suptitle"],
    )
    png = ctx.save(fig)
    write_rows(png.with_suffix(".csv"), rows)
