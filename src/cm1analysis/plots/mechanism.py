"""From environment to surface wind: each step of the chain, for one run and across experiments.

The steps are defined in :mod:`cm1analysis.mechanism` and measured from the
front-relative sums of :mod:`cm1analysis.frontal`, which are kept under
``<output_dir>/.cache/frontal``. The first plot of a run reads all of its output;
every later plot, including the comparisons, uses the saved sums. Run the
per-run plots as a job array first, then the comparisons, which take seconds.
``cm1plot run mechanism -c CONFIG -e all`` compares every job experiment at once.

Each figure comes for the whole line and for its core (rows near the apex).
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from .. import frontal as fr
from .. import mechanism as mech
from ..io import CM1File
from ..pipeline import ExperimentContext, RunContext, RunInput
from ..registry import Category, Scope, common_options, register
from ._common import FIELD_STYLES, FieldStyle, colorbar, opaque

log = logging.getLogger(__name__)
MECHANISM = Category.MECHANISM
common_options(
    MECHANISM,
    {
        **{k: list(v) if isinstance(v, tuple) else v for k, v in fr.DEFAULTS.items()},
        **mech.DEFAULTS,
        "period_s": [7200.0, 28800.0],  # averages and comparisons use this part of the run
        "workers": None,  # processes reading files; None: the SLURM job's CPUs, else 1
    },
)
MAX_LINES = 12  # more runs than this cannot be told apart in a line plot
PART_NAMES = {"line": "whole line", "core": "core of the line"}
SHORT = {
    "air_up": "Updraft\nair flux", "condensate_up": "Condensate\nlifted", "cooling": "Cooling",
    "mp_cooling": "Net\ncooling",
    "air_down": "Downdraft\nair flux", "cold_pool_c": "Cold\npool C", "pressure_rise": "Pressure\nrise",
    "jet": "Wind max\n0-3 km", "sfc_wind": "Surface\nwind", "severe_width": "Severe\nwidth",
    "swath_rate": "Swath\ngrowth",
}  # fmt: skip


def reduced(run: RunInput, ctx) -> fr.Reduced:
    return fr.reduce_run(run.files, ctx.options, ctx.settings.cache_dir, ctx.options["workers"])


def _label(name: str) -> str:
    q = mech.QUANTITIES[name]
    return f"{q.label}\n({q.units})" if q.units else q.label


def _part_note(ctx, part: str) -> str:
    if part == "core":
        return f"core of the line (rows within {ctx.options['core_km']:g} km of the apex)"
    return "whole line"


def _period(ctx) -> str:
    a, b = ctx.options["period_s"]
    return f"{a / 3600:g}-{b / 3600:g} h"


def _write(path: Path, header: Sequence[str], rows: Sequence[Sequence]) -> None:
    def text(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.6g}" if np.isfinite(v) else ""
        return v

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows([text(v) for v in row] for row in rows)


# ------------------------------------------------------------------ one run
@register("mechanism_timeseries", MECHANISM, scope=Scope.RUN, requires=fr.REQUIRES)
def mechanism_timeseries(ctx: RunContext) -> None:
    """Every step from updraft to swath through time, for the whole line and its core."""
    r = reduced(ctx.run, ctx)
    data = {part: mech.series(r, ctx.options, part) for part in mech.PARTS}
    fig, axs = _stage_axes()
    for ax, name in zip(axs.flat, mech.STAGES, strict=True):
        ax.plot(r.seconds / 3600.0, data["line"][name], color="k", lw=1.8)
        if name != "swath_rate":  # a property of the whole system
            ax.plot(r.seconds / 3600.0, data["core"][name], color="C1", lw=1.8)
    _finish_stages(axs, ctx)
    handles = [
        Line2D([], [], color=c, lw=1.8, label=PART_NAMES[p].capitalize())
        for p, c in zip(mech.PARTS, ("k", "C1"), strict=True)
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, fontsize=ctx.fonts["legend"])
    fig.suptitle(f"{ctx.run.display_name}: from updraft to surface wind", fontsize=ctx.fonts["suptitle"])
    png = ctx.save(fig)
    header = ["time_s", *(f"{part}:{name}" for part in mech.PARTS for name in mech.QUANTITIES)]
    columns = [data[part][name] for part in mech.PARTS for name in mech.QUANTITIES]
    _write(png.with_suffix(".csv"), header, [[t, *(c[n] for c in columns)] for n, t in enumerate(r.seconds)])


def _stage_axes():
    return plt.subplots(5, 2, figsize=(15, 17), sharex=True, layout="constrained")


def _finish_stages(axs, ctx) -> None:
    for n, (ax, name) in enumerate(zip(axs.flat, mech.STAGES, strict=True)):
        q = mech.STAGES[name]
        ax.set_title(f"{n + 1}. {q.label}", fontsize=ctx.fonts["title"], loc="left")
        ax.set_ylabel(q.units, fontsize=ctx.fonts["axis_label"])
        top = max((np.nanmax(line.get_ydata(), initial=0.0) for line in ax.lines), default=0.0)
        ax.set_ylim(0.0, 1.08 * top if top > 0 else 1.0)
        ax.axvspan(*(t / 3600.0 for t in ctx.options["period_s"]), color="0.94", zorder=0)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=ctx.fonts["tick"])
    for ax in axs[-1]:
        ax.set_xlabel("Time (h); shaded: averaging period", fontsize=ctx.fonts["axis_label"])


COOLING_STYLE = FieldStyle(
    "YlGnBu",
    (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 30.0),
    "Cooling (W m$^{-3}$)",
    extend="max",
    alpha=1.0,
)
W_LEVELS = (-3.0, -2.0, -1.5, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0)
W_STYLE = FieldStyle(
    "RdBu_r",
    W_LEVELS,
    "Vertical velocity (m s$^{-1}$)",
    norm=TwoSlopeNorm(0.0, W_LEVELS[0], W_LEVELS[-1]),
    extend="both",
    alpha=1.0,
    ticks=W_LEVELS,
)
REL_U_STYLE = FieldStyle(
    "RdBu_r", np.arange(-40.0, 41.0, 4.0), "u minus apex speed (m s$^{-1}$)", extend="both", alpha=1.0
)
CONDENSATE_STYLE = FieldStyle(
    "BuPu", np.arange(0.0, 8.1, 0.5), "Condensate (g m$^{-3}$)", extend="max", alpha=1.0
)


@register("mechanism_composite", MECHANISM, scope=Scope.RUN, requires=fr.REQUIRES)
def mechanism_composite(ctx: RunContext) -> None:
    """Period-mean structure against distance from the gust front, for the whole line and its core."""
    r = reduced(ctx.run, ctx)
    start, end = ctx.options["period_s"]
    c_x = mech.series(r, ctx.options)["storm_speed"]
    pick = (r.seconds > start) & (r.seconds <= end) & np.isfinite(c_x)
    if not pick.any():
        raise ValueError(f"no output with a gust front at least min_line_km long in {_period(ctx)}")
    speed = float(c_x[pick].mean())
    x = -r.centers_km  # front at 0, storm to its left, as in the west-east sections
    for part in mech.PARTS:

        def total(name, part=part):
            a = r.data[name][pick].sum(axis=0)
            return a.sum(axis=-2) if part == "line" else a[..., 1, :]

        with np.errstate(divide="ignore", invalid="ignore"):
            mean = lambda name: total(name) / total("n")  # noqa: B023, E731
            absent = np.full((r.z_km.size, x.size), np.nan)
            terms = [t for t in fr.COOLING_TERMS if t in r.data]
            species = [q for q in fr.SPECIES if f"path_{q}" in r.data]
            cooling = sum(mean(t) for t in terms) if terms else absent
            condensate = sum(mean(f"path_{q}") for q in species) * 1000.0 if species else absent
            panels = [
                ("Vertical velocity", mean("w"), W_STYLE),
                ("Condensate", condensate, CONDENSATE_STYLE),
                ("Cold-pool cooling", cooling, COOLING_STYLE),
                (r"$\theta'$", mean("thpert"), opaque(FIELD_STYLES["thpert"])),
                ("Pressure perturbation", mean("prspert") / 100.0, opaque(FIELD_STYLES["prspert"])),
                (
                    f"Wind relative to the apex speed, {speed:.1f} m s$^{{-1}}$",
                    mean("u") - speed,
                    REL_U_STYLE,
                ),
            ]
        fig, axs = plt.subplots(3, 2, figsize=(18, 14), sharex=True, sharey=True, layout="constrained")
        for ax, (title, field, style) in zip(axs.flat, panels, strict=True):
            if not np.isfinite(field).any():
                ax.text(
                    0.5, 0.5, "Not in this run's output", transform=ax.transAxes, ha="center", fontsize=14
                )
                ax.set_title(title, fontsize=ctx.fonts["title"], loc="left")
                continue
            filled = ax.contourf(
                x, r.z_km, field, levels=style.levels, cmap=style.cmap, norm=style.norm, extend=style.extend
            )
            colorbar(fig, filled, ax, style, ctx.fonts)
            ax.axvline(0.0, color="k", lw=1.0, ls="--")
            ax.set_title(title, fontsize=ctx.fonts["title"], loc="left")
            ax.tick_params(labelsize=ctx.fonts["tick"])
        for ax in axs[-1]:
            ax.set_xlabel(
                "Distance from the gust front (km); negative: behind", fontsize=ctx.fonts["axis_label"]
            )
        for ax in axs[:, 0]:
            ax.set_ylabel("Height (km)", fontsize=ctx.fonts["axis_label"])
        fig.suptitle(
            f"{ctx.run.display_name}: mean structure of the {_part_note(ctx, part)}, {_period(ctx)} "
            f"({int(pick.sum())} outputs)",
            fontsize=ctx.fonts["suptitle"],
        )
        ctx.save(fig, suffix=part)


# --------------------------------------------------------------- comparisons
@dataclass(frozen=True)
class Member:
    run: RunInput
    reduced: fr.Reduced
    summary: mech.Summary
    values: dict[str, np.ndarray]

    @property
    def mean(self) -> dict[str, float]:
        return self.summary.mean


def _members(ctx: ExperimentContext, part: str) -> tuple[list[Member], list[str]]:
    """Runs with a usable chain, and why each other run was left out (also printed on the figures)."""
    members, notes = [], []
    for run in ctx.all_runs:
        try:
            with CM1File(run.files[0]) as cm1:
                unmet = ctx.spec.unmet(cm1)
            if unmet:
                notes.append(f"{run.name}: left out, files lack {', '.join(unmet)}")
                continue
            r = reduced(run, ctx)
        except (OSError, ValueError) as exc:
            notes.append(f"{run.name}: left out, {exc}")
            continue
        values = mech.series(r, ctx.options, part)
        summary = mech.summarize(r.seconds, values, ctx.options["period_s"])
        if summary.hours == 0:
            notes.append(
                f"{run.name}: left out, no gust front of {ctx.options['min_line_km']:g} km in {_period(ctx)}"
            )
            continue
        if not summary.covered:
            notes.append(f"{run.name}: output covers only {r.seconds[0]:g}-{r.seconds[-1]:g} s")
        if r.unreadable:
            notes.append(f"{run.name}: {len(r.unreadable)} unreadable file(s) left out")
        if r.missing:
            notes.append(f"{run.name}: output lacks {', '.join(r.missing)}; steps that need them are blank")
        members.append(Member(run, r, summary, values))
    for note in notes:
        log.warning("%s", note)
    if not members:
        raise ValueError("no run has a usable chain: " + "; ".join(notes))
    return members, notes


def _names(ctx: ExperimentContext, members: Sequence[Member]) -> list[str]:
    """Config labels inside one group; run names when several groups are compared, whose labels repeat."""
    labels = [m.run.display_name for m in members]
    return [m.run.name for m in members] if ctx.tag == "all" or len(set(labels)) < len(labels) else labels


def _footnote(fig, ctx, notes: Sequence[str], extra: str = "") -> None:
    text = "\n".join([*([extra] if extra else []), *notes])
    if text:
        fig.supxlabel(text, fontsize=ctx.fonts["tick"], x=0.01, ha="left")


@register("mechanism_compare_timeseries", MECHANISM, scope=Scope.EXPERIMENT, requires=fr.REQUIRES)
def mechanism_compare_timeseries(ctx: ExperimentContext) -> None:
    """Every step from updraft to swath through time, a line per run."""
    if len(ctx.all_runs) > MAX_LINES:
        log.warning("%s: %d runs cannot be told apart as lines; not drawn", ctx.spec.name, len(ctx.all_runs))
        return
    for part in mech.PARTS:
        members, notes = _members(ctx, part)
        fig, axs = _stage_axes()
        for ax, name in zip(axs.flat, mech.STAGES, strict=True):
            for m in members:
                lead = m.run is ctx.reference
                ax.plot(
                    m.reduced.seconds / 3600.0, m.values[name], color=m.run.color, lw=2.2 if lead else 1.4
                )
        _finish_stages(axs, ctx)
        handles = [
            Line2D([], [], color=m.run.color, lw=2.0, label=label)
            for m, label in zip(members, _names(ctx, members), strict=True)
        ]
        fig.legend(handles=handles, loc="outside lower center", ncols=6, fontsize=ctx.fonts["legend"])
        fig.suptitle(
            f"{ctx.tag}: from updraft to surface wind, {_part_note(ctx, part)}",
            fontsize=ctx.fonts["suptitle"],
        )
        _footnote(fig, ctx, notes)
        ctx.save(fig, suffix=part)


def _heatmap(
    ctx, table: np.ndarray, rows: Sequence[str], columns: Sequence[str], title: str, bar: str, notes, extra
):
    """Signed percentages with their values printed; the color saturates at the 90th percentile of |value|."""
    finite = np.abs(table[np.isfinite(table)])
    limit = max(10.0, float(np.ceil(np.percentile(finite, 90) / 5.0) * 5.0)) if finite.size else 10.0
    fig, ax = plt.subplots(figsize=(3.5 + 1.35 * len(columns), 3.2 + 0.48 * len(rows)), layout="constrained")
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="0.85")
    mesh = ax.imshow(np.ma.masked_invalid(table), cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    for (j, i), v in np.ndenumerate(table):
        if np.isfinite(v):
            ink = "white" if abs(v) > 0.65 * limit else "black"
            ax.text(
                i,
                j,
                "0" if abs(v) < 0.5 else f"{v:+.0f}",
                ha="center",
                va="center",
                color=ink,
                fontsize=ctx.fonts["tick"] + 1,
            )
    ax.set_xticks(range(len(columns)), columns, fontsize=ctx.fonts["tick"] + 1)
    ax.set_yticks(range(len(rows)), rows, fontsize=ctx.fonts["tick"] + 1)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(len(columns) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=2.0)
    ax.tick_params(which="both", length=0)
    cbar = fig.colorbar(mesh, ax=ax, extend="both", pad=0.02)
    cbar.set_label(bar, fontsize=ctx.fonts["axis_label"])
    fig.suptitle(title, fontsize=ctx.fonts["suptitle"])
    _footnote(fig, ctx, notes, extra)
    return fig


@register("mechanism_compare", MECHANISM, scope=Scope.EXPERIMENT, requires=fr.REQUIRES)
def mechanism_compare(ctx: ExperimentContext) -> None:
    """Change of every step from the reference run (percent), with all values and the environment in a CSV."""
    if ctx.reference is None:
        raise ValueError("needs a reference run (config 'reference' or --reference)")
    for part in mech.PARTS:
        members, notes = _members(ctx, part)
        base = next((m for m in members if m.run is ctx.reference), None)
        if base is None:
            raise ValueError(f"the reference run has no usable chain: {'; '.join(notes)}")
        others = [m for m in members if m is not base]
        labels = dict(zip((m.run.name for m in members), _names(ctx, members), strict=True))
        if others:
            with np.errstate(divide="ignore", invalid="ignore"):
                table = np.array(
                    [[100.0 * (m.mean[s] / base.mean[s] - 1.0) for s in mech.STAGES] for m in others]
                )
            fig = _heatmap(
                ctx,
                table,
                [labels[m.run.name] for m in others],
                [SHORT[s] for s in mech.STAGES],
                f"{ctx.tag}: change from {base.run.display_name}, "
                f"{_part_note(ctx, part)}, {_period(ctx)} mean",
                "Change (%)",
                notes,
                "Each column is one step, per metre of line. Swath growth is for the whole system.",
            )
            png = ctx.save(fig, suffix=part)
        else:
            raise ValueError("no run to compare with the reference: " + "; ".join(notes))
        environments = {m.run.name: mech.environment(m.reduced.base) for m in members}
        header = ["run", "label", "hours_with_front", "period_covered", *mech.ENVIRONMENT]
        header += [h for q in mech.QUANTITIES for h in (q, f"{q}_se")]
        rows = [
            [m.run.name, m.run.display_name, m.summary.hours, m.summary.covered]
            + [environments[m.run.name][e] for e in mech.ENVIRONMENT]
            + [v for q in mech.QUANTITIES for v in (m.mean[q], m.summary.error[q])]
            for m in members
        ]
        _write(png.with_suffix(".csv"), header, rows)


@register("mechanism_links", MECHANISM, scope=Scope.EXPERIMENT, requires=fr.REQUIRES)
def mechanism_links(ctx: ExperimentContext) -> None:
    """Each step against the one before it, a point per run, and each run's departure from the line."""
    for part in mech.PARTS:
        members, notes = _members(ctx, part)
        names = _names(ctx, members)
        same = mech.duplicates({m.run.name: m.mean for m in members})
        # A run that does not span the period is drawn, but does not shape the line.
        fitted = np.array([m.run.name not in same and m.summary.covered for m in members])
        notes = notes + [f"{a}: same simulation as {b}; counted once in the fits" for a, b in same.items()]
        fits = {}
        departures = np.full((len(members), len(mech.LINKS)), np.nan)
        fig, axs = plt.subplots(2, 5, figsize=(30, 13), layout="constrained")
        for n, (ax, (a, b)) in enumerate(zip(axs.flat, mech.LINKS, strict=True)):
            x, y = (np.array([m.mean[q] for m in members]) for q in (a, b))
            ex, ey = (np.array([m.summary.error[q] for m in members]) for q in (a, b))
            fit = fits[a, b] = mech.fit_link(x[fitted], y[fitted])
            for m, xi, yi, dx, dy in zip(members, x, y, np.nan_to_num(ex), np.nan_to_num(ey), strict=True):
                if np.isfinite(xi) and np.isfinite(yi):
                    ax.errorbar(
                        xi,
                        yi,
                        dy,
                        dx,
                        color=m.run.color,
                        marker=m.run.marker,
                        ms=11,
                        lw=0.8,
                        mec="k",
                        mew=0.6,
                    )
            title = f"{SHORT[a]} -> {SHORT[b]}".replace("\n", " ")
            if fit is not None:
                line = np.linspace(np.nanmin(x), np.nanmax(x), 50)
                ax.plot(line, fit.predict(line), color="0.4", lw=1.5, ls="--", zorder=0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    departures[:, n] = 100.0 * (y / fit.predict(x) - 1.0)
                title += f"\nslope {fit.slope:.2f}, rank r {fit.rank_r:.2f}, n = {fit.n}"
                worst = np.argsort(-np.abs(np.nan_to_num(departures[:, n])))[:3]
                for i in worst:
                    ax.annotate(
                        names[i],
                        (x[i], y[i]),
                        xytext=(8, 6),
                        textcoords="offset points",
                        fontsize=ctx.fonts["tick"] + 1,
                    )
            ax.set_title(title, fontsize=ctx.fonts["title"] - 2, loc="left")
            ax.set_xlabel(_label(a), fontsize=ctx.fonts["axis_label"] - 3)
            ax.set_ylabel(_label(b), fontsize=ctx.fonts["axis_label"] - 3)
            ax.grid(True, alpha=0.3)
        handles = [
            Line2D([], [], color=m.run.color, marker=m.run.marker, mec="k", mew=0.6, ms=10, ls="", label=name)
            for m, name in zip(members, names, strict=True)
        ]
        fig.legend(handles=handles, loc="outside right center", fontsize=ctx.fonts["legend"])
        fig.suptitle(
            f"{ctx.tag}: each step against the one before it, {_part_note(ctx, part)}, {_period(ctx)} mean",
            fontsize=ctx.fonts["suptitle"],
        )
        _footnote(
            fig, ctx, notes,
            "Bars: standard error of hourly means (change in time, not between storms). "
            "Dashed: robust fit in log space; slope 1 is proportional. The three farthest runs are named.",
        )  # fmt: skip
        ctx.save(fig, suffix=part)
        columns = [f"{SHORT[a]}\n-> {SHORT[b]}" for a, b in mech.LINKS]
        fig = _heatmap(
            ctx, departures, names, columns,
            f"{ctx.tag}: departure from the common line of each step, "
            f"{_part_note(ctx, part)}, {_period(ctx)} mean",
            "Departure (%)", notes,
            "How much larger or smaller each step is than the step before it predicts from all runs here.",
        )  # fmt: skip
        png = ctx.save(fig, suffix=f"departures_{part}")
        links = [f"{a}->{b}" for a, b in mech.LINKS]
        rows = [[m.run.name, *departures[i]] for i, m in enumerate(members)]
        for stat in ("slope", "rank_r", "n"):
            rows.append(
                [f"fit:{stat}", *(getattr(f, stat) if (f := fits[link]) else "" for link in mech.LINKS)]
            )
        _write(png.with_suffix(".csv"), ["run", *links], rows)
