"""Convection trailing a squall line: where it is, how strong it is, and what it adds to the wind swath.

Regions, for one output time
    The gust front is the forward (east) edge of the largest surface cold pool
    (lowest-level theta' <= ``cp_threshold_k``), followed row by row from the
    apex until it jumps by more than ``max_jump_km``, so the cold pools of cells
    beyond the ends of the line are not taken for the line. A front spanning
    less than ``min_line_km`` north to south is not a line yet: without this, the
    pool of one early cell would make every cell far west of it "trailing".
    Systems are assumed to move toward +x. Distance is the shortest distance to that curve, not the
    west-east distance, which is several times larger along the ends of a bow.

    ======== =====================================================================
    AHEAD    ahead of the front by more than ``trailing_km``, or no front exists
    LINE     within ``line_km`` of the front
    FLANK    ``line_km`` to ``trailing_km`` behind it: the rear of the line
    SHIELD   farther behind, near convection, inside the stratiform rain shield
    BAND     farther behind, near convection, rearward of the shield
    QUIET    farther behind, with no convection within ``near_km``
    ======== =====================================================================

    Convection is a column with an updraft of at least ``updraft_mps`` (1.5-12 km)
    or a downdraft of at least ``downdraft_mps`` (0-3 km). The shield reaches
    back from the apex as far as echo (composite reflectivity >= ``shield_dbz``)
    covers at least half of the line's north-south length.

Swath attribution
    CM1's ``sws`` holds the largest lowest-level wind speed at each point, sampled
    every model time step. Where it rises between two outputs, the new peak
    happened in that interval, and the point's region then says what set it. A
    point is trailing for an interval only if it was already trailing at the
    interval's start, so a line passing during the interval always gets the
    credit. The swath *without* trailing convection is the largest value set by
    any other region. This is bookkeeping on one simulation: it says what the
    trailing convection's winds added, not how the storm would have evolved
    without it.

    ``sws`` may be cumulative or restart at every output; both work. Peaks
    already in the first file are kept as an unattributed baseline (BEFORE).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np
from scipy import ndimage

from . import diagnostics
from .io import CM1File

UPDRAFT_LAYER_KM = (1.5, 12.0)
DOWNDRAFT_TOP_KM = 3.0
CORE_RADIUS_KM = 5.0  # a core is the strongest updraft within this distance
BASE_W_MPS = 2.0  # an updraft's base is where w falls below this, going down
BASE_SEARCH_KM = 3.0  # horizontal search around a core at each level, for tilted updrafts
SHIELD_COVER = 0.5
SHIELD_SMOOTH_KM = 20.0


class Region(IntEnum):
    BEFORE = 0  # swath only: set before the first interval, or never
    AHEAD = 1
    LINE = 2
    FLANK = 3
    SHIELD = 4
    BAND = 5
    QUIET = 6


TRAILING_CONVECTION = (Region.SHIELD, Region.BAND)
DEFAULTS: dict[str, Any] = {
    "cp_threshold_k": -1.0,
    "max_jump_km": 30.0,
    "min_line_km": 100.0,
    "line_km": 50.0,
    "trailing_km": 100.0,
    "near_km": 20.0,
    "updraft_mps": 5.0,
    "downdraft_mps": 5.0,
    "shield_dbz": 15.0,
}


# ------------------------------------------------------------------- regions
def gust_front(thpert: np.ndarray, threshold: float, max_jump: int) -> np.ndarray:
    """Column of the leading edge in each row, -1 in rows the line does not reach."""
    cold = thpert <= threshold
    labels, n = ndimage.label(cold)
    edge = np.full(thpert.shape[0], -1)
    if n == 0:
        return edge
    pool = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    rows = pool.any(axis=1)
    east = np.where(rows, pool.shape[1] - 1 - np.argmax(pool[:, ::-1], axis=1), -1)
    apex = int(east.argmax())
    edge[apex] = east[apex]
    for step in (1, -1):
        j = apex + step
        while 0 <= j < east.size and east[j] >= 0 and abs(east[j] - east[j - step]) <= max_jump:
            edge[j] = east[j]
            j += step
    return edge


def line_front(thpert: np.ndarray, opt: Mapping[str, Any], dx: float, dy: float) -> np.ndarray:
    """:func:`gust_front` with the options applied; all -1 while it is shorter than min_line_km."""
    edge = gust_front(thpert, opt["cp_threshold_k"], round(opt["max_jump_km"] / dx))
    if (edge >= 0).sum() * dy < opt["min_line_km"]:
        edge[:] = -1
    return edge


def front_distance(edge: np.ndarray, nx: int, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    """(distance to the front, True where behind it); distance is infinite without a front."""
    curve = np.zeros((edge.size, nx), dtype=bool)
    for j in np.flatnonzero(edge >= 0):
        # join each row to the one below, so the curve has no gaps
        other = edge[j - 1] if j > 0 and edge[j - 1] >= 0 else edge[j]
        curve[j, min(edge[j], other) : max(edge[j], other) + 1] = True
    if not curve.any():
        return np.full(curve.shape, np.inf), np.zeros(curve.shape, dtype=bool)
    dist, (_, nearest) = ndimage.distance_transform_edt(~curve, sampling=(dy, dx), return_indices=True)
    return dist, np.arange(nx)[None, :] <= nearest


def shield_edge(cref: np.ndarray, edge: np.ndarray, dbz: float, smooth: int) -> int:
    """Column of the rear (west) edge of the stratiform shield."""
    rows = np.flatnonzero(edge >= 0)
    if rows.size == 0:
        return cref.shape[1]
    cover = (cref[rows[0] : rows[-1] + 1] >= dbz).mean(axis=0)
    cover = ndimage.uniform_filter1d(cover, max(smooth, 1))
    apex = int(edge.max())
    wide = np.flatnonzero(cover[: apex + 1] >= SHIELD_COVER)
    if wide.size == 0:
        return apex
    i = int(wide[-1])  # rearward end of the stretch of wide echo nearest the apex
    while i > 0 and cover[i - 1] >= SHIELD_COVER:
        i -= 1
    return i


@dataclass
class Snapshot:
    """The fields of one output time that the analysis needs, on scalar points."""

    seconds: float
    dist: np.ndarray  # km from the gust front
    behind: np.ndarray
    edge: np.ndarray
    shield_i: int
    updraft: np.ndarray  # column maximum w in UPDRAFT_LAYER_KM
    downdraft: np.ndarray  # column minimum w below DOWNDRAFT_TOP_KM
    wind: np.ndarray  # lowest-level wind speed
    sws: np.ndarray
    cref: np.ndarray
    thpert: np.ndarray
    convection: np.ndarray = field(init=False)
    opt: Mapping[str, Any] = field(default_factory=lambda: DEFAULTS)
    spacing: tuple[float, float] = (1.0, 1.0)  # dy, dx in km

    def __post_init__(self) -> None:
        o = self.opt
        self.convection = (self.updraft >= o["updraft_mps"]) | (self.downdraft <= -o["downdraft_mps"])

    def to_convection(self, trailing_km: float, downdrafts_only: bool = False) -> np.ndarray:
        """Distance (km) to the nearest convective (or downdraft) column that is itself trailing."""
        source = self.downdraft <= -self.opt["downdraft_mps"] if downdrafts_only else self.convection
        source = source & self.behind & (self.dist > trailing_km)
        if not source.any():
            return np.full(source.shape, np.inf)
        return ndimage.distance_transform_edt(~source, sampling=self.spacing)

    def regions(self) -> np.ndarray:
        """Region of every point at this time."""
        return classify(self, self, self.opt)


def lowest_level_speed(cm1: CM1File, time: int) -> np.ndarray:
    """Wind speed on the lowest model level, the level of sws."""
    if cm1.has("uinterp", "vinterp"):
        return np.hypot(cm1.read("uinterp", time, level=0), cm1.read("vinterp", time, level=0))
    u, v = cm1.read("u", time, level=0), cm1.read("v", time, level=0)
    return np.hypot(0.5 * (u[:, 1:] + u[:, :-1]), 0.5 * (v[1:] + v[:-1]))


def read_snapshot(cm1: CM1File, time: int, opt: Mapping[str, Any]) -> Snapshot:
    if cm1.dx is None or cm1.dy is None:
        raise ValueError(f"{cm1.path.name}: trailing-convection analysis needs a uniform horizontal grid")
    dx, dy = cm1.dx / 1000.0, cm1.dy / 1000.0
    up = down = None
    for k, z in enumerate(cm1.z_km):
        if z > UPDRAFT_LAYER_KM[1]:
            break
        w = diagnostics.w_scalar(cm1, time, k)
        if z <= DOWNDRAFT_TOP_KM:
            down = w if down is None else np.fmin(down, w)
        if z >= UPDRAFT_LAYER_KM[0]:
            up = w if up is None else np.fmax(up, w)
    if up is None or down is None:
        raise ValueError(f"{cm1.path.name}: no model levels in the updraft or downdraft layer")
    thpert = cm1.read("thpert", time, level=0)
    cref = cm1.read("cref", time)
    edge = line_front(thpert, opt, dx, dy)
    dist, behind = front_distance(edge, cm1.x_km.size, dx, dy)
    return Snapshot(
        seconds=float(cm1.times[time]),
        dist=dist,
        behind=behind,
        edge=edge,
        shield_i=shield_edge(cref, edge, opt["shield_dbz"], round(SHIELD_SMOOTH_KM / dx)),
        updraft=up,
        downdraft=down,
        wind=lowest_level_speed(cm1, time),
        sws=cm1.read("sws", time),
        cref=cref,
        thpert=thpert,
        opt=opt,
        spacing=(dy, dx),
    )


def classify(
    start: Snapshot,
    end: Snapshot,
    opt: Mapping[str, Any],
    near: np.ndarray | None = None,
) -> np.ndarray:
    """Region of every point for the interval between two outputs (or one time, given twice).

    ``near`` is the distance to trailing convection at either end, if already known.
    """
    far = opt["trailing_km"]
    if near is None:
        near = end.to_convection(far)
        if start is not end:
            near = np.minimum(near, start.to_convection(far))
    out = np.full(end.dist.shape, Region.LINE, dtype=np.int8)
    out[end.behind & (end.dist > opt["line_km"])] = Region.FLANK
    out[~end.behind & (end.dist > far)] = Region.AHEAD
    trailing = start.behind & (start.dist > far)
    shield = np.arange(out.shape[1])[None, :] >= end.shield_i
    out[trailing & shield] = Region.SHIELD
    out[trailing & ~shield] = Region.BAND
    out[trailing & (near > opt["near_km"])] = Region.QUIET
    return out


# --------------------------------------------------------------------- swath
@dataclass
class Swath:
    """Running swath, what set each point's peak, and the swath without trailing convection."""

    total: np.ndarray
    without: np.ndarray
    setter: np.ndarray
    baseline: np.ndarray
    previous: np.ndarray  # sws as last read, to tell a cumulative field from a restarted one
    trailing_peak: np.ndarray  # largest value trailing convection set, 0 where it set none

    @classmethod
    def begin(cls, sws: np.ndarray) -> Swath:
        zero = np.zeros_like(sws)
        return cls(sws.copy(), sws.copy(), np.zeros(sws.shape, np.int8), sws.copy(), sws.copy(), zero)

    def add(self, sws: np.ndarray, region: np.ndarray) -> np.ndarray:
        """Take in one interval; returns where the swath rose."""
        cumulative = not np.any(sws < self.previous)
        raised = sws > self.total
        trailing = np.isin(region, TRAILING_CONVECTION)
        # A cumulative field says nothing new where it did not rise; one that
        # restarts gives this interval's own maximum everywhere.
        known = raised if cumulative else np.ones_like(raised)
        other = known & ~trailing
        self.without[other] = np.fmax(self.without[other], sws[other])
        mine = raised & trailing
        self.trailing_peak[mine] = sws[mine]
        self.setter[raised] = region[raised]
        self.total = np.fmax(self.total, sws)
        self.previous = sws
        return raised


# --------------------------------------------------------------------- cores
CORE_COLUMNS = ("seconds", "region", "x_km", "y_km", "w_max", "w_min_low", "wind_max", "cref", "base_km")


def updraft_cores(cm1: CM1File, time: int, snap: Snapshot, min_w: float) -> dict[str, np.ndarray]:
    """Updraft cores: local maxima of the column-maximum updraft, at least ``min_w``.

    Counting local maxima rather than connected areas keeps the merged updrafts
    of the line comparable with isolated cells. The downdraft and wind are the
    strongest within CORE_RADIUS_KM. The base is the lowest level reached going
    down from the level of the strongest w with w >= BASE_W_MPS nearby.
    """
    dy, dx = snap.spacing
    ry, rx = max(1, round(CORE_RADIUS_KM / dy)), max(1, round(CORE_RADIUS_KM / dx))
    box = (2 * ry + 1, 2 * rx + 1)
    up = snap.updraft
    jj, ii = np.nonzero((up >= min_w) & (up == ndimage.maximum_filter(up, box)))
    wind = ndimage.maximum_filter(snap.wind, box)
    down = ndimage.minimum_filter(snap.downdraft, box)
    by, bx = max(1, round(BASE_SEARCH_KM / dy)), max(1, round(BASE_SEARCH_KM / dx))
    oy, ox = (a.ravel() for a in np.mgrid[-by : by + 1, -bx : bx + 1])
    ny, nx = up.shape
    pj = np.clip(jj[:, None] + oy, 0, ny - 1)
    pi = np.clip(ii[:, None] + ox, 0, nx - 1)
    ktop = int(np.searchsorted(cm1.z_km, UPDRAFT_LAYER_KM[1], side="right"))
    near = np.zeros((ktop, jj.size), dtype=np.float32)
    if jj.size:
        for k in range(ktop):
            near[k] = diagnostics.w_scalar(cm1, time, k)[pj, pi].max(axis=1)
    base = np.full(jj.size, np.nan)
    for n in range(jj.size):
        k = int(near[:, n].argmax())
        while k > 0 and near[k - 1, n] >= BASE_W_MPS:
            k -= 1
        base[n] = cm1.z_km[k]
    return {
        "seconds": np.full(jj.size, snap.seconds),
        "region": snap.regions()[jj, ii],
        "x_km": cm1.x_km[ii],
        "y_km": cm1.y_km[jj],
        "w_max": up[jj, ii],
        "w_min_low": down[jj, ii],
        "wind_max": wind[jj, ii],
        "cref": snap.cref[jj, ii],
        "base_km": base,
    }


# ---------------------------------------------------------------------- run
@dataclass
class Result:
    x: np.ndarray
    y: np.ndarray
    cell_km2: float
    times: np.ndarray
    level_m: float
    swath: Swath
    rows: list[dict[str, float]]  # per interval, threshold and region
    sensitivity: list[dict[str, float]]
    cores: dict[str, np.ndarray]


def analyze(
    frames: Iterable[tuple[CM1File, int]],
    opt: Mapping[str, Any],
    thresholds: Sequence[float],
    core_w: float = 10.0,
    trailing_tests: Sequence[float] = (),
    near_tests: Sequence[float] = (),
) -> Result:
    """One pass over a run. ``frames`` yields (file, time index) in time order.

    ``trailing_tests`` and ``near_tests`` repeat the attribution with other
    values of ``trailing_km`` and ``near_km``.
    """
    variants = [dict(opt)]
    for key, values in (("trailing_km", trailing_tests), ("near_km", near_tests)):
        variants += [{**opt, key: float(v)} for v in values if float(v) != opt[key]]
    swaths: list[Swath] = []
    rows: list[dict[str, float]] = []
    cores: list[dict[str, np.ndarray]] = []
    times: list[float] = []
    prev: Snapshot | None = None
    prev_near: dict[float, np.ndarray] = {}
    x = y = None
    cell = level = 0.0
    for cm1, t in frames:
        snap = read_snapshot(cm1, t, opt)
        if prev is not None and snap.seconds <= prev.seconds:
            raise ValueError("output times must increase through the run")
        if x is None:
            x, y = cm1.x_km.copy(), cm1.y_km.copy()
            cell, level = cm1.dx * cm1.dy / 1e6, float(cm1.z_km[0]) * 1000.0
        cores.append(updraft_cores(cm1, t, snap, core_w))
        times.append(snap.seconds)
        near = {}
        for v in variants:
            if v["trailing_km"] not in near:
                near[v["trailing_km"]] = snap.to_convection(v["trailing_km"])
        now = classify(snap, snap, opt, near[opt["trailing_km"]])
        if prev is None:
            swaths = [Swath.begin(snap.sws) for _ in variants]
            rows += _tally(snap, now, None, None, None, 0.0, thresholds, cell)
        else:
            for n, (v, swath) in enumerate(zip(variants, swaths, strict=True)):
                far = v["trailing_km"]
                region = classify(prev, snap, v, np.minimum(near[far], prev_near[far]))
                before = swath.total
                raised = swath.add(snap.sws, region)
                if n == 0:
                    hours = (snap.seconds - prev.seconds) / 3600.0
                    rows += _tally(snap, now, region, before, raised, hours, thresholds, cell)
        prev, prev_near = snap, near
    if len(times) < 2:
        raise ValueError("swath attribution needs at least two output times")
    sensitivity = [
        {"trailing_km": v["trailing_km"], "near_km": v["near_km"], **summary}
        for v, s in zip(variants, swaths, strict=True)
        for summary in footprint(s, thresholds, cell)
    ]
    merged = {c: np.concatenate([d[c] for d in cores]) for c in CORE_COLUMNS}
    return Result(x, y, cell, np.asarray(times), level, swaths[0], rows, sensitivity, merged)


def _tally(snap, now, region, before, raised, hours, thresholds, cell) -> list[dict[str, float]]:
    """Areas (km2) per threshold and region for one output time and the interval ending there."""
    rows = []
    for limit in thresholds:
        windy = snap.wind >= limit
        for r in list(Region)[1:]:
            row = {"seconds": snap.seconds, "threshold": limit, "region": int(r)}
            here = windy & (now == r)
            row["instant_km2"] = here.sum() * cell
            row["exposure_km2h"] = row["instant_km2"] * hours
            if region is None:
                row |= {"new_km2": 0.0, "raised_km2": 0.0, "rehit_km2": 0.0}
            else:
                mine = region == r
                high = raised & mine & (snap.sws >= limit)
                row["new_km2"] = (high & (before < limit)).sum() * cell
                row["raised_km2"] = (high & (before >= limit)).sum() * cell
                # windy now, at points whose peak had already passed the limit
                row["rehit_km2"] = (here & (before >= limit)).sum() * cell
            rows.append(row)
    return rows


def footprint(swath: Swath, thresholds: Sequence[float], cell: float) -> list[dict[str, float]]:
    """Swath footprint with and without trailing convection, per threshold (km2)."""
    out = []
    mine = np.isin(swath.setter, TRAILING_CONVECTION)
    for limit in thresholds:
        high = swath.total >= limit
        total, start = high.sum() * cell, (swath.baseline >= limit).sum() * cell
        without = (swath.without >= limit).sum() * cell
        added = total - start
        out.append(
            {
                "threshold": limit,
                "baseline_km2": start,
                "total_km2": total,
                "without_km2": without,
                "added_km2": added,
                "trailing_added_km2": total - without,
                "trailing_share_of_added_pct": 100.0 * (total - without) / added if added > 0 else np.nan,
                "trailing_share_of_total_pct": 100.0 * (total - without) / total if total > 0 else np.nan,
                "trailing_set_peak_km2": (high & mine).sum() * cell,
            }
        )
    return out
