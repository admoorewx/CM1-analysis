"""What convection behind the line does to the cold pool, using the regions of :mod:`cm1analysis.trailing`.

Three measurements:

- :func:`cooling_by_region`: rho cp times CM1's ``cbud*`` rates, integrated over
  each region and layer (TW). It says where the cooling is, not where it goes.
- :func:`arrival_composite`: how the surface cold pool changes at a fixed point
  when trailing convection arrives, minus the change over the same period at
  points no convection came near. Those controls are matched on output time,
  distance from the gust front and theta' just before the arrival, so the
  steady recovery of the cold pool behind the line cancels.
- :func:`trajectories`: air parcels moved by the model wind between outputs
  (fourth-order Runge-Kutta, linear in space and time). With output every few
  minutes, single paths through convection are uncertain; use the statistics
  of many.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import diagnostics, trailing
from .io import CM1File
from .trailing import Region

COOLING_TERMS = ("cbudevp", "cbudmltg", "cbudmlth", "cbudsubg", "cbudsubh")


# ------------------------------------------------------------------- cooling
def cooling_by_region(
    cm1: CM1File, time: int, region: np.ndarray, split_km: float = 1.0
) -> dict[tuple[str, str], np.ndarray]:
    """{(term, 'low' or 'upper'): TW per Region}; low is below split_km, upper from there to 0 C.

    Positive cools. Density is the base state's, within a few percent of the actual.
    """
    ktop = diagnostics.freezing_level(cm1, time)
    if ktop is None:
        raise ValueError(f"{cm1.path.name}: cannot find the freezing level")
    theta0 = diagnostics.base_state_profile(cm1, "th", "thpert", time)
    p0 = diagnostics.base_state_profile(cm1, "prs", "prspert", time)
    rho = p0 / (diagnostics.RD * theta0 * (p0 / diagnostics.P00) ** (diagnostics.RD / diagnostics.CP))
    mass = rho * np.diff(cm1.zf_km) * 1000.0 * cm1.dx * cm1.dy  # kg per cell
    index = region.ravel()
    out = {}
    for term in COOLING_TERMS:
        if not cm1.has(term):
            continue
        for layer in ("low", "upper"):
            out[term, layer] = np.zeros(len(Region))
        for k in range(ktop):
            rate = cm1.read(term, time, level=k).ravel()
            watts = -np.bincount(index, rate, len(Region)) * mass[k] * diagnostics.CP
            out[term, "low" if cm1.z_km[k] <= split_km else "upper"] += watts / 1e12
    return out


# --------------------------------------------------------- arrival composite
@dataclass
class Composite:
    lags: np.ndarray  # output intervals relative to the arrival
    events: int  # grid points at which convection arrived, with controls
    blocks: int  # independent-ish areas they fall in
    event: dict[str, np.ndarray]  # mean change since the output before arrival
    control: dict[str, np.ndarray]
    low: dict[str, np.ndarray]  # 95% interval of event minus control
    high: dict[str, np.ndarray]


def arrival_composite(
    fields: Mapping[str, np.ndarray],
    near: np.ndarray,
    trailing_mask: np.ndarray,
    dist: np.ndarray,
    cell_km: float,
    pre: int = 3,
    post: int = 6,
    hit_km: float = 5.0,
    clear_km: float = 10.0,
    control_km: float = 20.0,
    cold_k: float = -1.0,
    dist_bin_km: float = 50.0,
    theta_bin_k: float = 1.0,
    block_km: float = 50.0,
    nboot: int = 1000,
    trigger: np.ndarray | None = None,
) -> Composite:
    """Composite of (time, y, x) ``fields`` (must include 'thpert') around arrivals of convection.

    An arrival is convection within ``hit_km`` after ``pre`` outputs with none
    within ``clear_km``. A control has none within ``control_km`` from ``pre``
    outputs before to ``post`` after. Both must be trailing, and in the cold
    pool, throughout the lead-up. The interval is a bootstrap over square
    blocks, because neighboring points share the same cells. ``trigger`` is the
    distance to whatever defines an arrival, if not all convection (``near``,
    which always defines the controls).
    """
    trigger = near if trigger is None else trigger
    nt, ny, nx = near.shape
    lags = np.arange(-pre, post + 1)
    names = list(fields)
    size = max(1, round(block_km / cell_km))
    jj, ii = np.mgrid[0:ny, 0:nx]
    block = (jj // size) * (nx // size + 1) + ii // size
    nblocks = int(block.max()) + 1
    count = np.zeros(nblocks)
    sums = {(n, w): np.zeros((lags.size, nblocks)) for n in names for w in ("event", "control")}
    theta = fields["thpert"]
    for n in range(pre, nt - post):
        base = trailing_mask[n - pre] & (theta[n - 1] <= cold_k) & np.isfinite(dist[n - 1])
        event = base & (trigger[n] <= hit_km) & (trigger[n - pre : n] > clear_km).all(axis=0)
        control = base & (near[n - pre : n + post + 1] > control_km).all(axis=0)
        if not event.any() or not control.any():
            continue
        d = (np.where(np.isfinite(dist[n - 1]), dist[n - 1], 0.0) // dist_bin_km).astype(np.int64)
        t = np.floor(theta[n - 1] / theta_bin_k).astype(np.int64)
        stratum = d * 1000 + (t + 500)
        keys, which = np.unique(stratum[control], return_inverse=True)
        have = np.bincount(which)
        pos = np.clip(np.searchsorted(keys, stratum[event]), 0, keys.size - 1)
        matched = (keys[pos] == stratum[event]) & (have[pos] >= 20)
        if not matched.any():
            continue
        pos, where = pos[matched], block[event][matched]
        count += np.bincount(where, minlength=nblocks)
        for name in names:
            f = fields[name]
            for m, lag in enumerate(lags):
                change = f[n + lag] - f[n - 1]
                sums[name, "event"][m] += np.bincount(where, change[event][matched], nblocks)
                mean = np.bincount(which, change[control]) / have
                sums[name, "control"][m] += np.bincount(where, mean[pos], nblocks)
    used = np.flatnonzero(count)
    if used.size == 0:
        raise ValueError("no arrival of trailing convection with matching control points")
    count = count[used]
    rng = np.random.default_rng(0)
    draw = rng.integers(0, used.size, (nboot, used.size))
    result: dict[str, dict[str, np.ndarray]] = {"event": {}, "control": {}, "low": {}, "high": {}}
    for name in names:
        e, c = sums[name, "event"][:, used], sums[name, "control"][:, used]
        result["event"][name] = e.sum(axis=1) / count.sum()
        result["control"][name] = c.sum(axis=1) / count.sum()
        boot = (e - c)[:, draw].sum(axis=2) / count[draw].sum(axis=1)
        result["low"][name], result["high"][name] = np.percentile(boot, [2.5, 97.5], axis=1)
    return Composite(lags, int(count.sum()), used.size, **result)


# -------------------------------------------------------------- trajectories
class WindField:
    """u, v, w of one output time on scalar points inside a window, for interpolation."""

    def __init__(self, cm1: CM1File, time: int, window, top_km: float):
        ys, xs = window
        self.x, self.y = cm1.x_km[xs], cm1.y_km[ys]
        nz = int(np.searchsorted(cm1.z_km, top_km, side="right"))
        self.z = np.concatenate([[0.0], cm1.z_km[:nz]])
        self.data = np.empty((3, nz + 1, self.y.size, self.x.size), dtype=np.float32)
        for n, name in enumerate(("uinterp", "vinterp", "winterp")):
            self.data[n, 1:] = cm1.read(name, time, level=slice(0, nz), y=ys, x=xs)
        self.data[:2, 0] = self.data[:2, 1]
        self.data[2, 0] = 0.0  # no flow through the ground

    def index(self, p: np.ndarray):
        """Lower corner and weights of points (x, y, z in km), and which are inside."""
        dx, dy = self.x[1] - self.x[0], self.y[1] - self.y[0]
        fx, fy = (p[0] - self.x[0]) / dx, (p[1] - self.y[0]) / dy
        inside = (fx >= 0) & (fx < self.x.size - 1) & (fy >= 0) & (fy < self.y.size - 1)
        inside &= p[2] < self.z[-1]
        fx, fy = np.where(inside, fx, 0.0), np.where(inside, fy, 0.0)
        z = np.where(inside, np.maximum(p[2], 0.0), 0.0)
        k = np.clip(np.searchsorted(self.z, z, side="right") - 1, 0, self.z.size - 2)
        i, j = fx.astype(int), fy.astype(int)
        wz = (z - self.z[k]) / (self.z[k + 1] - self.z[k])
        return (k, j, i), (wz, fy - j, fx - i), inside

    def at(self, corner, weights) -> np.ndarray:
        (k, j, i), (wz, wy, wx) = corner, weights
        out = 0.0
        for a, fa in ((0, 1 - wz), (1, wz)):
            for b, fb in ((0, 1 - wy), (1, wy)):
                for c, fc in ((0, 1 - wx), (1, wx)):
                    out = out + fa * fb * fc * self.data[:, k + a, j + b, i + c]
        return out


def _velocity(f0: WindField, f1: WindField, s: float, p: np.ndarray) -> np.ndarray:
    """Wind (km/s) at fraction s of the way from f0 to f1; NaN outside the window."""
    corner, weights, inside = f0.index(p)
    v = (1 - s) * f0.at(corner, weights) + s * f1.at(corner, weights)
    return np.where(inside, v / 1000.0, np.nan)


def trajectories(
    entries: Sequence[tuple[Path, int, float]],
    start: np.ndarray,
    window,
    backward: bool = False,
    top_km: float = 6.0,
    step_s: float = 30.0,
) -> np.ndarray:
    """Positions (output time, 3, parcel) in km at each entry (file, time index, seconds).

    Forward from the first entry, or backward from the last. Parcels that leave
    the window or rise above ``top_km`` become NaN.
    """
    order = list(range(len(entries)))[:: -1 if backward else 1]
    path = np.full((len(entries), *start.shape), np.nan)
    p = np.array(start, dtype=np.float64)
    path[order[0]] = p

    def load(n: int) -> WindField:
        with CM1File(entries[n][0]) as cm1:
            return WindField(cm1, entries[n][1], window, top_km)

    f0 = load(order[0])
    for a, b in zip(order[:-1], order[1:], strict=True):
        f1 = load(b)
        span = entries[b][2] - entries[a][2]  # negative going backward
        steps = max(1, round(abs(span) / step_s))
        h = span / steps
        for n in range(steps):
            s, ds = n / steps, 1.0 / steps
            k1 = _velocity(f0, f1, s, p)
            k2 = _velocity(f0, f1, s + ds / 2, p + h / 2 * k1)
            k3 = _velocity(f0, f1, s + ds / 2, p + h / 2 * k2)
            k4 = _velocity(f0, f1, s + ds, p + h * k3)
            p = p + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            p[2] = np.maximum(p[2], 0.0)
        path[b] = p
        f0 = f1
    return path


def sample(field: np.ndarray, x: np.ndarray, y: np.ndarray, p: np.ndarray, fill: Any) -> np.ndarray:
    """Nearest-point values of a (y, x) field at parcels p (x, y, z); ``fill`` where p is NaN."""
    ok = np.isfinite(p).all(axis=0)
    out = np.full(p.shape[1], fill)
    i = np.clip(np.rint((p[0, ok] - x[0]) / (x[1] - x[0])).astype(int), 0, x.size - 1)
    j = np.clip(np.rint((p[1, ok] - y[0]) / (y[1] - y[0])).astype(int), 0, y.size - 1)
    out[ok] = field[j, i]
    return out


class NoParcelsError(ValueError):
    """A period with nowhere to release parcels."""


def parcel_periods(
    seconds: Sequence[float], follow_s: float, every_s: float, start_s: float | None = None
) -> list[tuple[float, float]]:
    """(start, end) of periods of ``follow_s``, one every ``every_s``, the last ending with the run.

    None starts before ``start_s``. A run shorter than ``follow_s`` is one period.
    """
    if every_s <= 0 or follow_s <= 0:
        raise ValueError("follow_s and every_s must be positive")
    first = seconds[0] if start_s is None else max(seconds[0], float(start_s))
    end = seconds[-1]
    if end - follow_s < first:
        return [(first, end)]
    count = int((end - follow_s - first) // every_s) + 1
    return [(end - follow_s - n * every_s, end - n * every_s) for n in reversed(range(count))]


@dataclass
class ParcelStudy:
    """Parcels forward from trailing convection and backward from the leading cold pool."""

    seconds: np.ndarray
    heights: tuple[float, ...]
    forward_height: np.ndarray
    forward_dist: np.ndarray  # (time, parcel) km behind the front; negative ahead
    forward_lag: (
        np.ndarray
    )  # km west of the bow apex; unlike dist, unaffected by how far the tips are tracked
    forward_z: np.ndarray
    backward_height: np.ndarray
    backward_dist: np.ndarray
    backward_z: np.ndarray


def parcel_study(
    entries: Sequence[tuple[Path, int, float]],
    opt: Mapping[str, Any],
    heights: Sequence[float],
    hit_km: float = 5.0,
    lead_km: float = 20.0,
    spacing: int = 3,
) -> ParcelStudy:
    """Release parcels in and around trailing convection at the first output, and within
    ``lead_km`` behind the gust front at the last, every ``spacing`` grid points."""
    fronts, apex = [], []
    for path, index, _ in entries:
        with CM1File(path) as cm1:
            x, y, dx, dy = cm1.x_km, cm1.y_km, cm1.dx / 1000.0, cm1.dy / 1000.0
            edge = trailing.line_front(cm1.read("thpert", index, level=0), opt, dx, dy)
        apex.append(x[edge.max()] if edge.max() >= 0 else np.nan)
        dist, behind = trailing.front_distance(edge, x.size, dx, dy)
        fronts.append(np.where(behind, dist, -dist).astype(np.float32))
    with CM1File(entries[0][0]) as cm1:
        near = trailing.read_snapshot(cm1, entries[0][1], opt).to_convection(opt["trailing_km"])
    thin = np.zeros(near.shape, dtype=bool)
    thin[::spacing, ::spacing] = True
    signed = fronts[-1]

    def release(mask):
        j, i = np.nonzero(mask & thin)
        z = np.repeat(np.asarray(heights, dtype=float), j.size)
        return np.stack([np.tile(x[i], len(heights)), np.tile(y[j], len(heights)), z])

    ahead = release((near <= hit_km) & (fronts[0] > opt["trailing_km"]))
    lead = release((signed >= 0) & (signed <= lead_km))
    if ahead.shape[1] == 0 or lead.shape[1] == 0:
        raise NoParcelsError("no trailing convection at the first output, or no gust front at the last")
    span = entries[-1][2] - entries[0][2]
    margin = 0.06 * span  # room for 60 m/s
    both = np.concatenate([ahead, lead], axis=1)
    ys = _slice(y, both[1].min() - margin / 2, both[1].max() + margin / 2)
    xs = _slice(x, both[0].min() - margin / 2, both[0].max() + margin / 2)

    def follow(start, backward):
        path = trajectories(entries, start, (ys, xs), backward=backward)
        d = np.stack([sample(f, x, y, p, np.nan) for f, p in zip(fronts, path, strict=True)])
        return d, path[:, 2], np.asarray(apex)[:, None] - path[:, 0]

    fd, fz, lag = follow(ahead, False)
    bd, bz, _ = follow(lead, True)
    seconds = np.array([e[2] for e in entries])
    return ParcelStudy(seconds, tuple(heights), ahead[2], fd, lag, fz, lead[2], bd, bz)


def _slice(coord: np.ndarray, lo: float, hi: float) -> slice:
    return slice(int(np.searchsorted(coord, lo)), int(np.searchsorted(coord, hi, side="right")))
