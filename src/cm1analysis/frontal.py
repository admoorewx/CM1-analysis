"""Front-relative sums of a run: every field binned by distance from the gust front and height.

One output time holds tens of gigabytes; what the mechanism analysis needs from
it is how much air, condensate, cooling and momentum there is at each distance
behind the gust front, along the whole line. :func:`reduce_time` forms those
sums in one pass, and :func:`reduce_run` keeps them on disk per output file, so
comparisons between runs never reread the model output.

The gust front is that of :mod:`cm1analysis.trailing` (lowest-level theta' <=
``cp_threshold_k``, followed from the apex). Distance is the shortest distance
to it, negative ahead, in bins of ``bin_km``. Only rows the front reaches count.
Each sum is split into the ``core`` (rows within ``core_km`` of the apex) and the
rest of the line; index 1 of the first horizontal axis is the core.

Totals are per metre of line, so long and short lines can be compared. The length
is the area within ``line_km`` behind the front divided by ``line_km``.

Arrays of :class:`Reduced` have a leading time axis; 3-D sums are (time, z, part,
bin) and 2-D ones (time, part, bin). They are sums over grid points; divide by
``n`` for a mean.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import diagnostics, trailing
from .diagnostics import CP, EPS_VIRTUAL, P00, RD, G
from .io import CM1File

log = logging.getLogger(__name__)

COOLING_TERMS = ("cbudevp", "cbudmltg", "cbudmlth", "cbudsubg", "cbudsubh")
SPECIES = ("qc", "qr", "qi", "qs", "qg", "qhl", "qh")
# Hydrometeors and the cooling terms are used where a run has them (see Reduced.missing).
REQUIRES = [
    "sws", "thpert", "th", "prs", "prspert", "qv", "qvpert", "uinterp", "vinterp", "winterp",
]  # fmt: skip
DEFAULTS: dict[str, Any] = {
    "cp_threshold_k": trailing.DEFAULTS["cp_threshold_k"],
    "max_jump_km": trailing.DEFAULTS["max_jump_km"],
    "min_line_km": trailing.DEFAULTS["min_line_km"],
    "bin_km": 5.0,
    "ahead_km": 30.0,  # how far ahead of the front the bins reach
    "behind_km": 100.0,  # and behind
    "line_km": 50.0,  # the line's length is the area this far behind the front, divided by this
    "core_km": 50.0,  # rows this close to the apex are the core
    "top_km": 12.0,
    "jet_top_km": 3.0,
    "thresholds_mps": (26.0, 33.5),
}


@dataclass(frozen=True)
class Reduced:
    """Sums of one run over its output times (see the module docstring for shapes)."""

    seconds: np.ndarray
    edges_km: np.ndarray  # distance bin edges, negative ahead of the front
    z_km: np.ndarray
    dz_m: np.ndarray
    cell_m2: float
    base: dict[str, np.ndarray]  # initial-state profiles on every model level
    data: dict[str, np.ndarray]
    unreadable: tuple[str, ...] = ()

    @property
    def centers_km(self) -> np.ndarray:
        return 0.5 * (self.edges_km[1:] + self.edges_km[:-1])

    @property
    def missing(self) -> list[str]:
        """Optional inputs that some or all of the run's output lacks."""
        groups = {
            "hydrometeors": [f"up_{q}" for q in SPECIES],
            "cooling terms (cbud*)": COOLING_TERMS,
            "mptend": ["mp_cooling"],
        }
        out = []
        for label, names in groups.items():
            have = [self.data[n] for n in names if n in self.data]
            if not have:
                out.append(label)
            elif any(np.isnan(a).any() for a in have):
                out.append(f"{label} at some times")
        return out


def bin_edges(opt: Mapping[str, Any]) -> np.ndarray:
    step = float(opt["bin_km"])
    for key in ("ahead_km", "behind_km", "line_km"):
        if abs(opt[key] / step - round(opt[key] / step)) > 1e-6:
            raise ValueError(f"{key} ({opt[key]:g}) must be a multiple of bin_km ({step:g})")
    if opt["line_km"] > opt["behind_km"]:
        raise ValueError("line_km must not exceed behind_km")
    return np.arange(-round(opt["ahead_km"] / step), round(opt["behind_km"] / step) + 1) * step


def base_profiles(cm1: CM1File) -> dict[str, np.ndarray]:
    """The horizontally uniform initial state: z (km), theta (K), p (Pa), qv (kg/kg), u and v (m/s).

    Without upert or vpert the wind is that of the corner column at t = 0, and NaN in later output,
    where the storm has already changed the wind there.
    """
    pairs = {"th0": ("th", "thpert"), "p0": ("prs", "prspert"), "qv0": ("qv", "qvpert")}
    out = {key: diagnostics.base_state_profile(cm1, *pair) for key, pair in pairs.items()}
    for key, total, pert, scalar in (("u0", "u", "upert", "uinterp"), ("v0", "v", "vpert", "vinterp")):
        if cm1.has(total, pert):
            out[key] = diagnostics.base_state_profile(cm1, total, pert)
        elif cm1.times[0] == 0:
            out[key] = cm1.read(scalar, 0, y=0, x=0, dtype=np.float64)
        else:
            out[key] = np.full(cm1.z_km.size, np.nan)
    return {"z": np.asarray(cm1.z_km), **out}


# ----------------------------------------------------------------- one time
def reduce_time(cm1: CM1File, time: int, opt: Mapping[str, Any], base: Mapping) -> dict[str, np.ndarray]:
    if cm1.dx is None or cm1.dy is None:
        raise ValueError(f"{cm1.path.name}: front-relative sums need a uniform horizontal grid")
    dx, dy = cm1.dx / 1000.0, cm1.dy / 1000.0
    edges = bin_edges(opt)
    nbins = edges.size - 1
    ntop = _ntop(cm1, opt)
    names3 = _names3(cm1)
    thresholds = opt["thresholds_mps"]
    names2 = ["sfc_wind", "jet", "cpc", "cph", *(f"severe{i}" for i in range(len(thresholds)))]
    out = {name: np.zeros((ntop, 2, nbins)) for name in names3}
    out |= {name: np.zeros((2, nbins)) for name in ("n", *names2)}
    out |= {"apex_x": np.array(np.nan), "span_km": np.array(0.0)}

    edge = trailing.line_front(cm1.read("thpert", time, level=0), opt, dx, dy)
    rows = np.flatnonzero(edge >= 0)
    if rows.size == 0:
        return out
    apex = int(edge.argmax())
    out["apex_x"] = np.array(cm1.x_km[edge[apex]])
    out["span_km"] = np.array(rows.size * dy)

    dist, behind = trailing.front_distance(edge, cm1.x_km.size, dx, dy)
    signed = np.where(behind, dist, -dist)
    # The front itself (0) belongs to the first bin behind it.
    use = (signed >= edges[0]) & (signed < edges[-1]) & (edge >= 0)[:, None]
    jj, ii = np.nonzero(use)
    window = slice(jj.min(), jj.max() + 1), slice(ii.min(), ii.max() + 1)
    where = np.flatnonzero(use[window])
    which = np.searchsorted(edges, signed[jj, ii], side="right") - 1
    label = which + nbins * (np.abs(jj - apex) * dy <= opt["core_km"])

    def read(name: str, level: int | None = None) -> np.ndarray:
        field = cm1.read(name, time, level=level, y=window[0], x=window[1], dtype=np.float64)
        return field.ravel()[where]

    def total(values: np.ndarray) -> np.ndarray:
        return np.bincount(label, values, 2 * nbins).reshape(2, nbins)

    out["n"] = np.bincount(label, minlength=2 * nbins).reshape(2, nbins).astype(float)
    for name in ("cpc", "cph"):
        out[name] = total(read(name)) if cm1.has(name) else np.full((2, nbins), np.nan)

    jet = np.zeros(where.size)
    for k in range(ntop):
        thp, qvp, pp = read("thpert", k), read("qvpert", k), read("prspert", k)
        u, v, w = read("uinterp", k), read("vinterp", k), read("winterp", k)
        speed = np.hypot(u, v)
        p, qv = base["p0"][k] + pp, base["qv0"][k] + qvp
        temp = (base["th0"][k] + thp) * (p / P00) ** (RD / CP)
        rho = p / (RD * temp * (1.0 + EPS_VIRTUAL * qv))
        up, down = rho * np.maximum(w, 0.0), rho * np.minimum(w, 0.0)
        condensate = np.zeros_like(rho)
        level: dict[str, np.ndarray] = {}
        for q in SPECIES:
            if cm1.has(q):
                mixing = read(q, k)
                condensate += mixing
                level[f"path_{q}"] = rho * mixing
                level[f"up_{q}"] = up * mixing
        level |= {
            "air_up": up, "air_down": down, "thpert": thp, "prspert": pp, "u": u, "speed": speed, "w": w,
            "rho_w": up + down, "rho_w_u": (up + down) * u,
            "buoyancy": G * (thp / base["th0"][k] + EPS_VIRTUAL * qvp - condensate),
        }  # fmt: skip
        for term in COOLING_TERMS:
            if cm1.has(term):
                level[term] = -rho * CP * read(term, k)  # W m-3, positive cools
        if cm1.has("mptend"):
            level["mp_cooling"] = -rho * CP * np.minimum(read("mptend", k), 0.0)
        for name in names3:
            out[name][k] = total(level[name])
        if cm1.z_km[k] <= opt["jet_top_km"]:
            jet = np.maximum(jet, speed)
        if k == 0:
            out["sfc_wind"] = total(speed)
            for i, threshold in enumerate(thresholds):
                out[f"severe{i}"] = total((speed >= threshold).astype(float))
    out["jet"] = total(jet)
    return out


def _ntop(cm1: CM1File, opt: Mapping[str, Any]) -> int:
    return max(1, int(np.searchsorted(cm1.z_km, opt["top_km"], side="right")))


def _names3(cm1: CM1File) -> list[str]:
    names = ["air_up", "air_down", "thpert", "prspert", "u", "speed", "w", "rho_w", "rho_w_u", "buoyancy"]
    names += [f"{kind}_{q}" for q in SPECIES if cm1.has(q) for kind in ("path", "up")]
    names += [t for t in COOLING_TERMS if cm1.has(t)]
    return names + (["mp_cooling"] if cm1.has("mptend") else [])


# ------------------------------------------------------------------ one run
def _reduce_file(path: Path, frozen: tuple, store: Path | None) -> dict[str, np.ndarray] | str:
    """Sums of every time of one file, from the store if there; a message if the file cannot be read."""
    opt = dict(frozen)
    entry = None if store is None else store / f"{path.stem}.npz"
    try:
        stat = path.stat()
        stamp = np.array([stat.st_size, stat.st_mtime_ns])
        if entry is not None and (saved := _load(entry, stamp)) is not None:
            return saved
        with CM1File(path) as cm1:
            base = base_profiles(cm1)
            times = [reduce_time(cm1, t, opt, base) for t in range(cm1.ntimes)]
            # The swath reaches a threshold once any output's sws has, so one bit per point is enough.
            sws = [cm1.read("sws", t) for t in range(cm1.ntimes)]
            hits = [[np.packbits(field >= t) for t in opt["thresholds_mps"]] for field in sws]
            ntop = _ntop(cm1, opt)
            out = {f"d_{name}": np.stack([t[name] for t in times]) for name in times[0]}
            out |= {f"b_{name}": prof for name, prof in base.items()}
            out |= {
                "seconds": np.asarray(cm1.times),
                "z_km": np.asarray(cm1.z_km[:ntop]),
                "dz_m": np.diff(cm1.zf_km)[:ntop] * 1000.0,
                "cell_m2": np.array(cm1.dx * cm1.dy),
                "swath_bits": np.array(hits),
            }
    except (OSError, RuntimeError) as exc:  # truncated or damaged netCDF
        return f"{path.name}: {exc}"
    if entry is not None:
        entry.parent.mkdir(parents=True, exist_ok=True)
        tmp = entry.with_name(f"{entry.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, stamp=stamp, **out)
        os.replace(tmp, entry)
    return out


def _load(entry: Path, stamp: np.ndarray) -> dict[str, np.ndarray] | None:
    try:
        with np.load(entry) as data:
            if np.array_equal(data["stamp"], stamp):
                return {name: data[name] for name in data.files if name != "stamp"}
    except (OSError, ValueError, KeyError, EOFError):
        pass
    except Exception as exc:  # a damaged zip archive raises its own error types
        log.warning("ignoring unreadable cache file %s (%s)", entry, exc)
    return None


def _freeze(opt: Mapping[str, Any]) -> tuple:
    return tuple((k, tuple(opt[k]) if isinstance(opt[k], list) else opt[k]) for k in sorted(DEFAULTS))


@lru_cache(maxsize=1)
def _code_hash() -> str:
    """Of the code the sums depend on; code that only uses the sums may change freely."""
    parts = [Path(__file__).read_text()]
    used = (
        trailing.gust_front, trailing.line_front, trailing.front_distance, diagnostics.base_state_profile,
    )  # fmt: skip
    parts += [inspect.getsource(f) for f in used]
    return hashlib.sha1("".join(parts).encode()).hexdigest()[:12]


def store_directory(cache_dir: Path, files: tuple[Path, ...], opt: Mapping[str, Any]) -> Path:
    folder = Path(files[0]).resolve().parent
    key = json.dumps([str(folder), _freeze(opt), _code_hash()], default=str)
    return Path(cache_dir) / "frontal" / f"{folder.name}-{hashlib.sha1(key.encode()).hexdigest()[:16]}"


def job_workers() -> int:
    """Processes to use by default: the job's CPUs inside a SLURM job, otherwise one."""
    slurm = os.environ.get("SLURM_CPUS_PER_TASK", "")
    return max(1, int(slurm)) if slurm.isdigit() else 1


def reduce_run(
    files: tuple[Path, ...], opt: Mapping[str, Any], cache_dir: Path | None = None, workers: int | None = None
) -> Reduced:
    return _reduce_run(tuple(files), _freeze(opt), cache_dir, workers or job_workers())


@lru_cache(maxsize=64)
def _reduce_run(files: tuple[Path, ...], frozen: tuple, cache_dir: Path | None, workers: int) -> Reduced:
    opt = dict(frozen)
    edges = bin_edges(opt)
    store = None if cache_dir is None else store_directory(cache_dir, files, opt)
    args = files, [frozen] * len(files), [store] * len(files)
    if workers > 1 and len(files) > 1:
        with ProcessPoolExecutor(min(workers, len(files))) as pool:
            return _combine(files, edges, pool.map(_reduce_file, *args), opt)
    return _combine(files, edges, map(_reduce_file, *args), opt)


def _join(parts, name: str) -> np.ndarray:
    """One field over all files, NaN at the times of files that lack it."""
    shape = next(p[name].shape[1:] for p in parts if name in p)
    return np.concatenate(
        [p[name] if name in p else np.full((p["seconds"].size, *shape), np.nan) for p in parts]
    )


def _combine(files, edges, parts, opt) -> Reduced:
    kept, unreadable, areas, swath = [], [], [], None
    for path, part in zip(files, parts, strict=True):
        if isinstance(part, str):
            log.warning("left out unreadable file %s", part)
            unreadable.append(path.name)
            continue
        # sws may be cumulative or restart at each output; accumulating the points is right for both.
        for bits in part.pop("swath_bits"):
            swath = bits if swath is None else swath | bits
            areas.append(np.bitwise_count(swath).sum(axis=1) * float(part["cell_m2"]) / 1e6)
        kept.append(part)
    if not kept:
        raise ValueError(f"no readable files among {files[0].parent}")
    seconds = np.concatenate([p["seconds"] for p in kept])
    if (np.diff(seconds) <= 0).any():
        raise ValueError(f"{files[0].parent}: output times do not increase")
    names = dict.fromkeys(n for p in kept for n in p if n.startswith("d_"))
    data = {n[2:]: _join(kept, n) for n in names}
    data["swath_km2"] = np.asarray(areas)
    first = kept[0]
    return Reduced(
        seconds=seconds,
        edges_km=edges,
        z_km=first["z_km"],
        dz_m=first["dz_m"],
        cell_m2=float(first["cell_m2"]),
        base={n[2:]: first[n] for n in first if n.startswith("b_")},
        data=data,
        unreadable=tuple(unreadable),
    )
