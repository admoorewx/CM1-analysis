"""Cooling budget, arrival composite and trajectories against cases with known answers."""

import csv

import numpy as np
import pytest
from conftest import NX, NY, write_cm1_file, write_run
from netCDF4 import Dataset

from cm1analysis import cli
from cm1analysis import trailing_coldpool as cp
from cm1analysis.io import CM1File
from cm1analysis.trailing import Region


def test_cooling_is_split_by_region_and_layer(tmp_path):
    fields = ("th", "thpert", "prs", "prspert", "cbudevp")
    path = write_cm1_file(tmp_path / "a.nc", fields=fields)
    with Dataset(path, "a") as ds:
        ds["th"][:], ds["thpert"][:] = 300.0, 0.0
        ds["prs"][:], ds["prspert"][:] = 90000.0, 0.0
        ds["prs"][:, -1] = 40000.0  # top level is below 0 C
        ds["cbudevp"][:] = -0.001
    region = np.full((NY, NX), int(Region.LINE))
    region[:, :2] = int(Region.BAND)
    with CM1File(path) as cm1:
        out = cp.cooling_by_region(cm1, 0, region, split_km=1.0)
    t = 300.0 * 0.9 ** (287.04 / 1005.7)
    column = 1005.7 * 0.001 * 90000.0 / (287.04 * t) * 400.0  # W m-2 of one 400 m layer
    cell = 500.0**2
    low, upper = out["cbudevp", "low"], out["cbudevp", "upper"]  # levels 0.2, 0.6, 1.0 | 1.4 km
    assert low[Region.BAND] == pytest.approx(3 * column * cell * 2 * NY / 1e12, rel=1e-4)
    assert low[Region.LINE] == pytest.approx(3 * low[Region.BAND], rel=1e-6)
    assert upper[Region.BAND] == pytest.approx(low[Region.BAND] / 3, rel=1e-4)


def test_composite_recovers_an_imposed_effect_over_a_background_trend():
    nt, ny, nx = 14, 60, 120
    t = np.arange(nt)[:, None, None]
    theta = np.broadcast_to(-8.0 + 0.1 * t, (nt, ny, nx)).copy()  # everything warms 0.1 K per output
    near = np.full((nt, ny, nx), 100.0)
    near[5:, :, :40] = 2.0  # convection arrives in the west at output 5
    theta[5:, :, :40] += 1.5
    c = cp.arrival_composite(
        {"thpert": theta}, near, np.ones(near.shape, bool), np.full(near.shape, 150.0), 1.0, nboot=50
    )
    assert c.events == ny * 40
    k = list(c.lags).index(0)
    assert c.control["thpert"][k] == pytest.approx(0.1)
    diff = c.event["thpert"] - c.control["thpert"]
    assert diff[:k] == pytest.approx(0.0, abs=1e-9) and diff[k:] == pytest.approx(1.5)
    assert c.low["thpert"][k] == pytest.approx(1.5) and c.high["thpert"][k] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="no arrival"):
        cp.arrival_composite(
            {"thpert": theta}, near * 0 + 100, np.ones(near.shape, bool), np.full(near.shape, 150.0), 1.0
        )


def wind_files(tmp_path, speeds):
    """Files 100 s apart with uniform eastward wind of the given speeds."""
    entries = []
    for n, u in enumerate(speeds):
        path = write_cm1_file(
            tmp_path / f"cm1out_{n + 1:06d}.nc", (100.0 * n,), ("uinterp", "vinterp", "winterp"), seed=n
        )
        with Dataset(path, "a") as ds:
            ds["uinterp"][:], ds["vinterp"][:], ds["winterp"][:] = u, 0.0, 0.0
        entries.append((path, 0, 100.0 * n))
    return entries


def test_trajectories_forward_and_backward(tmp_path):
    entries = wind_files(tmp_path, [4.0, 8.0, 8.0])  # linear in time: 0.6 km, then 0.8 km
    full = (slice(None), slice(None))
    start = np.array([[1.0, 3.4], [1.5, 1.5], [0.5, 0.5]])
    path = cp.trajectories(entries, start, full, top_km=2.0)
    assert path[:, 0, 0] == pytest.approx([1.0, 1.6, 2.4])
    assert path[:, 1:, 0] == pytest.approx(np.tile([1.5, 0.5], (3, 1)))
    assert np.isnan(path[-1, 0, 1])  # left the 4 km domain
    back = cp.trajectories(entries, path[-1, :, :1], full, backward=True, top_km=2.0)
    assert back[0, :, 0] == pytest.approx([1.0, 1.5, 0.5])


def test_wind_is_interpolated_and_no_air_crosses_the_ground(tmp_path):
    path = write_cm1_file(tmp_path / "a.nc", fields=("uinterp", "vinterp", "winterp"))
    with Dataset(path, "a") as ds:
        z = np.asarray(ds["z"][:])
        ds["uinterp"][:] = (10.0 * z)[None, :, None, None]
        ds["winterp"][:] = -5.0
    with CM1File(path) as cm1:
        f = cp.WindField(cm1, 0, (slice(None), slice(None)), 2.0)
    corner, weights, inside = f.index(np.array([[2.1, 2.1, 9.0], [1.1, 1.1, 1.0], [0.8, 0.1, 0.5]]))
    v = f.at(corner, weights)
    assert inside.tolist() == [True, True, False]
    assert v[0, 0] == pytest.approx(8.0, rel=1e-5)
    assert v[2, 1] == pytest.approx(-2.5, rel=1e-5)  # halfway from the ground to the lowest level


def test_cooling_plot_end_to_end(tmp_path):
    fields = ("sws", "thpert", "cref", "winterp", "uinterp", "vinterp", "th", "prs", "prspert", "cbudevp")
    files = write_run(tmp_path / "ctl", ntimes=2, fields=fields)
    for path in files:
        with Dataset(path, "a") as ds:
            ds["prs"][:, -1] = 40000.0
    args = ["run", "trailing", str(tmp_path / "ctl"), "-o", str(tmp_path / "out"), "--dpi", "40"]
    assert cli.main([*args, "--plots", "trailing_cooling"]) == 0
    out = tmp_path / "out" / "ctl" / "trailing" / "trailing_cooling" / "trailing_cooling_ctl.csv"
    rows = list(csv.DictReader(out.open()))
    assert {r["layer"] for r in rows} == {"low", "upper"} and all(r["term"] == "cbudevp" for r in rows)


def test_parcel_periods_end_with_the_run():
    times = np.arange(0.0, 36001.0, 300.0)
    periods = cp.parcel_periods(times, 5100.0, 3600.0)
    assert periods[-1] == (30900.0, 36000.0) and periods[0] == (2100.0, 7200.0)
    assert len(periods) == 9
    assert cp.parcel_periods(times, 5100.0, 3600.0, start_s=27300)[0] == (27300.0, 32400.0)
    assert cp.parcel_periods([29700.0, 34800.0], 5100.0, 3600.0) == [(29700.0, 34800.0)]
    assert cp.parcel_periods([0.0, 600.0], 5100.0, 3600.0) == [(0.0, 600.0)]
