"""Trailing-convection regions, swath attribution on hand-made cases, and the plots end to end."""

import csv

import numpy as np
import pytest
from conftest import NX, NY, write_cm1_file, write_run

from cm1analysis import cli
from cm1analysis import trailing as tr
from cm1analysis.io import CM1File
from cm1analysis.trailing import Region, Snapshot, Swath


def snapshot(front_i, ny=60, nx=400, cells=(), seconds=0.0, shield_i=0, **opt):
    """A straight north-south front at column front_i on a 1 km grid, with convective columns."""
    edge = np.full(ny, front_i)
    dist, behind = tr.front_distance(edge, nx, 1.0, 1.0)
    up = np.zeros((ny, nx))
    for j, i in cells:
        up[j, i] = 20.0
    zero = np.zeros((ny, nx))
    return Snapshot(
        seconds, dist, behind, edge, shield_i, up, zero, zero, zero, zero, zero, opt={**tr.DEFAULTS, **opt}
    )


def test_gust_front_follows_the_largest_pool_and_stops_at_a_jump():
    th = np.zeros((10, 100))
    th[2:8, 10:60] = -5.0
    th[5, 10:70] = -5.0  # apex
    th[8, 10:20] = -5.0  # same pool, but its edge jumps back 40 columns: not the line
    th[0, 90:95] = -5.0  # a small separate pool ahead
    edge = tr.gust_front(th, -1.0, max_jump=30)
    assert edge.tolist() == [-1, -1, 59, 59, 59, 69, 59, 59, -1, -1]
    assert (tr.gust_front(np.zeros((4, 5)), -1.0, 30) == -1).all()


def test_a_short_front_is_not_a_line():
    th = np.zeros((200, 100))
    th[20:60, 10:60] = -5.0
    assert (tr.line_front(th, tr.DEFAULTS, 1.0, 1.0) == -1).all()
    th[20:150, 10:60] = -5.0
    assert (tr.line_front(th, tr.DEFAULTS, 1.0, 1.0) >= 0).sum() == 130


def test_front_distance_is_the_shortest_distance():
    edge = np.arange(100)  # a front running diagonally
    dist, behind = tr.front_distance(edge, 100, 1.0, 1.0)
    assert dist[80, 40] == pytest.approx(40 / np.sqrt(2), abs=1.0)  # not the 40 km along the row
    assert behind[80, 40] and not behind[40, 80]
    dist, behind = tr.front_distance(np.full(5, -1), 6, 1.0, 1.0)
    assert np.isinf(dist).all() and not behind.any()


def test_shield_edge_is_where_echo_stops_spanning_half_the_line():
    cref = np.zeros((100, 300))
    cref[:, 150:280] = 30.0  # shield
    cref[40:60, 0:150] = 50.0  # narrow band behind it
    assert tr.shield_edge(cref, np.full(100, 270), 15.0, 1) == 150


def test_regions():
    snap = snapshot(300, cells=[(30, 50), (30, 150)], shield_i=120)
    r = snap.regions()
    assert r[30, 290] == Region.LINE and r[30, 310] == Region.LINE
    assert r[30, 220] == Region.FLANK
    assert r[30, 150] == Region.SHIELD
    assert r[30, 50] == Region.BAND and r[30, 65] == Region.BAND
    assert r[30, 100] == Region.QUIET
    far = snapshot(100).regions()
    assert far[30, 350] == Region.AHEAD


def test_interval_belongs_to_the_line_unless_trailing_at_its_start():
    start, end = snapshot(190, cells=[(30, 95)]), snapshot(210, cells=[(30, 95), (30, 85)])
    region = tr.classify(start, end, tr.DEFAULTS)
    assert region[30, 95] == Region.FLANK  # 95 km behind at the start, 115 km at the end
    assert region[30, 85] == Region.SHIELD


@pytest.mark.parametrize("cumulative", [True, False])
def test_swath_attribution(cumulative):
    # columns: line only; line then stronger trailing; line then weaker trailing; trailing only; baseline
    peaks = np.array([[0.0, 0, 0, 0, 40], [30, 27, 35, 5, 10], [3, 38, 28, 29, 20]])
    line = np.full(5, Region.LINE)
    band = np.full(5, Region.BAND)
    fields = np.maximum.accumulate(peaks) if cumulative else peaks
    s = Swath.begin(fields[0])
    s.add(fields[1], line)
    s.add(fields[2], band)
    assert s.total.tolist() == [30, 38, 35, 29, 40]
    assert s.without.tolist() == [30, 27, 35, 5, 40]
    assert s.setter.tolist() == [Region.LINE, Region.BAND, Region.LINE, Region.BAND, Region.BEFORE]
    f = tr.footprint(s, [26.0], cell=2.0)[0]
    assert (f["baseline_km2"], f["total_km2"], f["without_km2"]) == (2.0, 10.0, 8.0)
    assert f["trailing_added_km2"] == 2.0 and f["trailing_share_of_added_pct"] == 25.0
    assert f["trailing_set_peak_km2"] == 4.0


def test_restarting_sws_credits_a_line_peak_that_follows_trailing_wind():
    s = Swath.begin(np.array([10.0, 9.0]))
    s.add(np.array([40.0, 1.0]), np.full(2, Region.BAND))
    s.add(np.array([30.0, 1.0]), np.full(2, Region.LINE))
    assert s.without.tolist() == [30.0, 9.0]


def test_updraft_cores_are_local_maxima(tmp_path):
    x_km = np.arange(NX) * 4.0 + 2.0
    path = write_cm1_file(tmp_path / "a.nc", fields=("winterp",), x_km=x_km)
    snap = snapshot(NX - 1, ny=NY, nx=NX)
    snap.updraft[:] = 0.0
    snap.updraft[3, 1], snap.updraft[3, 2], snap.updraft[3, 6] = 30.0, 20.0, 12.0
    snap.spacing = (0.5, 4.0)
    with CM1File(path) as cm1:
        cores = tr.updraft_cores(cm1, 0, snap, 10.0)
    assert sorted(cores["w_max"].tolist()) == [12.0, 30.0]  # 20 m/s is beside a stronger one
    assert np.isfinite(cores["base_km"]).all()


def test_plots_end_to_end(tmp_path):
    fields = ("sws", "thpert", "cref", "winterp", "uinterp", "vinterp")
    write_run(tmp_path / "ctl", ntimes=3, fields=fields)
    config = tmp_path / "c.yaml"
    config.write_text(
        f"output_dir: {tmp_path / 'out'}\ndpi: 40\n"
        "plots: {trailing: {thresholds_mps: [15.0], core_mps: 1.0, "
        "trailing_km: 2.0, line_km: 1.0, min_line_km: 0}}\n"
    )
    plots = "trailing_regions,trailing_swath,trailing_wind_area,trailing_intensity"
    assert cli.main(["run", "trailing", str(tmp_path / "ctl"), "-c", str(config), "--plots", plots]) == 0
    out = tmp_path / "out" / "ctl" / "trailing"
    assert len(list((out / "trailing_regions").glob("*.png"))) == 3
    rows = list(csv.DictReader((out / "trailing_swath" / "trailing_swath_ctl.csv").open()))
    assert len(rows) == 6  # the configured values, 3 of trailing_km and 2 of near_km
    for row in rows:
        gained = float(row["total_km2"]) - float(row["without_km2"])
        assert float(row["trailing_added_km2"]) == pytest.approx(gained)
    assert (out / "trailing_wind_area" / "trailing_wind_area_ctl.csv").is_file()
    assert (out / "trailing_intensity" / "trailing_intensity_ctl.csv").is_file()


def test_one_output_time_is_rejected(tmp_path):
    path = write_cm1_file(
        tmp_path / "a.nc", fields=("sws", "thpert", "cref", "winterp", "uinterp", "vinterp")
    )
    with CM1File(path) as cm1, pytest.raises(ValueError, match="at least two"):
        tr.analyze([(cm1, 0)], tr.DEFAULTS, [26.0])
