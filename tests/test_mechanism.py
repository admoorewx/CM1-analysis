"""Front-relative sums and the chain of steps, checked on a storm whose answers are known by hand."""

import csv

import numpy as np
import pytest
from netCDF4 import Dataset

from cm1analysis import cli, frontal, mechanism
from cm1analysis.io import CM1File

NX, NY = 260, 120
ZF = np.array([0.0, 0.2, 0.8, 1.2, 2.8, 4.0, 8.0, 12.0])  # km
Z = 0.5 * (ZF[1:] + ZF[:-1])
OPT = frontal.DEFAULTS | mechanism.DEFAULTS
U0 = np.array([1.0, 8.0, 15.0, 25.0, 28.0, 30.0, 30.0])


def write_storm(path, seconds, front=150, strength=1.0, skew=0.0, drop=(), sws=None):
    """A line at column ``front`` (moving back ``skew`` columns per row) with uniform fields behind it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nz = Z.size
    edge = front - np.round(skew * np.arange(NY)).astype(int)
    d = edge[:, None] - np.arange(NX)[None, :]  # columns behind the front
    behind = np.broadcast_to(d >= 0, (nz, NY, NX))
    near = np.broadcast_to((d >= 0) & (d < 10), (nz, NY, NX))
    low = (Z < 3.0)[:, None, None]
    col = np.ones((nz, NY, NX))
    base = lambda prof: np.asarray(prof)[:, None, None] * col  # noqa: E731
    th0 = base(300.0 + 4.0 * Z)
    p0 = base(1e5 * np.exp(-Z / 8.0))
    qv0 = base(0.016 * np.exp(-Z / 2.5))
    thpert = np.where(behind & low, -8.0 * strength, 0.0)
    prspert = np.where(behind & low, 400.0 * strength, 0.0)
    w = np.where(near, 5.0 * strength, np.where(behind, -0.5 * strength, 0.0))
    u = base(U0) + np.where(behind & low, 20.0 * strength, 0.0)
    speed0 = np.abs(u[0])
    fields = {
        "th": th0 + thpert, "thpert": thpert, "prs": p0 + prspert, "prspert": prspert, "qv": qv0,
        "qvpert": 0 * col, "uinterp": u, "vinterp": 0 * col, "winterp": w,
        "qg": np.where(near, 0.004 * strength, 0.0), "qr": np.where(near, 0.002, 0.0),
        "cbudevp": np.where(behind, -0.001 * strength, 0.0),
        "cbudmltg": np.where(behind, -0.002 * strength, 0.0),
        "mptend": np.where(behind, -0.004 * strength, 0.001),
    }  # fmt: skip
    flat = {
        "sws": speed0 if sws is None else sws, "cpc": np.where(d >= 0, 30.0 * strength, 0.0),
        "cph": np.where(d >= 0, 2000.0, 0.0),
    }  # fmt: skip
    with Dataset(path, "w") as ds:
        for name, n in (
            ("ni", NX),
            ("nj", NY),
            ("nk", nz),
            ("nip1", NX + 1),
            ("njp1", NY + 1),
            ("nkp1", nz + 1),
            ("time", None),
        ):
            ds.createDimension(name, n)

        def var(name, dims, values, units):
            v = ds.createVariable(name, "f4", dims)
            v.units = units
            v[:] = values

        var("xh", ("ni",), np.arange(NX) + 0.5, "km")
        var("xf", ("nip1",), np.arange(NX + 1), "km")
        var("yh", ("nj",), np.arange(NY) + 0.5, "km")
        var("z", ("nk",), Z, "km")
        var("zf", ("nkp1",), ZF, "km")
        var("time", ("time",), [seconds], "seconds")
        for name, a in fields.items():
            if name not in drop:
                units = "kg/kg" if name.startswith("q") else "1"
                var(name, ("time", "nk", "nj", "ni"), a[None], units)
        for name, a in flat.items():
            if name not in drop:
                var(name, ("time", "nj", "ni"), a[None], "m/s")
        ustag = np.repeat(base(U0), 2, axis=2)[:, :, : NX + 1]
        var("u", ("time", "nk", "nj", "nip1"), ustag[None], "m/s")
        for name in ("v", "vpert"):
            var(name, ("time", "nk", "njp1", "ni"), np.zeros((1, nz, NY + 1, NX)), "m/s")
        if "upert" not in drop:
            var("upert", ("time", "nk", "nj", "nip1"), 0 * ustag[None], "m/s")
    return path


def write_storm_run(folder, n=4, step=3600.0, **kw):
    """Output every hour from 1 h, the front moving 36 km (10 m/s) each time."""
    return tuple(
        write_storm(folder / f"cm1out_{i + 1:06d}.nc", (i + 1) * step, front=120 + 36 * i, **kw)
        for i in range(n)
    )


def test_steps_match_hand_calculation(tmp_path):
    r = frontal.reduce_run(write_storm_run(tmp_path / "ctl"), OPT)
    s = {k: v[1] for k, v in mechanism.series(r, OPT).items()}
    base = r.base
    p = base["p0"] + np.where(Z < 3.0, 400.0, 0.0)
    th = base["th0"] - np.where(Z < 3.0, 8.0, 0.0)
    rho = p / (287.04 * th * (p / 1e5) ** (287.04 / 1005.7) * (1 + 0.61 * base["qv0"]))
    dz = np.diff(ZF) * 1000.0

    assert s["line_km"] == pytest.approx(NY)
    assert s["span_km"] == pytest.approx(NY)
    # 10 km of 5 m/s updraft, and 40 km of -0.5 m/s, per metre of line
    assert s["air_up"] == pytest.approx((rho * 5.0 * 10e3).max() / 1e3, rel=1e-4)
    assert s["air_down"] == pytest.approx((rho[Z <= 3] * 0.5 * 40e3).max() / 1e3, rel=1e-4)
    assert s["condensate_up"] == pytest.approx((rho * 5.0 * 0.006 * 10e3).max(), rel=1e-4)
    assert s["cooling"] == pytest.approx((rho * dz).sum() * 1005.7 * 0.003 * 50e3 / 1e6, rel=1e-4)
    assert s["cooling_evap"] == pytest.approx(s["cooling"] / 3, rel=1e-4)
    assert s["cooling_melt"] == pytest.approx(s["cooling"] * 2 / 3, rel=1e-4)
    assert s["mp_cooling"] == pytest.approx(s["cooling"] * 4 / 3, rel=1e-4)  # warming ahead is not counted
    assert s["graupel_hail"] == pytest.approx((rho * dz).sum() * 0.004 * 10e3 / 1e3, rel=1e-4)
    assert s["cold_pool_c"] == pytest.approx(30.0)
    assert s["cold_pool_depth"] == pytest.approx(2.0)
    assert s["pressure_rise"] == pytest.approx(4.0, rel=1e-4)
    assert s["jet"] == pytest.approx(45.0)  # 25 + 20 at 2 km
    assert s["sfc_wind"] == pytest.approx(21.0)
    assert s["sfc_to_1km"] == pytest.approx(21.0 / 35.0)
    assert s["stability_1km"] == pytest.approx(4.0 * 0.9, rel=1e-3)
    assert s["severe_width"] == 0.0
    assert s["storm_speed"] == pytest.approx(10.0)
    assert s["jet_minus_speed"] == pytest.approx(35.0)
    assert s["updraft_tilt_km"] == pytest.approx(0.0, abs=1e-6)  # upright
    core = mechanism.series(r, OPT, "core")
    assert core["air_up"][1] == pytest.approx(s["air_up"], rel=1e-6)  # the storm is uniform along the line
    assert core["line_km"][1] < s["line_km"]


def test_amounts_are_per_metre_of_front_not_per_row(tmp_path):
    """A front at 45 degrees is longer than its north-south span, and the storm behind it is as deep."""
    path = write_storm(tmp_path / "a" / "cm1out_000001.nc", 3600.0, front=230, skew=1.0)
    s = mechanism.series(frontal.reduce_run((path,), OPT), OPT)
    assert s["span_km"][0] == NY
    # The triangles beyond each end of the strip are lost, so the length falls a little short.
    assert NY < s["line_km"][0] < NY * np.sqrt(2)


def test_nothing_is_measured_without_a_line(tmp_path):
    path = write_storm(tmp_path / "a" / "cm1out_000001.nc", 3600.0, strength=0.0)
    r = frontal.reduce_run((path,), OPT)
    s = mechanism.series(r, OPT)
    assert all(np.isnan(s[name][0]) for name in mechanism.STAGES)
    assert mechanism.summarize(r.seconds, s, (0.0, 7200.0)).hours == 0


def test_swath_is_the_same_whether_sws_accumulates_or_restarts(tmp_path):
    def swath(columns):
        a = np.zeros((NY, NX))
        a[:, columns] = 30.0
        return a

    steps = [slice(0, 10), slice(10, 40), slice(30, 50)]
    runs = {}
    for name, fields in {
        "restarts": [swath(c) for c in steps],
        "cumulative": [np.maximum.accumulate([swath(c) for c in steps])[i] for i in range(3)],
    }.items():
        files = [
            write_storm(tmp_path / name / f"f{i}.nc", 3600.0 * (i + 1), sws=a) for i, a in enumerate(fields)
        ]
        runs[name] = frontal.reduce_run(tuple(files), OPT)
        assert runs[name].data["swath_km2"][:, 0].tolist() == [10 * NY, 40 * NY, 50 * NY]
        assert (runs[name].data["swath_km2"][:, 1] == 0).all()
    rate = mechanism.series(runs["restarts"], OPT)["swath_rate"]
    assert np.isnan(rate[0]) and rate[1:] == pytest.approx([30 * NY / 1e3, 10 * NY / 1e3])


def test_saved_sums_are_reused_until_the_file_changes(tmp_path, monkeypatch):
    files = write_storm_run(tmp_path / "ctl", n=2)
    first = frontal.reduce_run(files, OPT, tmp_path / "cache")
    frontal._reduce_run.cache_clear()
    reads = []
    real = frontal.reduce_time
    monkeypatch.setattr(frontal, "reduce_time", lambda *a: reads.append(1) or real(*a))
    again = frontal.reduce_run(files, OPT, tmp_path / "cache")
    assert not reads
    assert all(np.array_equal(first.data[k], again.data[k], equal_nan=True) for k in first.data)
    write_storm(files[1], 7200.0, front=150, strength=1.2)
    frontal._reduce_run.cache_clear()
    changed = frontal.reduce_run(files, OPT, tmp_path / "cache")
    assert len(reads) == 1
    assert changed.data["thpert"][1].min() < first.data["thpert"][1].min()


def test_worker_processes_give_the_same_answer(tmp_path):
    files = write_storm_run(tmp_path / "ctl", n=3)
    one, two = (frontal.reduce_run(files, OPT, workers=n) for n in (1, 2))
    assert all(np.array_equal(one.data[k], two.data[k], equal_nan=True) for k in one.data)


def test_a_truncated_file_is_left_out_and_named(tmp_path):
    files = write_storm_run(tmp_path / "ctl", n=3)
    files[1].write_bytes(files[1].read_bytes()[:-20000])
    r = frontal.reduce_run(files, OPT)
    assert r.seconds.tolist() == [3600.0, 10800.0]
    assert r.unreadable == (files[1].name,)


OPTIONAL = ("upert", "qg", "qr", "cbudevp", "cbudmltg")


def test_a_run_without_hydrometeors_or_cooling_keeps_its_other_steps(tmp_path):
    full = frontal.reduce_run(write_storm_run(tmp_path / "full"), OPT)
    part = frontal.reduce_run(write_storm_run(tmp_path / "part", drop=OPTIONAL), OPT)
    assert full.missing == []
    assert part.missing == ["hydrometeors", "cooling terms (cbud*)"]
    a, b = mechanism.series(full, OPT), mechanism.series(part, OPT)
    blank = {"condensate_up", "cooling", "cooling_evap", "cooling_melt", "cooling_low", "graupel_hail"}
    blank |= {"condensate_per_air", "cooling_per_condensate", "shear_over_c"}
    for name in mechanism.QUANTITIES:
        if name in blank:
            assert np.isnan(b[name]).all() and np.isfinite(a[name]).all()
        else:
            np.testing.assert_allclose(a[name], b[name], err_msg=name)


def test_initial_wind_without_upert_is_the_corner_column(tmp_path):
    with CM1File(write_storm(tmp_path / "f.nc", 0.0, front=-1, drop=("upert",))) as cm1:
        assert not cm1.has("upert")
        assert frontal.base_profiles(cm1)["u0"] == pytest.approx(U0)
    with CM1File(write_storm(tmp_path / "late.nc", 300.0, drop=("upert",))) as cm1:
        assert np.isnan(frontal.base_profiles(cm1)["u0"]).all()  # unknown, not the changed wind


def test_fields_missing_from_one_file_are_blank_only_there(tmp_path):
    files = write_storm_run(tmp_path / "ctl", n=3)
    write_storm(files[2], 10800.0, front=192, drop=OPTIONAL)
    r = frontal.reduce_run(files, OPT)
    assert np.isfinite(mechanism.series(r, OPT)["cooling"]).tolist() == [True, True, False]
    assert "hydrometeors at some times" in r.missing


def test_zones_must_fit_the_bins(tmp_path):
    with pytest.raises(ValueError, match="multiple of bin_km"):
        frontal.bin_edges(OPT | {"line_km": 52.0})


def test_environment(tmp_path):
    with CM1File(write_storm(tmp_path / "a" / "f.nc", 0.0)) as cm1:
        env = mechanism.environment(frontal.base_profiles(cm1))
    assert env["shear_0_6km"] == pytest.approx(29.0)
    assert env["u_sfc"] == 1.0
    assert env["qv_sfc"] == pytest.approx(16.0 * np.exp(-0.1 / 2.5), rel=1e-4)


def test_cape():
    z = np.arange(0.025, 18.0, 0.1)
    temp = np.maximum(303.0 - 7.5 * z, 210.0)
    p = 1e5 * np.exp(-np.cumsum(9.81 * np.gradient(z * 1000.0) / (287.04 * temp)))
    moist = np.where(z < 1.0, 0.016, 0.004)
    unstable = mechanism.cape(z, p, temp, moist)
    assert 2500.0 < unstable < 5500.0
    assert mechanism.cape(z, p, np.maximum(303.0 - 8.0 * z, 210.0), moist) > unstable  # steeper lapse rate
    assert mechanism.cape(z, p, temp, 0.5 * moist) < 0.5 * unstable  # drier air
    assert mechanism.cape(z, p, np.full(z.size, 303.0), moist) == 0.0  # isothermal


def test_summary_uses_only_the_period_and_flags_short_output():
    t = np.arange(0, 10 * 3600 + 1, 300.0)
    values = {"line_km": np.full(t.size, 500.0), "x": t / 3600.0}
    s = mechanism.summarize(t, values, (7200.0, 28800.0))
    assert s.mean["x"] == pytest.approx(5.0, abs=0.05)
    assert s.hours == pytest.approx(6.0) and s.covered
    assert s.error["x"] == pytest.approx(np.std(np.arange(6), ddof=1) / np.sqrt(6))
    short = t <= 24300
    s = mechanism.summarize(t[short], {k: v[short] for k, v in values.items()}, (7200.0, 28800.0))
    assert not s.covered


def test_fit_recovers_a_power_law_despite_one_outlier():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    y = 3.0 * x**0.5
    y[3] *= 0.5
    fit = mechanism.fit_link(x, y)
    assert fit.slope == pytest.approx(0.5, abs=0.02)
    assert y[3] / fit.predict(x)[3] == pytest.approx(0.5, abs=0.02)
    assert mechanism.fit_link(x[:3], y[:3]) is None


def test_duplicate_runs_are_found():
    a = dict.fromkeys(mechanism.STAGES, 1.0)
    assert mechanism.duplicates({"DL4": a, "other": a | {"jet": 2.0}, "DLM10": dict(a)}) == {"DLM10": "DL4"}


@pytest.fixture
def config(tmp_path):
    strengths = {"ctl": 1.0, "a1": 0.9, "a2": 0.8, "b1": 1.1, "b2": 0.7}
    for name, strength in strengths.items():
        write_storm_run(tmp_path / name, strength=strength)
    write_storm_run(tmp_path / "bad", drop=("qvpert",))
    write_storm_run(tmp_path / "part", strength=0.6, drop=OPTIONAL)
    path = tmp_path / "cfg.yaml"
    path.write_text(
        "output_dir: out\nreference: control/ctl\ndpi: 40\n"
        "experiments:\n  control: {ctl: {path: ctl}}\n"
        "  a: {a1: {path: a1, label: weak}, a2: {path: a2, label: weaker}, bad: {path: bad}}\n"
        "  b: {b1: {path: b1, label: weak}, b2: {path: b2}, part: {path: part}}\n"
        "plots: {mechanism: {period_s: [3600, 14400], thresholds_mps: [15, 18]}}\n"
    )
    return path


def read(path):
    with path.open() as f:
        return {row["run"]: row for row in csv.DictReader(f)}


def test_plots_end_to_end(config, tmp_path, caplog):
    out = tmp_path / "out"
    run = ["run", "mechanism", "-c", str(config)]
    assert cli.main([*run, str(tmp_path / "ctl")]) == 0
    assert (out / "ctl/mechanism/mechanism_timeseries/mechanism_timeseries_ctl.csv").is_file()
    assert (out / "ctl/mechanism/mechanism_composite/mechanism_composite_ctl_core.png").is_file()

    # One group: the run without a needed field is named, not dropped in silence.
    assert cli.main([*run, "-e", "a", "--scope", "experiment"]) == 0
    assert "bad: left out, files lack qvpert" in caplog.text
    rows = read(out / "a/mechanism/mechanism_compare/mechanism_compare_a_line.csv")
    assert list(rows) == ["ctl", "a1", "a2"]
    ratio = float(rows["a2"]["cold_pool_c"]) / float(rows["ctl"]["cold_pool_c"])
    assert ratio == pytest.approx(0.8, abs=1e-3)

    # Every group together.
    assert cli.main([*run, "-e", "all", "--scope", "experiment"]) == 0
    rows = read(out / "all/mechanism/mechanism_links/mechanism_links_all_departures_line.csv")
    assert list(rows) == ["ctl", "a1", "a2", "b1", "b2", "part", "fit:slope", "fit:rank_r", "fit:n"]
    assert rows["part"]["cooling->cold_pool_c"] == "" != rows["part"]["mp_cooling->cold_pool_c"]
    assert "part: output lacks hydrometeors, cooling terms (cbud*)" in caplog.text
    assert cli.main([*run, str(tmp_path / "part")]) == 0
    # Cooling and C both scale with storm strength (air density changes the cooling slightly).
    assert float(rows["fit:slope"]["cooling->cold_pool_c"]) == pytest.approx(1.0, abs=0.05)


def test_all_rejects_a_run_name_used_twice(tmp_path):
    from cm1analysis.config import ConfigError, load_config

    path = tmp_path / "c.yaml"
    path.write_text("output_dir: o\nexperiments:\n  a: {r1: {path: /x}}\n  b: {r1: {path: /y}}\n")
    with pytest.raises(ConfigError, match="more than one"):
        load_config(path).experiment("all")
