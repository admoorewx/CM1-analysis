"""Timeseries metrics, CSV output, and both plots end to end."""

import csv

import numpy as np
import pytest
from conftest import write_cm1_file, write_run

from cm1analysis import cli, registry, sections
from cm1analysis.io import CM1File
from cm1analysis.pipeline import RunInput
from cm1analysis.plots import timeseries as ts

SECTION_OPTS = {**registry.category_options("cross_section", {}), "window_km": 10.0}


def opts(**kw):
    base = {**registry.category_options("timeseries", {}), "section": SECTION_OPTS}
    return {**base, **kw}


@pytest.fixture(autouse=True)
def fresh_cache():
    ts._series.cache_clear()
    sections._placements.cache_clear()
    sections.clear_cache()
    yield


def test_metrics_match_direct_reductions(tmp_path):
    files = write_run(tmp_path / "ctl", ntimes=3)
    data = ts.series(RunInput("ctl", tuple(files)), list(ts.METRICS)[:4], opts())
    assert data.times.tolist() == [0.0, 3600.0, 7200.0]
    for n, path in enumerate(files):
        with CM1File(path) as cm1:
            assert data.values["max_sws"][n] == pytest.approx(cm1.read("sws").max())
            assert data.values["min_thpert"][n] == pytest.approx(cm1.read("thpert", level=0).min())
            assert data.values["max_sus"][n] == pytest.approx(cm1.read("sus").max())
            speed = np.hypot(cm1.read("u10"), cm1.read("v10"))
            assert data.values["max_wind"][n] == pytest.approx(speed.max())


def test_times_come_from_the_files_not_their_names(tmp_path):
    # file names out of step with model time (as with irregular output)
    write_cm1_file(tmp_path / "cm1out_000001.nc", times=(600.0,), fields=("sws",))
    write_cm1_file(tmp_path / "cm1out_000002.nc", times=(0.0, 300.0), fields=("sws",))
    run = RunInput.from_paths([tmp_path], "cm1out_*.nc")
    assert ts.series(run, ["max_sws"], opts()).times.tolist() == [0.0, 300.0, 600.0]


def test_extent_restricts_the_reduction(tmp_path):
    files = write_run(tmp_path / "ctl", ntimes=1)
    run = RunInput("ctl", tuple(files))
    full = ts.series(run, ["max_sws"], opts()).values["max_sws"][0]
    part = ts.series(run, ["max_sws"], opts(extent_km=[0.0, 1.5, 0.0, 1.5])).values["max_sws"][0]
    with CM1File(files[0]) as cm1:
        assert part == pytest.approx(cm1.read("sws", y=slice(0, 3), x=slice(0, 3)).max())
    assert part <= full


def test_missing_fields_skip_only_that_metric(tmp_path, caplog):
    files = write_run(tmp_path / "ctl", ntimes=2, fields=("sws", "u10", "v10"))
    data = ts.series(RunInput("ctl", tuple(files)), ["max_sws", "min_thpert"], opts())
    assert list(data.values) == ["max_sws"]
    assert "min_thpert skipped" in caplog.text
    with pytest.raises(ValueError, match="unknown metric"):
        ts.series(RunInput("ctl", tuple(files)), ["max_speed"], opts())


def test_run_timeseries_figure_and_csv(tmp_path):
    write_run(tmp_path / "data" / "ctl", ntimes=3)
    out = tmp_path / "out"
    assert cli.main(["run", "timeseries", str(tmp_path / "data" / "ctl"), "-o", str(out), "--dpi", "40"]) == 0
    png = out / "ctl" / "timeseries" / "timeseries" / "timeseries_ctl.png"
    assert png.exists()
    rows = list(csv.reader(png.with_suffix(".csv").open()))
    assert rows[0] == ["time_s", *ts.DEFAULT_METRICS]
    assert [r[0] for r in rows[1:]] == ["0", "3600", "7200"]


def test_experiment_comparison_aligns_runs_of_different_length(tmp_path):
    data = tmp_path / "data"
    write_run(data / "ctl", ntimes=3, seed=0)
    write_run(data / "a", ntimes=2, seed=5)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"output_dir: {tmp_path / 'out'}\ndpi: 40\nreference: control/ctl\nexperiments:\n"
        f"  control:\n    ctl: {{path: {data / 'ctl'}, color: k}}\n"
        f"  lr:\n    a: {{path: {data / 'a'}, color: red}}\n"
        "plots:\n  timeseries:\n    metrics: [max_wind, min_thpert]\n"
    )
    assert cli.main(["run", "timeseries", "-c", str(cfg), "-e", "lr", "--scope", "experiment"]) == 0
    folder = tmp_path / "out" / "lr" / "timeseries" / "compare_timeseries"
    assert sorted(p.name for p in folder.glob("*.png")) == [
        "compare_timeseries_lr_max_wind.png",
        "compare_timeseries_lr_min_thpert.png",
    ]
    rows = list(csv.reader((folder / "compare_timeseries_lr_max_wind.csv").open()))
    assert rows[0] == ["time_s", "ctl", "a"]
    assert rows[3][0] == "7200" and rows[3][2] == ""  # the shorter run is blank, not shifted


def test_severe_coverage_is_share_of_storm_area(tmp_path):
    from netCDF4 import Dataset

    path = write_cm1_file(tmp_path / "s.nc", fields=("u10", "v10", "cref"))
    with Dataset(path, "a") as ds:
        cref = np.zeros(ds["cref"].shape, "f4")
        cref[..., :4, :] = 45.0  # 4 rows x 8 cols = 32 storm cells
        ds["cref"][:] = cref
        u = np.full(ds["u10"].shape, 5.0, "f4")
        u[..., 0, :4] = 30.0  # 4 severe cells
        ds["u10"][:] = u
        ds["v10"][:] = 0.0
    data = ts.series(RunInput("s", (path,)), ["severe_coverage"], opts())
    assert data.values["severe_coverage"][0] == pytest.approx(100.0 * 4 / 32)


def test_system_speed_and_cold_pool_wind_follow_the_storm(tmp_path):
    from test_sections import SPEED, write_moving_storm

    files = write_moving_storm(tmp_path / "run", ntimes=3)
    data = ts.series(
        RunInput("run", tuple(files)),
        ["system_speed", "cold_pool_wind"],
        opts(lead_extent_km=3.0, lead_depth_km=1.5),
    )
    assert data.values["system_speed"] == pytest.approx([SPEED] * 3, rel=0.05)
    # u rises linearly from 5 to 25 m/s over the 5 levels; the highest level below 1.5 km is z = 1.4 km
    with CM1File(files[0]) as cm1:
        k = int(np.searchsorted(cm1.z_km, 1.5, side="right")) - 1
        expected = cm1.read("uinterp", level=k).max()
    assert data.values["cold_pool_wind"] == pytest.approx([expected] * 3, rel=1e-5)


def test_speed_vs_cold_pool_wind_plot(tmp_path):
    from test_sections import write_moving_storm

    write_moving_storm(tmp_path / "data" / "run", ntimes=3)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "output_dir: unused\nplots:\n  cross_section: {window_km: 10.0}\n"
        "  timeseries: {lead_extent_km: 3.0, lead_depth_km: 1.5}\n"
    )
    out = tmp_path / "out"
    args = [
        "run",
        "timeseries",
        str(tmp_path / "data" / "run"),
        "-o",
        str(out),
        "-c",
        str(cfg),
        "--dpi",
        "40",
        "--plots",
        "speed_vs_cold_pool_wind",
    ]
    assert cli.main(args) == 0
    png = out / "run" / "timeseries" / "speed_vs_cold_pool_wind" / "speed_vs_cold_pool_wind_run.png"
    rows = list(csv.reader(png.with_suffix(".csv").open()))
    assert rows[0] == ["time_s", "system_speed", "cold_pool_wind"] and len(rows) == 4


def _microphysics_storm(directory, ntimes=3):
    """The moving storm with rho = 1, rain only (1 g/kg), w = -3 m/s on the lowest two levels and +2 above,
    and constant cooling terms."""
    from netCDF4 import Dataset
    from test_sections import write_moving_storm

    files = write_moving_storm(directory, ntimes=ntimes)
    for path in files:
        with Dataset(path, "a") as ds:
            shape = ds["thpert"].shape
            rho = ds.createVariable("rho", "f4", ("time", "nk", "nj", "ni"))
            rho.units = "kg/m^3"
            rho[:] = 1.0
            for q in ("qc", "qi", "qs", "qg", "qhl"):
                ds[q][:] = 0.0
            ds["qr"][:] = 1e-3
            w = np.full(shape, 2.0, "f4")
            w[:, :2] = -3.0
            ds["winterp"][:] = w
            ds["cbudevp"][:] = -0.001
            ds["cbudmltg"][:] = -0.002
    return files


def test_section_means_of_flux_and_cooling(tmp_path):
    files = _microphysics_storm(tmp_path / "run")
    names = ["flux_up_qr", "flux_down_qr", "flux_up_total", "flux_down_total", "flux_up_qg"]
    names += ["cooling_cbudevp", "cooling_cbudmltg", "cooling_total"]
    data = ts.series(RunInput("run", tuple(files)), names, opts())
    with CM1File(files[0]) as cm1:
        dz = np.diff(cm1.zf_km)  # the synthetic grid is below top_km, so every level is in the slice
    low = dz[:2].sum() / dz.sum()  # thickness share of the downdraft levels
    # rho q w in g m-2 s-1: 1 kg/m3 * 1e-3 kg/kg * w m/s * 1000 g/kg
    assert data.values["flux_up_qr"] == pytest.approx([2.0 * (1 - low)] * 3, rel=1e-5)
    assert data.values["flux_down_qr"] == pytest.approx([-3.0 * low] * 3, rel=1e-5)
    assert data.values["flux_up_total"] == pytest.approx(data.values["flux_up_qr"])
    assert data.values["flux_down_total"] == pytest.approx(data.values["flux_down_qr"])
    assert data.values["flux_up_qg"] == pytest.approx([0.0] * 3)
    assert data.values["cooling_cbudevp"] == pytest.approx([3.6] * 3, rel=1e-5)  # K/h, positive cools
    assert data.values["cooling_total"] == pytest.approx([10.8] * 3, rel=1e-5)


def test_section_flux_and_cooling_plots(tmp_path):
    data = tmp_path / "data"
    _microphysics_storm(data / "ctl")
    _microphysics_storm(data / "a", ntimes=2)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"output_dir: {tmp_path / 'out'}\ndpi: 40\nreference: control/ctl\nexperiments:\n"
        f"  control:\n    ctl: {{path: {data / 'ctl'}, color: k}}\n"
        f"  lr:\n    a: {{path: {data / 'a'}, color: red}}\n"
        "plots:\n  cross_section: {window_km: 10.0}\n"
    )
    plots = "section_fluxes,section_cooling,compare_section_fluxes,compare_section_cooling"
    assert cli.main(["run", "timeseries", "-c", str(cfg), "-e", "lr", "--plots", plots]) == 0
    out = tmp_path / "out"
    for folder in ("a/timeseries/section_fluxes", "a/timeseries/section_cooling"):
        assert len(list((out / folder).glob("*.png"))) == 1
    flux_csv = out / "lr/timeseries/compare_section_fluxes/compare_section_fluxes_lr.csv"
    header = next(csv.reader(flux_csv.open()))
    assert "ctl:flux_up_qr" in header and "a:flux_down_total" in header
    rows = list(
        csv.reader((out / "lr/timeseries/compare_section_cooling/compare_section_cooling_lr.csv").open())
    )
    assert rows[0] == [
        "time_s",
        *(f"{r}:cooling_{t}" for t in ("total", "cbudevp", "cbudmltg") for r in ("ctl", "a")),
    ]


# ------------------------------------------------------------- disk cache
def _count_computes(monkeypatch):
    calls = []
    real = ts._file_series

    def counted(path, metrics, *args):
        calls.append((path.name, tuple(metrics)))
        return real(path, metrics, *args)

    monkeypatch.setattr(ts, "_file_series", counted)
    return calls


def test_disk_cache_reuses_values_in_a_later_job(tmp_path, monkeypatch):
    run = RunInput("ctl", tuple(write_run(tmp_path / "ctl", ntimes=3)))
    metrics = ["max_sws", "min_thpert", "system_speed"]
    plain = ts.series(run, metrics, opts())
    ts._series.cache_clear()
    calls = _count_computes(monkeypatch)
    first = ts.series(run, metrics, opts(), tmp_path / "cache")
    assert len(calls) == 3
    ts._series.cache_clear()  # a new process: only the disk cache is left
    sections._placements.cache_clear()
    again = ts.series(run, metrics, opts(), tmp_path / "cache")
    assert len(calls) == 3
    for data in (first, again):
        assert data.times.tolist() == plain.times.tolist()
        for m in metrics:
            np.testing.assert_array_equal(data.values[m], plain.values[m])


def test_disk_cache_computes_only_missing_metrics_and_files(tmp_path, monkeypatch):
    files = write_run(tmp_path / "ctl", ntimes=3)
    run = RunInput("ctl", tuple(files))
    cache = tmp_path / "cache"
    ts.series(run, ["max_sws"], opts(), cache)
    (entry,) = (cache / "series").iterdir()
    (entry / f"{files[2].stem}.npz").unlink()  # as if the job stopped before the last file
    ts._series.cache_clear()
    calls = _count_computes(monkeypatch)
    data = ts.series(run, ["max_sws", "min_thpert"], opts(), cache)
    resumed = [(files[2].name, ("max_sws", "min_thpert"))]
    assert calls == [(f.name, ("min_thpert",)) for f in files[:2]] + resumed
    assert data.values["min_thpert"].size == 3


def test_disk_cache_key_follows_files_and_options(tmp_path, monkeypatch):
    files = write_run(tmp_path / "ctl", ntimes=2)
    run = RunInput("ctl", tuple(files))
    cache = tmp_path / "cache"
    ts.series(run, ["max_sws"], opts(), cache)
    ts._series.cache_clear()
    calls = _count_computes(monkeypatch)
    ts.series(run, ["max_sws"], opts(extent_km=[0.0, 1.5, 0.0, 1.5]), cache)  # other options
    assert len(calls) == 2
    write_cm1_file(files[0], times=(0.0,), seed=5)  # rewritten output
    ts._series.cache_clear()
    ts.series(run, ["max_sws"], opts(), cache)
    assert len(calls) == 4
    assert len(list((cache / "series").iterdir())) == 3
