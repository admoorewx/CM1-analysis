import pytest
from conftest import DX_KM, write_cm1_file, write_run

from cm1analysis import registry
from cm1analysis.io import CM1File
from cm1analysis.pipeline import RunInput, Settings, run_experiment, run_plots, window_for
from cm1analysis.registry import Scope


def test_window_for_extent(cm1_path):
    with CM1File(cm1_path) as cm1:
        ys, xs = window_for(cm1, [0.5, 2.0, 0.0, 1.0])  # x points 0.75..1.75, y 0.25..0.75
        assert cm1.x_km[xs].tolist() == pytest.approx([0.75, 1.25, 1.75])
        assert cm1.y_km[ys].tolist() == pytest.approx([0.25, 0.75])
        with pytest.raises(ValueError, match="fewer than 2"):
            window_for(cm1, [0.0, 0.3, 0.0, 3.0])
        with pytest.raises(ValueError, match="xmin, xmax"):
            window_for(cm1, [0.0, 1.0])


def test_run_input_from_directory_and_files(tmp_path):
    files = write_run(tmp_path / "control", ntimes=2)
    run = RunInput.from_paths([tmp_path / "control"], "cm1out_*.nc")
    assert run.name == "control" and run.files == tuple(files)
    assert RunInput.from_paths(files[::-1], "x", name="c").files == tuple(files)
    with pytest.raises(FileNotFoundError):
        RunInput.from_paths([tmp_path / "nope.nc"], "x")


def test_resolve_options(clean_registry):
    clean_registry.common_options("planar", {"extent_km": None})
    clean_registry.register("a", "planar", options={"level_km": None})(lambda ctx: None)
    clean_registry.register("b", "planar")(lambda ctx: None)
    spec = clean_registry.get("a")
    assert clean_registry.resolve_options(spec, {}) == {"extent_km": None, "level_km": None}
    merged = clean_registry.resolve_options(spec, {"extent_km": [0, 1, 0, 1], "a": {"level_km": 1.0}})
    assert merged == {"extent_km": [0, 1, 0, 1], "level_km": 1.0}
    # a per-plot block may also override the common options for that plot only
    assert clean_registry.resolve_options(spec, {"a": {"extent_km": [0, 2, 0, 2]}})["extent_km"] == [
        0,
        2,
        0,
        2,
    ]
    with pytest.raises(ValueError, match="unknown key"):
        clean_registry.resolve_options(spec, {"extnt_km": 1})
    with pytest.raises(ValueError, match="unknown option"):
        clean_registry.resolve_options(spec, {"a": {"level": 1}})
    with pytest.raises(ValueError, match="redefines common"):
        clean_registry.register("c", "planar", options={"extent_km": 1})(lambda ctx: None)


def test_derived_requirements(clean_registry, tmp_path):
    clean_registry.register("w", "planar", requires=["low_level_wind"])(lambda ctx: None)
    with CM1File(write_cm1_file(tmp_path / "a.nc", fields=("u", "v"))) as cm1:
        assert [s.name for s in clean_registry.check(cm1)[0]] == ["w"]
    with CM1File(write_cm1_file(tmp_path / "b.nc", fields=("cref",))) as cm1:
        _, skipped = clean_registry.check(cm1)
    assert skipped == {"w": ["low_level_wind (u10+v10 or uinterp+vinterp or u+v)"]}


def _settings(tmp_path, **kw):
    return Settings(output_dir=tmp_path / "out", dpi=40, **kw)


def test_run_plots_calls_each_scope_and_records_failures(clean_registry, tmp_path):
    calls = []

    @clean_registry.register("per_time", "planar", requires=["cref"])
    def per_time(ctx):
        calls.append(("time", ctx.seconds, ctx.read("cref").shape))
        if ctx.seconds == 3600.0:
            raise RuntimeError("boom")

    @clean_registry.register("per_run", "planar", scope=Scope.RUN, requires=["cref"])
    def per_run(ctx):
        calls.append(("run", [f.seconds for f in ctx.frames()]))

    clean_registry.register("needs_rho", "planar", requires=["rho"])(lambda ctx: None)

    run = RunInput("ctl", tuple(write_run(tmp_path / "ctl", ntimes=3)))
    report = run_plots(run, registry.plots("planar"), _settings(tmp_path))
    assert ("time", 0.0, (6, 8)) in calls and ("time", 7200.0, (6, 8)) in calls
    assert ("run", [0.0, 3600.0, 7200.0]) in calls
    assert report.skipped == {"needs_rho": ["rho"]}
    assert [(name, err) for name, _, err in report.failures] == [("per_time", "RuntimeError: boom")]


def test_time_selection_and_output_names(clean_registry, tmp_path):
    import matplotlib.pyplot as plt

    @clean_registry.register("snap", "planar")
    def snap(ctx):
        fig, _ = plt.subplots()
        ctx.save(fig, ctx.seconds)

    run = RunInput("ctl", tuple(write_run(tmp_path / "ctl", ntimes=3)))
    report = run_plots(run, registry.plots("planar"), _settings(tmp_path, times=(3600.0,)))
    assert [p.relative_to(tmp_path / "out").as_posix() for p in report.written] == [
        "ctl/planar/snap/snap_ctl_003600s.png"
    ]


def test_experiment_common_times(clean_registry, tmp_path):
    seen = {}

    @clean_registry.register("cmp", "planar", scope=Scope.EXPERIMENT)
    def cmp(ctx):
        seen["runs"] = [r.name for r in ctx.all_runs]
        seen["times"] = [t for t, _ in ctx.common_times()]

    ref = RunInput("ctl", tuple(write_run(tmp_path / "ctl", ntimes=3)))
    short = RunInput("exp", tuple(write_run(tmp_path / "exp", ntimes=2)))
    report = run_experiment("group", [short], registry.plots("planar"), _settings(tmp_path), reference=ref)
    assert not report.failures
    assert seen == {"runs": ["ctl", "exp"], "times": [0.0, 3600.0]}
    assert DX_KM == 0.5


def test_skip_existing_resumes_per_time_plots(clean_registry, tmp_path):
    import matplotlib.pyplot as plt

    calls, fail = [], {3600.0}

    @clean_registry.register("snap", "planar", options={"heights_km": [0.0, 1.0]})
    def snap(ctx):
        calls.append(ctx.seconds)
        if ctx.seconds in fail:
            raise RuntimeError("killed")  # stands in for a job that ran out of time
        for h in ctx.options["heights_km"]:
            fig, _ = plt.subplots()
            ctx.save(fig, ctx.seconds, suffix=f"z{h:g}km")

    run = RunInput("ctl", tuple(write_run(tmp_path / "ctl", ntimes=3)))
    first = run_plots(run, registry.plots("planar"), _settings(tmp_path))
    assert len(first.failures) == 1 and len(first.written) == 4
    outdir = tmp_path / "out" / "ctl" / "planar" / "snap"
    assert sorted(p.name for p in (outdir / ".done").iterdir()) == ["000000s.json", "007200s.json"]
    assert not list(outdir.glob("*.tmp"))

    calls.clear()
    fail.clear()
    again = run_plots(run, registry.plots("planar"), _settings(tmp_path, skip_existing=True))
    assert calls == [3600.0] and again.up_to_date == 2 and not again.failures
    assert len(again.written) == 2

    # A deleted figure, or a changed option, makes that time run again.
    (outdir / "snap_ctl_z1km_000000s.png").unlink()
    calls.clear()
    run_plots(run, registry.plots("planar"), _settings(tmp_path, skip_existing=True))
    assert calls == [0.0]
    calls.clear()
    changed = _settings(tmp_path, skip_existing=True, plot_config={"planar": {"snap": {"heights_km": [2.0]}}})
    run_plots(run, registry.plots("planar"), changed)
    assert calls == [0.0, 3600.0, 7200.0]

    # Without the flag everything is redrawn.
    calls.clear()
    run_plots(run, registry.plots("planar"), _settings(tmp_path))
    assert calls == [0.0, 3600.0, 7200.0]


def test_skip_existing_run_and_experiment_plots(clean_registry, tmp_path):
    import matplotlib.pyplot as plt

    calls = []

    @clean_registry.register("whole", "planar", scope=Scope.RUN)
    def whole(ctx):
        calls.append("run")
        ctx.save(plt.subplots()[0])

    @clean_registry.register("cmp", "planar", scope=Scope.EXPERIMENT)
    def cmp(ctx):
        calls.append("experiment")
        ctx.save(plt.subplots()[0])

    ref = RunInput("ctl", tuple(write_run(tmp_path / "ctl", ntimes=3)))
    exp = RunInput("exp", tuple(write_run(tmp_path / "exp", ntimes=2)))
    specs = registry.plots("planar")
    settings = _settings(tmp_path, skip_existing=True)
    for _ in range(2):
        run_plots(ref, specs, settings)
        run_experiment("group", [exp], specs, settings, reference=ref)
    assert calls == ["run", "experiment"]

    # A different times selection, or a new output file, means the plot is redone.
    run_plots(ref, specs, _settings(tmp_path, skip_existing=True, times=(3600.0,)))
    assert calls[-1] == "run" and len(calls) == 3
    write_run(tmp_path / "exp", ntimes=3)
    grown = RunInput("exp", tuple(sorted((tmp_path / "exp").glob("cm1out_*.nc"))))
    run_experiment("group", [grown], specs, settings, reference=ref)
    assert calls[-1] == "experiment" and len(calls) == 4
