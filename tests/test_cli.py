from conftest import NX, NY, NZ

from cm1analysis import cli


def test_inventory(cm1_path, capsys, clean_registry):
    clean_registry.register("refl", "planar", requires=["cref"])(lambda: None)
    clean_registry.register("ppert", "cross_section", requires=["prspert"])(lambda: None)

    assert cli.main(["inventory", str(cm1_path), "--fields"]) == 0
    out = capsys.readouterr().out
    assert f"{NZ} x {NY} x {NX}" in out
    assert "dx=500 m" in out
    assert "hydrometeors: qr" in out
    assert "ok    planar/refl (time)" in out
    assert "skip  cross_section/ppert: needs prspert" in out


def test_inventory_missing_file(tmp_path, capsys):
    assert cli.main(["inventory", str(tmp_path / "nope.nc")]) == 1
    assert "cm1plot: error" in capsys.readouterr().err


def test_list(capsys, clean_registry):
    assert cli.main(["list"]) == 0
    assert "no plots registered" in capsys.readouterr().out

    clean_registry.register("swath", "planar", requires=[("u10", "sws")], description="Wind swath")(
        lambda: None
    )
    assert cli.main(["list", "--category", "planar"]) == 0
    out = capsys.readouterr().out
    assert "planar/swath [time]: Wind swath" in out
    assert "needs: u10 or sws" in out


def test_config_values(tmp_path, capsys):
    path = tmp_path / "cfg.yaml"
    path.write_text(
        "output_dir: out\nreference: control/control\n"
        "experiments:\n  control: {control: {path: /runs/control}}\n"
        "  shear: {s1: {path: /runs/s1}}\n"
        "jobs: {times: [21600, 35400]}\n"
    )
    expected = {
        "experiments": "shear",
        "runs": "/runs/control\n/runs/s1",
        "reference": "/runs/control",
        "times": "21600,35400",
        "compare-times": "21600,35400",  # defaults to times
    }
    for key, value in expected.items():
        assert cli.main(["config", str(path), key]) == 0
        assert capsys.readouterr().out == value + "\n"


def test_check_reports_a_truncated_file(tmp_path, capsys):
    from conftest import write_run

    files = write_run(tmp_path / "ctl", ntimes=3)
    args = ["check", "planar", str(tmp_path / "ctl")]
    cli.main(args)
    assert "cannot be read" not in capsys.readouterr().out
    files[-1].write_bytes(files[-1].read_bytes()[:-2000])
    assert cli.main(args) == 1
    out = capsys.readouterr().out
    assert "cm1out_000003.nc: cannot be read" in out and "2 time(s)" in out
