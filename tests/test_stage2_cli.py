"""Exercise the public benchmark command without downloading data or fitting models."""
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import Mock

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
DRIVER = SCRIPTS / "run_benchmark.py"


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    launch = Mock()
    monkeypatch.setattr(subprocess, "run", launch)
    main = runpy.run_path(str(DRIVER))["main"]

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", [str(DRIVER), *map(str, args)])
        main()

    return invoke, launch


def test_help_lists_reproduction_options(cli, capsys):
    invoke, launch = cli
    with pytest.raises(SystemExit) as exc:
        invoke("--help")
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for flag in ("--data", "--run", "--out", "--workers", "--offline", "--seed", "--splits"):
        assert flag in help_text
    launch.assert_not_called()


@pytest.mark.parametrize("options", [
    ("--seed", "-1"),
    ("--calibration-seed", "-1"),
    ("--workers", "0"),
    ("--splits",),
    ("--splits", "0", "800"),
    ("--splits", "3999"),  # One remaining label cannot cover a pilot and an active step.
    ("--splits", "400", "4000"),
    ("--splits", "400", "400"),
    ("--splits", "800", "400"),
])
def test_invalid_settings_stop_before_data_access(cli, tmp_path, options):
    invoke, launch = cli
    with pytest.raises(SystemExit) as exc:
        invoke("--data", tmp_path / "data", "--run", tmp_path / "run",
               "--out", tmp_path / "figures", *options)
    assert exc.value.code == 2
    launch.assert_not_called()
    assert not (tmp_path / "run").exists()


def test_existing_run_is_never_reused(cli, tmp_path):
    invoke, launch = cli
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(SystemExit) as exc:
        invoke("--data", tmp_path / "data", "--run", run, "--out", tmp_path / "figures")
    assert exc.value.code == 2
    launch.assert_not_called()


@pytest.mark.parametrize("custom", [False, True])
def test_end_to_end_argument_routing(cli, tmp_path, custom):
    invoke, launch = cli
    data, run, out = (tmp_path / d for d in ("data cache", "trial run", "report"))
    options = ("--offline", "--seed", "17", "--calibration-seed", "38",
               "--splits", "600", "1200", "2400") if custom else ()
    invoke("--data", data, "--run", run, "--out", out, "--workers", "3", *options)
    commands = []
    for call in launch.call_args_list:
        assert call.kwargs["check"] is True
        args = list(map(str, call.args[0]))
        index = next(i for i, arg in enumerate(args) if arg.endswith(".py"))
        commands.append((Path(args[index]).name, args[index+1:]))
    assert [name for name, _ in commands] == [
        "download_data.py", "run_benchmarks.py", "summarize_stage2.py", "plot_stage2.py",
    ]
    download, benchmark, summary, plot = (args for _, args in commands)
    assert ("--offline" in download) is custom
    assert Path(download[download.index("--data-dir")+1]) == data.resolve()
    assert Path(benchmark[benchmark.index("--data")+1]) == data.resolve()
    assert Path(benchmark[benchmark.index("--out")+1]) == run.resolve()
    assert benchmark[benchmark.index("--workers")+1] == "3"
    assert benchmark[benchmark.index("--seed")+1] == ("17" if custom else "26122702")
    assert benchmark[benchmark.index("--calibration-seed")+1] == ("38" if custom else "730519")
    start = benchmark.index("--splits") + 1
    stop = next((i for i in range(start, len(benchmark)) if benchmark[i].startswith("--")),
                len(benchmark))
    assert benchmark[start:stop] == (
        ["600", "1200", "2400"] if custom else ["400", "800", "1400", "2000", "2800"]
    )
    for report in (summary, plot):
        assert Path(report[report.index("--run")+1]) == run.resolve()
        assert Path(report[report.index("--out")+1]) == out.resolve()


@pytest.mark.parametrize("location", ["run", "run/charts", "other", "data"])
def test_report_cannot_replace_source_files(cli, tmp_path, location):
    invoke, launch = cli
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "receipt.json").write_text("{}", encoding="utf8")
    with pytest.raises(SystemExit) as exc:
        invoke("--data", tmp_path / "data", "--run", tmp_path / "run",
               "--out", tmp_path / location)
    assert exc.value.code == 2
    launch.assert_not_called()


@pytest.mark.parametrize("target", ["out", "out/old.csv", "run-cache/protocol.json",
                                    "data/protocol.json", "run-cache/receipt.json"])
def test_stale_paths_rejected_before_downloading(cli, tmp_path, target):
    invoke, launch = cli
    dest = tmp_path / target
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(b"existing record")
    with pytest.raises(SystemExit) as exc:
        invoke("--data", tmp_path / "data", "--run", tmp_path / "run", "--out", tmp_path / "out")
    assert exc.value.code == 2
    assert dest.read_bytes() == b"existing record"
    launch.assert_not_called()


def test_temporary_directory_cannot_alias_inputs(cli, tmp_path):
    invoke, launch = cli
    with pytest.raises(SystemExit) as exc:
        invoke("--data", tmp_path / "run-cache", "--run", tmp_path / "run", "--out", tmp_path / "out")
    assert exc.value.code == 2
    launch.assert_not_called()


def test_windows_process_limit(cli, tmp_path, monkeypatch):
    invoke, launch = cli
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(SystemExit) as exc:
        invoke("--data", tmp_path / "data", "--run", tmp_path / "run",
               "--out", tmp_path / "out", "--workers", "62")
    assert exc.value.code == 2
    launch.assert_not_called()


def test_missing_report_dependency_rejected_before_download(tmp_path, monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None if name == "pandas" else True)
    launch = Mock()
    monkeypatch.setattr(subprocess, "run", launch)
    monkeypatch.setattr(sys, "argv", [str(DRIVER), "--data", str(tmp_path / "data"),
                                      "--run", str(tmp_path / "run"), "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(DRIVER))["main"]()
    assert exc.value.code == 2
    launch.assert_not_called()
