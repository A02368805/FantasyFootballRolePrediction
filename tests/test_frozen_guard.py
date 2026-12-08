"""The frozen-experiment guard: from-scratch commands must not overwrite the frozen artifacts.

Offline, no data needed; only the CLI parser and a temporary manifest file are used.
"""

from __future__ import annotations

import pytest

import main as main_module
from src import data_loader


def _args(*argv: str):
    return main_module.build_parser().parse_args(list(argv))


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "final_experiment_manifest.json"
    path.write_text("{}")
    return path


@pytest.mark.parametrize(
    "argv",
    [
        ["--prepare-data"],
        ["--prepare-data", "--refresh-data"],
        ["--train-baselines"],
        ["--train-neural"],
        ["--train-neural", "--device", "cpu"],
    ],
)
def test_commands_that_rewrite_frozen_files_are_refused_once_a_manifest_exists(argv, manifest):
    message = main_module.frozen_overwrite_error(_args(*argv), manifest)
    assert message and "FROZEN" in message and "SEPARATE clone" in message


@pytest.mark.parametrize(
    "argv",
    [
        ["--freeze-experiment"],
        ["--evaluate-test"],
        ["--check-data"],
        ["--train-neural", "--device", "cpu", "--output-dir", "/some/scratch/dir"],
    ],
)
def test_read_only_and_scratch_commands_are_allowed(argv, manifest):
    assert main_module.frozen_overwrite_error(_args(*argv), manifest) is None


def test_nothing_is_blocked_before_the_experiment_is_frozen(tmp_path):
    missing = tmp_path / "final_experiment_manifest.json"
    for argv in (["--prepare-data"], ["--train-baselines"], ["--train-neural"]):
        assert main_module.frozen_overwrite_error(_args(*argv), missing) is None


def test_main_exits_nonzero_with_instructions_and_runs_nothing(monkeypatch, capsys, manifest):
    monkeypatch.setattr(main_module, "FROZEN_MANIFEST_PATH", manifest)
    called = []
    monkeypatch.setattr(main_module, "prepare_data", lambda refresh=False: called.append("prepare") or 0)
    assert main_module.main(["--prepare-data"]) == 2
    assert not called
    err = capsys.readouterr().err
    assert "Refusing to run --prepare-data" in err and "README.md" in err


def test_check_data_does_not_overwrite_the_per_season_cache_by_default(monkeypatch, tmp_path):
    """--check-data downloads 2024 stats; it must not replace the frozen experiment's cached file."""
    import nflreadpy
    import polars as pl

    monkeypatch.setattr(nflreadpy, "load_player_stats", lambda seasons, summary_level="week": pl.DataFrame({"x": [1]}))
    cache = data_loader.raw_cache_path([2024], tmp_path)
    cache.write_bytes(b"original frozen cache")

    out = data_loader.load_2024_weekly_player_stats(raw_dir=tmp_path)  # the wrapper used by --check-data
    assert out.height == 1 and cache.read_bytes() == b"original frozen cache"

    data_loader.load_2024_weekly_player_stats(raw_dir=tmp_path, save_raw=True)  # explicit opt-in still works
    assert cache.read_bytes() != b"original frozen cache"
