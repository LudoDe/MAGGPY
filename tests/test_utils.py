from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import poisson

from maggpy import utils


@pytest.mark.parametrize("k, mu", [(0, 0.5), (3, 2.5), (50, 10.0)])
def test_poiss_log_matches_scipy(k, mu):
    """Probably moot but I have played around before with this function so its nice to actually test it"""
    assert utils.poiss_log(k, mu) == pytest.approx(poisson.logpmf(k, mu))


def test_luminosity_distance_is_zero_at_zero_and_increases():
    assert utils.compute_luminosity_distance(0.0) == pytest.approx(0.0)

    distances = utils.compute_luminosity_distance(np.array([0.1, 0.5, 1.0]))

    assert np.all(distances > 0)
    assert np.all(np.diff(distances) > 0)


def test_luminosity_gen_is_seeded_and_positive():
    first = utils.luminosity_gen(2.0, 5, rng=np.random.default_rng(1))
    second = utils.luminosity_gen(2.0, 5, rng=np.random.default_rng(1))

    assert first.shape == (5,)
    assert np.all(first > 0)
    np.testing.assert_array_equal(first, second)


def test_cdf_sample_stays_inside_the_data_range():
    data = np.array([1.0, 2.0, 3.0, 4.0])

    samples = utils.cdf_sample(data, 100, np.random.default_rng(0))

    assert samples.shape == (100,)
    assert samples.min() >= data.min()
    assert samples.max() <= data.max()


def test_timer_decorator_returns_result_and_elapsed_time():
    @utils.timer_decorator
    def double(value):
        return 2 * value

    result, elapsed = double(21)

    assert result == 42
    assert elapsed >= 0
    assert double.__name__ == "double"


def test_running_avg_ignores_nan_and_uses_the_window():
    values = np.array([1.0, 2.0, 3.0, 4.0, np.nan, 6.0])

    averaged = utils.running_avg(values, window_size=2)

    np.testing.assert_allclose(averaged, [1.5, 2.5, 3.5, 5.0])


def test_create_run_dir_uses_default_folder_in_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    run_dir = utils.create_run_dir(QUIET_FLAG=True)

    assert run_dir.resolve() == tmp_path / "Output_files" / "run"
    assert run_dir.is_dir()


def test_create_run_dir_is_idempotent_and_quiet(tmp_path, capsys):
    first = utils.create_run_dir("run", output_files_default=tmp_path, QUIET_FLAG=True)
    second = utils.create_run_dir("run", output_files_default=tmp_path, QUIET_FLAG=True)

    assert first == tmp_path / "run"
    assert first.is_dir()
    assert second == first
    assert capsys.readouterr().out == ""


def test_create_run_dir_logs_create_then_load(tmp_path, capsys):
    utils.create_run_dir("run", output_files_default=tmp_path, QUIET_FLAG=False)
    assert "Creating new directory" in capsys.readouterr().out

    utils.create_run_dir("run", output_files_default=tmp_path, QUIET_FLAG=False)
    assert "Loading existing directory" in capsys.readouterr().out


def test_create_run_dir_adds_timestamp(tmp_path, monkeypatch):
    monkeypatch.setattr(utils.time, "strftime", lambda fmt: "_2026-01-02_03-04-05")

    stamped = utils.create_run_dir(
        "run",
        use_timestamp=True,
        output_files_default=tmp_path,
        QUIET_FLAG=True,
    )

    assert stamped == tmp_path / "run__2026-01-02_03-04-05"
    assert stamped.is_dir()
