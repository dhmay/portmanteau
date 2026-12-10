"""WorkCacher: build once, load after, and refuse a cache it cannot vouch for."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portmanteau.data import work_cache
from portmanteau.data.work_cache import WorkCacher, get_default_root


class Counter:
    """A build function that records how often it ran."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, n: int = 3) -> pd.DataFrame:
        self.calls += 1
        return pd.DataFrame({"a": np.arange(n), "b": np.linspace(0, 1, n)})


def test_builds_once_then_loads(tmp_path):
    build = Counter()
    cacher = WorkCacher(tmp_path)
    first = cacher.load_or_build("t.tsv", build)
    second = cacher.load_or_build("t.tsv", build)
    assert build.calls == 1
    pd.testing.assert_frame_equal(first, second)
    assert (tmp_path / "t.tsv").exists() and (tmp_path / "t.tsv.source.json").exists()


def test_regen_rebuilds(tmp_path):
    build = Counter()
    cacher = WorkCacher(tmp_path)
    cacher.load_or_build("t.tsv", build)
    cacher.load_or_build("t.tsv", build, regen=True)
    assert build.calls == 2


def test_editing_the_function_does_not_expire_the_cache(tmp_path):
    cacher = WorkCacher(tmp_path)
    cacher.load_or_build("t.tsv", Counter())
    edited = Counter()  # a different function object with the same arguments
    cacher.load_or_build("t.tsv", edited)
    assert edited.calls == 0


@pytest.mark.parametrize("call", [{"args": (5,)}, {"kwargs": {"n": 4}}])
def test_changed_arguments_raise(tmp_path, call):
    build = Counter()
    cacher = WorkCacher(tmp_path)
    cacher.load_or_build("t.tsv", build)
    with pytest.raises(ValueError, match="different arguments"):
        cacher.load_or_build("t.tsv", build, **call)
    assert build.calls == 1


def test_dataframe_argument_fingerprinted_by_shape(tmp_path):
    build = lambda pdf: pdf.reset_index(drop=True)  # noqa: E731
    cacher = WorkCacher(tmp_path)
    cacher.load_or_build("t.tsv", build, args=(pd.DataFrame({"a": [1, 2]}),))
    cacher.load_or_build("t.tsv", build, args=(pd.DataFrame({"a": [3, 4]}),))  # same shape: hit
    with pytest.raises(ValueError):
        cacher.load_or_build("t.tsv", build, args=(pd.DataFrame({"a": [1, 2, 3]}),))


def test_missing_sidecar_raises(tmp_path):
    cacher = WorkCacher(tmp_path)
    cacher.load_or_build("t.tsv", Counter())
    (tmp_path / "t.tsv.source.json").unlink()
    with pytest.raises(ValueError, match="no t.tsv.source.json"):
        cacher.load_or_build("t.tsv", Counter())


@pytest.mark.parametrize("location, fmt", [("t.csv", "csv"), ("t.parquet", "tsv"),
                                           ("t.tsv", "parquet")])
def test_format_and_suffix_checked(tmp_path, location, fmt):
    with pytest.raises(AssertionError):
        WorkCacher(tmp_path).load_or_build(location, Counter(), fmt=fmt)


@pytest.mark.parametrize("build", [lambda: [1],
                                   lambda: pd.DataFrame({"a": [1, 2]}, index=[5, 6])])
def test_bad_return_value_refused_and_nothing_written(tmp_path, build):
    with pytest.raises(AssertionError):
        WorkCacher(tmp_path).load_or_build("t.tsv", build)
    assert not any(tmp_path.iterdir())


def test_both_formats_coexist_and_agree(tmp_path):
    cacher = WorkCacher(tmp_path)
    as_parquet = cacher.load_or_build("t.parquet", Counter(), fmt="parquet")
    as_tsv = cacher.load_or_build("t.tsv", Counter())
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "t.parquet", "t.parquet.source.json", "t.tsv", "t.tsv.source.json"]
    pd.testing.assert_frame_equal(as_parquet, as_tsv)


def test_full_path(tmp_path):
    cacher = WorkCacher(tmp_path)
    assert cacher.full_path("a/b.tsv") == tmp_path / "a" / "b.tsv"
    assert cacher.full_path("/x/y.tsv") == Path("/x/y.tsv")
    assert WorkCacher("~/z").root == Path.home() / "z"


def test_default_root_follows_the_environment_at_each_use(tmp_path, monkeypatch):
    monkeypatch.delenv(work_cache.CACHE_ENV_VAR, raising=False)
    cacher = WorkCacher()
    monkeypatch.setenv(work_cache.CACHE_ENV_VAR, str(tmp_path))
    assert cacher.root == get_default_root() == tmp_path / "derived"


def test_default_root_matches_the_release_caches(tmp_path, monkeypatch):
    from portmanteau.data.release_cache import ReleaseCache

    monkeypatch.setenv(work_cache.CACHE_ENV_VAR, str(tmp_path))
    release_cache = ReleaseCache({}, root_env=work_cache.CACHE_ENV_VAR)
    assert get_default_root() == release_cache.derived_root()
