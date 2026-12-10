"""Cache the DataFrame a slow step produces, so a notebook can keep the code without paying for it.

`WorkCacher.load_or_build(location, fn, ...)` runs `fn` once, writes the DataFrame it returns to
disk, and reads that file on every later call. The notebook still contains the code that made each
number; only the first run pays for it.

    from portmanteau.data.work_cache import WorkCacher

    cacher = WorkCacher()                       # under $PORTMANTEAU_CACHE/derived
    pdf_scores = cacher.load_or_build("myproject/scores.tsv", fit_and_score,
                                      args=(pdf_train,), regen=False)

**What makes a cache hit trustworthy.** A sidecar beside each file (`<name>.source.json`) records a
fingerprint of the *arguments*: a DataFrame by shape and columns, anything else by `repr`. A call
whose arguments differ **raises** rather than hand back a table built from other inputs, and so
does a cached file with no sidecar. Nothing is ever rebuilt silently.

⚠️ **Editing `fn` does not expire the cache**, on purpose: a trivial edit should not throw away an
expensive result. Neither does a change to a file `fn` reads, or to a global it uses. After a change
that matters, pass `regen=True`; nothing here can tell you to.

Unlike `ReleaseCache.derived_frame`, which rebuilds when a contributing download changes, this is
for tables that come from no release at all: a model's predictions, a join, a simulation.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, get_args

import pandas as pd

__all__ = ["CACHE_ENV_VAR", "FORMATS", "WorkCacher", "get_default_root"]

#: The data root shared with `portmanteau.tcr.repertoires.cache` and `portmanteau.tcr.publicdb.cache`,
#: so one setting moves every cache portmanteau keeps.
CACHE_ENV_VAR = "PORTMANTEAU_CACHE"
#: The directory under the data root that holds tables we built, as `ReleaseCache.derived_root()`.
DERIVED_DIRNAME = "derived"

#: The formats `load_or_build` can write.
FORMATS = Literal["tsv", "parquet"]
_WRITERS: dict[str, Callable[[pd.DataFrame, Path], None]] = {
    "tsv": lambda pdf, path: pdf.to_csv(path, sep="\t", index=False),
    "parquet": lambda pdf, path: pdf.to_parquet(path, index=False),
}
_READERS: dict[str, Callable[[Path], pd.DataFrame]] = {
    "tsv": lambda path: pd.read_csv(path, sep="\t"),
    "parquet": pd.read_parquet,
}


def get_default_root() -> Path:
    """`$PORTMANTEAU_CACHE/derived`, else `derived/` under the OS cache directory.

    The same directory `ReleaseCache.derived_root()` gives for the tcr caches. Resolved on every
    call, so setting the environment variable after import still takes effect.
    """
    override = os.environ.get(CACHE_ENV_VAR)
    if override:
        return Path(override) / DERIVED_DIRNAME
    # Imported here so the module needs pooch only when no override is set.
    from portmanteau.data.download import cache_dir

    return cache_dir() / DERIVED_DIRNAME


class WorkCacher:
    """Cache the DataFrames that slow steps produce, on disk under one root.

    Args:
        root: the directory relative locations are under. None means `default_root()`, resolved
            at each use so `$PORTMANTEAU_CACHE` set later still counts.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        self._root: Path | None = None if root is None else Path(root).expanduser()

    def load_or_build(
        self,
        location: str | Path,
        fn: Callable[..., pd.DataFrame],
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        regen: bool = False,
        fmt: FORMATS = "tsv",
    ) -> pd.DataFrame:
        """Return `fn(*args, **kwargs)`, a DataFrame, building it once and caching it on disk.

        Args:
            location: the file to read and write; see `full_path`. Must end in `.<fmt>`.
            fn: returns a DataFrame with a default RangeIndex (the index is not stored).
            args, kwargs: passed to `fn`.
            regen: run `fn` and overwrite the cache even if one exists.
            fmt: "tsv" (default; human-readable) or "parquet". ⚠️ TSV keeps no dtypes, so a
                categorical, a datetime or a string that looks like a number comes back as
                something else, and the call returns what was *read back*, so a fresh build and a
                later load agree. Use parquet when dtypes matter.

        Raises:
            ValueError: the cache exists but was built from different arguments, or has no sidecar
                to say what it was built from. Pass regen=True; nothing is rebuilt silently.
            AssertionError: `fmt` or the suffix is wrong, or `fn` returned something else.

        ⚠️ Editing `fn` does **not** invalidate the cache, and neither does a changed input file.
        """
        assert fmt in get_args(FORMATS), f"fmt must be one of {get_args(FORMATS)}, not {fmt!r}"
        path = self.full_path(location)
        assert path.suffix == f".{fmt}", f"{path}: location must end in .{fmt}"
        # Appended to the whole name, so t.tsv and t.parquet cannot share a sidecar.
        sidecar = path.with_name(path.name + ".source.json")
        kwargs = dict(kwargs or {})
        want = {"args": self._describe(list(args)), "kwargs": self._describe(kwargs)}

        if not regen and path.exists():
            if not sidecar.exists():
                raise ValueError(f"{path} exists with no {sidecar.name}, so what built it is "
                                 "unknown; pass regen=True")
            have = json.loads(sidecar.read_text())
            if have["fingerprint"] != want:
                raise ValueError(f"{path} was built from different arguments than this call's:\n"
                                 f"  cached  {have['fingerprint']}\n  current {want}\n"
                                 "pass regen=True")
            print(f"loaded {path} (built {have['built']}, {have['seconds']:.0f} s)")
            return _READERS[fmt](path)

        # A callable object has no __qualname__ of its own; name its class instead.
        name = getattr(fn, "__qualname__", type(fn).__qualname__)
        start = time.time()
        pdf = fn(*args, **kwargs)
        assert isinstance(pdf, pd.DataFrame), f"{name} returned {type(pdf).__name__}"
        assert isinstance(pdf.index, pd.RangeIndex), "index is not stored; reset it before returning"
        seconds = time.time() - start
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write beside, then rename, so an interrupted write cannot leave a plausible partial file.
        tmp = path.with_name(path.name + ".tmp")
        _WRITERS[fmt](pdf, tmp)
        tmp.replace(path)
        sidecar.write_text(json.dumps({
            "fingerprint": want, "function": name, "rows": len(pdf),
            "columns": list(pdf.columns), "seconds": seconds,
            "built": pd.Timestamp.now("UTC").isoformat(timespec="seconds")}, indent=2) + "\n")
        print(f"built {path} ({len(pdf):,} rows, {seconds:.0f} s)")
        return _READERS[fmt](path)

    @property
    def root(self) -> Path:
        """Where relative locations are written."""
        return get_default_root() if self._root is None else self._root

    def full_path(self, location: str | Path) -> Path:
        """The path on disk for a `location`: as given if absolute, else under `root`."""
        path = Path(location).expanduser()
        return path if path.is_absolute() else self.root / path

    @staticmethod
    def _describe(value: Any) -> Any:
        """A short, stable description of an argument, for the sidecar's fingerprint."""
        if isinstance(value, pd.DataFrame):
            return f"DataFrame{value.shape}:{list(value.columns)}"
        if isinstance(value, Mapping):
            return {str(k): WorkCacher._describe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [WorkCacher._describe(v) for v in value]
        return repr(value)[:200]