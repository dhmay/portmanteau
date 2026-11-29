"""Reading an Adaptive immunoSEQ repertoire export off disk.

One function, `read_adaptive_tsv`, which takes **a path or an open handle** rather than a cohort
and a sample name. That is the whole point of it: the parsing and the reshape are the same for
every immunoSEQ export, so a cohort module should contribute only *where the bytes are* — which
release, which member, which naming convention — and nothing about how to read them.

An export is wide and repetitive. Emerson's files carry **118 columns**, of which
`common.ADAPTIVE_COLUMNS` keeps 13 (11%); most of the rest are sample-level values repeated on
every row, which is why one 7.5 MB compressed member expands to 131.5 MB. Passing `usecols` is
therefore not an optimisation, it is the only way to read these at all.

⚠️ **In-frame is `frame_type == "In"`, and that alone is not the productive test.** `common
.add_adaptive_columns` requires in-frame **and** a CDR3 of standard residues only, because a
`Stop` rearrangement carries a `*` in its amino acid string while still having one. Out-of-frame
rows have no amino acid at all and are dropped before either check. Measured on one Emerson
subject: 164,133 rows, `frame_type` in {In: 161,024, Stop: 3,109}; of the `In` rows, 0 fail the
residue test, and of the non-`In` rows, 0 survive as productive.

⚠️ **Only Emerson's dialect has been exercised.** Older immunoSEQ exports are reported to use
camelCase headers (`aminoAcid`, `vGeneName`), but no such file was available to test against, so
`renames` exists as the hook and is **unvalidated**. Do not assume it is enough for a new export:
read its header first.
"""

from __future__ import annotations

import gzip
import zipfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from os import PathLike
from pathlib import Path
from typing import IO

import pandas as pd

from .common import ADAPTIVE_COLUMNS, add_adaptive_columns

__all__ = ["iter_adaptive_tsvs", "iter_adaptive_zip", "read_adaptive_tsv"]

Source = str | PathLike[str] | IO[bytes]


def read_adaptive_tsv(
    source: Source,
    *,
    productive_only: bool = True,
    columns: Iterable[str] | None = None,
    renames: dict[str, str] | None = None,
    sample_name: str | None = None,
) -> pd.DataFrame:
    """One immunoSEQ export, reshaped to `common.REPERTOIRE_SCHEMA`.

    Args:
        source: a path to a `.tsv` or `.tsv.gz`, or an already-open binary handle — a zip member,
            a network stream, anything pandas can read. Compression is inferred from a path's
            suffix; for a handle, wrap it yourself (`gzip.open`) if it is compressed.
        productive_only: keep only in-frame rearrangements encoding a protein. Rows with no amino
            acid are dropped whatever this says, since every derived column needs the CDR3.
        columns: which of the export's columns to read. Defaults to `ADAPTIVE_COLUMNS`. Pass None
            explicitly via `columns=()` to read everything, which for these files is expensive.
        renames: applied to the header *before* anything else, for an export whose spelling
            differs. ⚠️ Unvalidated — see the module docstring.
        sample_name: value for the `sample_name` column when the export does not carry one. An
            export with no `sample_name` and no value here is an error, because a repertoire that
            cannot say whose it is cannot be stored.

    Returns:
        One row per rearrangement, carrying `REPERTOIRE_SCHEMA` plus the kept raw columns.

    Raises:
        ValueError: if the export lacks a needed column, or has no sample name.
    """
    # Two namespaces, and conflating them is what made the first version of this wrong: the file
    # has its own spellings, and `renames` maps those to the canonical ones everything else uses.
    # `usecols` must be given the file's, while every check below is on the canonical.
    raw_header = _raw_header(source)
    canonical = [renames.get(n, n) for n in raw_header] if renames else list(raw_header)
    to_file = dict(zip(canonical, raw_header))

    wanted = list(ADAPTIVE_COLUMNS if columns is None else columns)

    # `sample_name` is the one column that may legitimately come from the caller instead.
    if "sample_name" not in canonical:
        if sample_name is None:
            raise ValueError(
                "export carries no `sample_name` column and none was given; a repertoire with no "
                "subject cannot be stored. Pass sample_name=.")
        wanted = [c for c in wanted if c != "sample_name"]

    missing = [c for c in wanted if c not in canonical]
    if missing:
        raise ValueError(
            f"export is missing {missing}; its header has {len(raw_header)} columns starting "
            f"{raw_header[:6]}. Pass `renames` if this is a different immunoSEQ dialect, or "
            f"`columns` to read a different set.")

    usecols = [to_file[c] for c in wanted] if wanted else None
    pdf = pd.read_csv(_rewind(source), sep="\t", usecols=usecols, low_memory=False)
    if renames:
        pdf = pdf.rename(columns=renames)
    if sample_name is not None or "sample_name" not in pdf.columns:
        pdf["sample_name"] = sample_name

    pdf = add_adaptive_columns(pdf)
    return pdf[pdf.productive] if productive_only else pdf


def iter_adaptive_tsvs(sources: Iterable[Source], **kwargs) -> Iterator[tuple[str, pd.DataFrame]]:
    """`(sample_name, frame)` for each export, read one at a time.

    An iterator, not a list: these do not fit in memory together, and a store that ingests them
    should never need them to.
    """
    for source in sources:
        pdf = read_adaptive_tsv(source, **kwargs)
        yield str(pdf.sample_name.iloc[0]) if len(pdf) else _stem(source), pdf


def iter_adaptive_zip(
    archive: str | PathLike[str],
    members: Iterable[str] | None = None,
    **kwargs,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """`(sample_name, frame)` for members of a zipped export, read one member at a time.

    ⚠️ **The archive is never extracted.** These run to hundreds of GB expanded, so each member is
    streamed out of the zip and reduced to the kept columns before the next is opened.

    Args:
        archive: the zip.
        members: member names, defaulting to every `.tsv` in it, sorted.
        **kwargs: passed to `read_adaptive_tsv`.
    """
    # ⚠️ Pulled out of the loop: popping from kwargs inside it would apply the override to the
    # first member only and silently fall back to the stem for every one after.
    override = kwargs.pop("sample_name", None)
    with zipfile.ZipFile(archive) as zf:
        chosen = (sorted(n for n in zf.namelist() if n.endswith(".tsv"))
                  if members is None else list(members))
        for member in chosen:
            name = override or Path(member).stem
            with zf.open(member) as handle:
                pdf = read_adaptive_tsv(handle, sample_name=name, **kwargs)
            yield name, pdf


# --- internals ----------------------------------------------------------------------------


def _stem(source: Source) -> str:
    name = getattr(source, "name", None) or str(source)
    return Path(str(name)).name.split(".")[0]


@contextmanager
def _opened(source: Source):
    """A binary handle for a path, honouring .gz; an existing handle is passed straight through."""
    if hasattr(source, "read"):
        yield source
        return
    path = Path(source)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        yield handle


def _raw_header(source: Source) -> list[str]:
    """The export's own column names, as spelled in the file, without parsing the body."""
    with _opened(source) as handle:
        line = handle.readline()
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        return line.rstrip("\r\n").split("\t")


def _rewind(source: Source):
    """What to hand pandas: a seekable handle rewound past the header peek, or the path itself."""
    if hasattr(source, "read"):
        try:
            source.seek(0)
        except (OSError, AttributeError) as exc:
            raise ValueError(
                "the handle is not seekable, so its header cannot be inspected before parsing. "
                "Open the member again, or pass a path.") from exc
        return source
    path = Path(source)
    return gzip.open(path, "rb") if path.suffix == ".gz" else path
