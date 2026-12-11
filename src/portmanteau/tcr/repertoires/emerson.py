"""Loading the Emerson 2017 bulk TCR repertoires (https://doi.org/10.1038/ng.3822).

786 immunoSEQ beta-chain repertoires from two cohorts, with CMV serostatus per subject. Unlike the
antigen databases in `portmanteau.tcr.publicdb` these carry no peptide labels: a repertoire is
what a subject's T cells look like, not what they were observed binding. That makes them a
**selection-free comparison** for structural questions — whether some property of CDR3s is a
property of recombination rather than of the immune response — which needs no binding assumption.

**The archive is never extracted.** It is 19 GB compressed and about 396 GB expanded, so members
are read one at a time and only `common.ADAPTIVE_COLUMNS` is kept. See `releases` for why
`member` is None on this release.

⚠️ **Two gaps constrain what this cohort can answer.** Class I HLA typing exists for **cohort 1
only** — 626 of its 666 samples, none of cohort 2's 120 — and it is **two-digit A and B** with no
C locus and **no class II at all**, so there is no DRB1 here. The allele count per subject is not
consistent either, so a subject listing three alleles may be homozygous or incompletely typed.
CMV serostatus is missing for 26 samples.

History: ported from https://github.com/dhmay/CMVividly via the tcrsmalldist development repo,
which is where the metadata unpacking and the per-sample parquet cache were worked out. The move
into portmanteau replaced that repo's `data/raw` + `data/processed` layout with the pinned
`Release` and `ReleaseCache` in `repertoires.cache`, so the archive is hash-checked and the
derived files sit beside it rather than inside a checkout.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from . import cache as _cache
from .adaptive import read_adaptive_tsv
from .common import ADAPTIVE_COLUMNS, add_adaptive_columns

__all__ = ["RELEASE", "SAMPLE_METADATA_FILENAME", "build_sample_metadata", "cohort_subjects",
           "extract_repertoire", "extracts_dir", "load_emerson_metadata",
           "load_emerson_repertoire", "sample_names"]

#: The release this module reads. One cohort, one frozen archive; named explicitly rather than
#: resolved from the bare database name, so nothing here depends on what a cache happens to hold.
RELEASE = "emerson/2017-natgen"

#: The derived subject table, under `cache.derived_dir(RELEASE)`.
#: ⚠️ Versioned by name: `derived_frame` does not rebuild when the build changes, so adding a
#: column means a new filename, or every existing cache silently keeps the old table.
SAMPLE_METADATA_FILENAME = "sample_metadata_v2.parquet"

#: Catalog tags consumed into purpose-built columns, and dropped so they are not duplicated.
_CONSUMED_TAGS = ("Virus Diseases", "Age", "Age (Range)", "Disease state", "Subject")

_TAG_RENAMES = {"Biological Sex": "sex", "Ethnic Group": "ethnicity",
                "Racial Group": "race", "HLA MHC class I": "hla_class_i"}


def archive_path(progressbar: bool = True) -> Path:
    """The cached archive, downloading it only if it is not already here.

    ⚠️ **Cold, this is a 19 GB download**, and the commonest reason to find it cold is a cache
    root that has moved rather than a machine that has never had it — so say so on the way past
    instead of silently spending an hour. `cache.cached_path(RELEASE)` answers "do we have it?"
    without touching the network.
    """
    if _cache.cached_path(RELEASE) is None:
        release = _cache.get_release(RELEASE)
        print(f"⚠️  {RELEASE} is not in {_cache.release_dir(RELEASE)}, so it is about to be "
              f"downloaded: {release.min_bytes / 1e9:.0f}+ GB, hours on a slow link.\n"
              f"    If you have it elsewhere, stop and set ${_cache.CACHE_ENV_VAR} to the cache "
              f"root that holds it.")
    return _cache.ensure_release(RELEASE, progressbar=progressbar)


def cohort_subjects(cohort: str) -> list[str]:
    """Sample names in one Emerson cohort, in metadata order.

    The two cohorts differ in more than membership: **cohort 1 carries all the class I HLA typing
    and cohort 2 carries none**, and they were run on different immunoSEQ generations, so a
    question about one is rarely a question about the other.
    """
    meta = load_emerson_metadata()
    known = sorted(set(meta.cohort))
    if cohort not in known:
        raise ValueError(f"no cohort {cohort!r}; have {known}")
    return meta.loc[meta.cohort == cohort, "sample_name"].tolist()


def extracts_dir() -> Path:
    """Where per-sample parquet extracts are cached. Regenerable from the archive."""
    return _cache.derived_dir(RELEASE) / "extracts"


def sample_names() -> list[str]:
    """Every sample in the archive, from its member names. Reads the zip directory only."""
    with zipfile.ZipFile(archive_path()) as archive:
        return sorted(member.removesuffix(".tsv") for member in archive.namelist()
                      if member.endswith(".tsv"))


def _sample_metadata_from_header(archive: zipfile.ZipFile, member: str) -> dict:
    """Parse one repertoire's sample-level metadata from its first data row.

    Every row of a repertoire file repeats the sample-level columns, so reading two lines is
    enough. The interesting fields are packed into `sample_catalog_tags` as comma-separated
    `key:value` pairs, and keys repeat — `Tissue Source` appears several times — so repeated keys
    are joined rather than overwritten.
    """
    with archive.open(member) as handle:
        header = next(handle).decode("utf-8").rstrip("\n").split("\t")
        first_row = next(handle).decode("utf-8").rstrip("\n").split("\t")
    row = dict(zip(header, first_row))

    tags: dict[str, str] = {}
    for chunk in row["sample_catalog_tags"].split(","):
        key, _, value = chunk.partition(":")
        # ⚠️ A sample with no class I typing carries the bare category name as a value, and
        # because the key repeats it can sit *among* real alleles rather than replacing them.
        # Dropping it only when it is the whole field, as the original CMVividly code did, leaves
        # "HLA MHC Class I,HLA-A*02,..." behind to be miscounted as an allele.
        if key == "HLA MHC class I" and value == "HLA MHC Class I":
            continue
        tags[key] = f"{tags[key]},{value}" if key in tags else value

    metadata = {"productive_rearrangements": int(row["productive_rearrangements"]), **tags}
    # Adaptive's assay generation (v1/v2/v3 here) and depth tier (Deep/UltraDeep). They are
    # file columns, not catalog tags, and differ within cohort 1: 76 v1 and 590 v2.
    for column in ("counting_method", "product_subtype"):
        metadata[column] = row.get(column) or None
    metadata["sample_name"] = member.removesuffix(".tsv")
    metadata["cmv_status"] = {"Cytomegalovirus +": 1,
                              "Cytomegalovirus -": 0}.get(tags.get("Virus Diseases"))
    # cohort 1 samples are named P#####, cohort 2 Keck####_MC#
    metadata["cohort"] = "cohort_1" if metadata["sample_name"].startswith("P") else "cohort_2"
    # ages are formatted "42 Years"
    age = tags.get("Age")
    metadata["age"] = int(age.split(" ")[0]) if age else None
    for consumed in _CONSUMED_TAGS:
        metadata.pop(consumed, None)
    return metadata


def build_sample_metadata(zip_path: Path | None = None) -> pd.DataFrame:
    """Read every repertoire's header and assemble the subject metadata table.

    Reads two lines per member, not whole files, so it is fast despite the archive's size.
    `load_emerson_metadata` caches the result; call this directly only to rebuild it.

    Returns:
        One row per sample: sample_name, cmv_status (1/0/None), cohort,
        productive_rearrangements, counting_method, product_subtype, sex, ethnicity, race, age, hla_class_i and any other catalog
        tags present.
    """
    with zipfile.ZipFile(zip_path or archive_path()) as archive:
        rows = [_sample_metadata_from_header(archive, member) for member in archive.namelist()]
    pdf = pd.DataFrame(rows).rename(columns=_TAG_RENAMES)
    leading = ["sample_name", "cmv_status", "cohort"]
    return pdf[leading + [column for column in pdf.columns if column not in leading]]


def load_emerson_metadata(refresh: bool = False) -> pd.DataFrame:
    """Subject metadata for the Emerson cohorts, building it from the archive on first use.

    See the module docstring for the HLA and CMV gaps before asking anything of this table.

    Args:
        refresh: re-read the archive even if the cached table is current.

    Returns:
        One row per sample. See `build_sample_metadata`.
    """
    return _cache.derived_frame(
        RELEASE, SAMPLE_METADATA_FILENAME,
        lambda path: build_sample_metadata(path),
        refresh=refresh,
        notes={"built_by": f"{__name__}.build_sample_metadata",
               "note": "one row per archive member; metadata unpacked from sample_catalog_tags"},
    )


def extract_repertoire(sample_name: str, zip_path: Path | None = None,
                       overwrite: bool = False) -> Path:
    """Write one repertoire's kept columns to a parquet under `extracts_dir()`, and return it.

    The alternative — decompressing the member's TSV to disk — costs about 0.5 GB per sample and
    re-parses ~100 columns on every read. Keeping only `common.ADAPTIVE_COLUMNS` makes the file
    far smaller and the read much faster, for the same content. Re-extract from the archive if a
    column outside that list is ever needed.

    One file per sample, rather than one combined dataset: extraction is per-sample and
    incremental, and analyses usually want a subset of subjects, which a single file would force
    them to read past.
    """
    destination = extracts_dir() / f"{sample_name}.parquet"
    if destination.exists() and not overwrite:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    # The extract keeps the export's own columns, unreshaped: the parquet is a faster copy of the
    # TSV, not a processed artifact, so `load_emerson_repertoire` does the same work either way.
    with zipfile.ZipFile(zip_path or archive_path()) as archive:
        with archive.open(f"{sample_name}.tsv") as handle:
            pdf = pd.read_csv(handle, sep="\t", usecols=list(ADAPTIVE_COLUMNS),
                              low_memory=False)
    # ⚠️ Write to a temporary name and rename, so a process killed mid-write cannot leave a
    # truncated parquet that the `destination.exists()` check above then trusts forever.
    partial = destination.with_suffix(".parquet.partial")
    pdf.to_parquet(partial, index=False)
    partial.replace(destination)
    return destination


def load_emerson_repertoire(sample_name: str, zip_path: Path | None = None,
                            productive_only: bool = True, cache: bool = True) -> pd.DataFrame:
    """Load one repertoire, reshaped to `common.REPERTOIRE_SCHEMA`.

    Emits `tcr`, `cdr3`, `vgene`, `jgene`, `vfamily`, `cdr3len` and `productive`, plus
    `sample_name`, `templates` and the per-rearrangement trimming and insertion columns.

    Args:
        sample_name: as in the metadata table, e.g. "P00089".
        zip_path: the archive; the cached one is used if not given.
        productive_only: keep only in-frame rearrangements that encode a protein. Rows with no
            amino acid sequence at all are dropped whatever this is set to, since every derived
            column is a function of the CDR3 string.
        cache: read from (and populate) the per-sample parquet extract, rather than re-reading the
            archive member every time.

    Returns:
        One row per rearrangement.
    """
    if not cache:
        # The generic path: nothing Emerson-specific below the member name.
        with zipfile.ZipFile(zip_path or archive_path()) as archive:
            with archive.open(f"{sample_name}.tsv") as handle:
                return read_adaptive_tsv(handle, productive_only=productive_only,
                                         sample_name=sample_name)
    pdf = add_adaptive_columns(pd.read_parquet(extract_repertoire(sample_name, zip_path)))
    return pdf[pdf.productive] if productive_only else pdf
