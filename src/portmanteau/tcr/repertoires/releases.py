"""Pinned releases of the bulk TCR repertoire cohorts.

The `Release` dataclass and everything that acts on one live in `portmanteau.data`; this module is
only the registry of which releases are known. Read `portmanteau.data.releases` for what a release
is and why it is a release rather than a dataset, and `repertoires.cache` for the cache over them.

A new upstream release is a new entry here, never a silent change under an existing name.

⚠️ **None of these is `rolling`, and none should become so.** A published cohort accompanies a
paper: the archive is frozen at a URL that names it, so its hash is a contract and a mismatch is a
real error. If a source ever starts rebuilding in place, that is a new release with a new version
string, not a `rolling=True` on this one.

⚠️ **`member` is deliberately None everywhere here.** Setting it would make `ensure_release`
extract through `fetch_zip`, and these archives do not fit on disk expanded — Emerson's is about
396 GB. Each loader opens the cached archive and reads one member at a time instead.
"""

from __future__ import annotations

from portmanteau.data.releases import Release

__all__ = ["RELEASES", "Release"]


def _entry(release: Release) -> tuple[str, Release]:
    return release.name, release


RELEASES: dict[str, Release] = dict([
    _entry(Release(
        database="emerson",
        version="2017-natgen",
        url="https://adaptivepublic.blob.core.windows.net/publishedproject-supplements"
            "/emerson-2017-natgen/emerson-2017-natgen.zip",
        sha256="ef81d2be5e1a6d6da172ef8185ae988350f32b742115308670979728eb6515bc",
        filename="emerson-2017-natgen.zip",
        min_bytes=19_000_000_000,
        released="2017-05-01",
        retrieved="2026-11-29",
        citation="Emerson RO et al., Immunosequencing identifies signatures of cytomegalovirus "
                 "exposure history and HLA-mediated effects on the T cell repertoire. "
                 "Nat Genet 49:659-665 (2017). doi:10.1038/ng.3822",
        notes="786 immunoSEQ TCRB repertoires in two cohorts, 19,891,427,443 bytes compressed and "
              "about 396 GB expanded; one TSV per subject, named <sample_name>.tsv, each carrying "
              "~100 columns of which most are sample-level values repeated per row. Subject "
              "metadata is not a separate file: it is packed into every row's "
              "`sample_catalog_tags`, which is what `emerson.build_sample_metadata` unpacks. "
              "⚠️ Class I HLA typing covers 626 of the 786 — cohort 1 only, two-digit A and B "
              "with no C locus and no class II at all — and CMV serostatus is missing for 26.",
    )),
])
