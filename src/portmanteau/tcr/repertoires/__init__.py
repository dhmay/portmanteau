"""Bulk TCR repertoire collections: published cohorts of whole repertoires, loaded one at a time.

A **repertoire** is what one subject's T cells look like — every rearrangement the assay saw, with
no antigen label. That is the difference from `portmanteau.tcr.publicdb`, whose rows are receptors
observed binding something: a repertoire carries no binding assumption, which makes it the
selection-free comparison a structural question needs.

What each module does:

- **`releases`** — the registry: which release of which cohort, with its URL and sha256.
- **`cache`** — the `ReleaseCache` over that registry, and where downloads and derived tables land.
- **`common`** — the column vocabulary every loader here emits, so a repertoire row and a
  `publicdb` row can be handed to the same function.
- **`adaptive`** — reading an immunoSEQ export off disk, by path or handle. Generic: a cohort
  module contributes only *where the bytes are*, never how to parse them.
- **`emerson`** — Emerson et al. 2017, 786 immunoSEQ beta-chain repertoires with CMV serostatus.

⚠️ **These archives are large and are never fully extracted.** Emerson's is 19 GB compressed and
about 396 GB expanded. Every loader here reads one member at a time and keeps only the columns in
`common.ADAPTIVE_COLUMNS`, caching that extract as parquet. Do not hand one of these URLs to
`fetch_zip`, and do not add a convenience that materialises a whole cohort as one table.

Needs the `repertoires` extra (pooch, pyarrow).
"""

from __future__ import annotations

__all__ = ["ADAPTIVE_COLUMNS", "AMINO_ACIDS", "REPERTOIRE_SCHEMA"]

from .common import ADAPTIVE_COLUMNS, AMINO_ACIDS, REPERTOIRE_SCHEMA
