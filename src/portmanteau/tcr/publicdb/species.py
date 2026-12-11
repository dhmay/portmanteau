"""Naming one antigen species across three databases that do not agree on how to name it.

Selecting "the rows about this pathogen" is a different operation in each database, and none of
them encodes it obviously. A `SpeciesPreset` carries the three spellings together so a caller
names the species once.

⚠️ **The match modes are not interchangeable, and getting one wrong is silent.** Each was chosen
against the data:

- **VDJdb** matches `antigen.species` exactly, because the column is a short controlled value.
- **McPAS** matches `Pathology` exactly for the same reason — and a *pattern* here is a known
  trap: a `cmv|cytomegalo` regex also catches LCMV, which is a different virus entirely.
- **IEDB** matches `antigen.species` by **prefix**, because it records full organism names with
  strain and host detail appended, so an exact match would drop most rows.

A preset with `None` for a database selects nothing from it, which is how a species absent from
one source is handled: no rows, rather than an error.

⭐ **A field can also be `ANY`, which selects every row that database has.** That is what makes a
species-*unscoped* union — a question about TCRs rather than about one pathogen — expressible as a
`SpeciesPreset` rather than as a second type every `filter_species` would have to branch on.
`ALL_ANTIGENS` is the all-three case. Mixed scopes (`vdjdb=ANY, mcpas=None`) come free and are
occasionally what you want, since the three sources are not equally trustworthy on every question.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum


class _Any(Enum):
    """The type of `ANY`. An Enum so it is a singleton and reprs legibly in a sidecar."""

    ANY = "any"

    def __repr__(self) -> str:
        return "ANY"


#: Select **every** row from a database, rather than one species' rows. The third value a
#: per-database field can take, beside a species string (that species) and None (nothing), so a
#: scope covering everything is still a `SpeciesPreset` and every caller keeps working.
#: ⚠️ A preset using this is **not** about one species, and `antigen.gene` aliasing, which exists
#: to fold one species' spellings together, is rarely meaningful across a whole database.
ANY = _Any.ANY

#: Everything every database has, for a question that is about TCRs rather than one pathogen --
#: an unscoped union. ⚠️ Its derived tables are the largest any of these loaders build.
ALL_ANTIGENS = None  # replaced below, once SpeciesPreset exists


@dataclass(frozen=True)
class SpeciesPreset:
    """How to recognise one antigen species in each of the three public databases.

    Each per-database field takes one of three values, and the third is what makes an unscoped
    union expressible without a parallel type:

    - a **string**, matched as that database's own `filter_species` describes;
    - **None**, selecting nothing from it, which is how a species absent from one source is
      handled;
    - **`ANY`**, selecting every row it has.

    Attributes:
        slug: short identifier used in derived-table filenames, so two scopes cached under the
            same key can never be confused. Keep it filesystem-safe.
        vdjdb: exact `antigen.species` value, None, or `ANY`.
        mcpas: exact `Pathology` value, None, or `ANY`.
        iedb: `antigen.species` prefix, None, or `ANY`.
        gene_aliases: `antigen.gene` spellings to fold together, applied after filtering. One
            database writing a gene two ways otherwise splits a single antigen in two.
    """

    slug: str
    vdjdb: str | _Any | None = None
    mcpas: str | _Any | None = None
    iedb: str | _Any | None = None
    gene_aliases: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.slug or any(c in self.slug for c in r'/\ .'):
            raise ValueError(f"slug must be a non-empty filesystem-safe token, got {self.slug!r}")
        if self.vdjdb is None and self.mcpas is None and self.iedb is None:
            raise ValueError(f"preset {self.slug!r} selects nothing from any database")

    @property
    def is_unscoped(self) -> bool:
        """Whether this scope takes every row from every database it selects from at all."""
        return all(v is ANY or v is None for v in (self.vdjdb, self.mcpas, self.iedb))


ALL_ANTIGENS = SpeciesPreset(slug="all", vdjdb=ANY, mcpas=ANY, iedb=ANY)
