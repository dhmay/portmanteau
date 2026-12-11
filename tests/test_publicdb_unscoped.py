"""The unscoped scope (`ANY`, `ALL_ANTIGENS`) and IEDB's Query-API transport.

Two things are locked here that cost real time to find:

- a `filter_species` must treat `ANY` as *every row* and None as *no rows*, and the three
  databases must agree on that, because a scope is passed to all three and a source that quietly
  ignored `ANY` would contribute nothing to a union while raising no error;
- `read_api` must **not** stop on a short page. The server caps a page at 10,000 rows and
  silently truncates a larger `Range`, so the natural `if len(rows) < page: break` reads 10,000 of
  ~305,000 and reports success.
"""
import json

import pandas as pd
import pytest

from portmanteau.tcr.publicdb import combined, iedb, mcpas, vdjdb
from portmanteau.tcr.publicdb.species import ALL_ANTIGENS, ANY, SpeciesPreset

#: Patched in the API tests; `read_api` calls it through the module, not by name.
URLOPEN = "urllib.request.urlopen"

# --- the scope ----------------------------------------------------------------------------


def test_all_antigens_is_unscoped_and_selects_every_source():
    assert ALL_ANTIGENS.is_unscoped
    assert ALL_ANTIGENS.vdjdb is ANY and ALL_ANTIGENS.mcpas is ANY and ALL_ANTIGENS.iedb is ANY
    assert ALL_ANTIGENS.slug == "all"


def test_a_species_preset_is_not_unscoped():
    assert not SpeciesPreset(slug="hhv5", iedb="Human herpesvirus 5").is_unscoped


def test_a_mixed_scope_is_expressible_and_unscoped():
    """`ANY` from one source and nothing from another: the reason ANY is a field value."""
    mixed = SpeciesPreset(slug="vdjdb_only", vdjdb=ANY, mcpas=None, iedb=None)
    assert mixed.is_unscoped
    assert mixed.mcpas is None


def test_a_scope_selecting_nothing_anywhere_is_still_rejected():
    with pytest.raises(ValueError, match="selects nothing"):
        SpeciesPreset(slug="empty")


def test_any_reprs_legibly_so_a_sidecar_is_readable():
    assert repr(ANY) == "ANY"


# --- every filter_species agrees on ANY and None ------------------------------------------

VDJDB_ROWS = pd.DataFrame({
    "antigen.species": ["CMV", "EBV", "InfluenzaA"],
    "antigen.gene": ["pp65", "BMLF1", "MP"],
})
MCPAS_ROWS = pd.DataFrame({
    "Pathology": ["Cytomegalovirus (CMV)", "Influenza", "Diabetes Type 1"],
})
IEDB_ROWS = pd.DataFrame({
    "antigen.species": ["Human herpesvirus 5 (HCMV)", "Influenza A virus", "Homo sapiens"],
})

CASES = [
    pytest.param(vdjdb.filter_species, VDJDB_ROWS, "vdjdb", "CMV", id="vdjdb"),
    pytest.param(mcpas.filter_species, MCPAS_ROWS, "mcpas", "Influenza", id="mcpas"),
    pytest.param(iedb.filter_species, IEDB_ROWS, "iedb", "Human herpesvirus 5", id="iedb"),
]


@pytest.mark.parametrize("fn,rows,field,one", CASES)
def test_any_selects_every_row(fn, rows, field, one):
    out = fn(rows, SpeciesPreset(slug="all", **{field: ANY}))
    assert len(out) == len(rows)


@pytest.mark.parametrize("fn,rows,field,one", CASES)
def test_none_selects_no_row_but_keeps_the_columns(fn, rows, field, one):
    out = fn(rows, SpeciesPreset(slug="other", **{field: "something-else-entirely"}))
    assert len(out) == 0
    assert list(out.columns) == list(rows.columns)


@pytest.mark.parametrize("fn,rows,field,one", CASES)
def test_a_species_still_selects_a_strict_subset(fn, rows, field, one):
    out = fn(rows, SpeciesPreset(slug="one", **{field: one}))
    assert 0 < len(out) < len(rows)


def test_all_antigens_reaches_every_source_through_one_scope():
    """The scope is handed to all three, so each must honour it; a silent zero is the hazard."""
    for fn, rows in ((vdjdb.filter_species, VDJDB_ROWS), (mcpas.filter_species, MCPAS_ROWS),
                     (iedb.filter_species, IEDB_ROWS)):
        assert len(fn(rows, ALL_ANTIGENS)) == len(rows)


# --- the API transport ---------------------------------------------------------------------


def test_api_column_maps_the_flattened_names_the_api_actually_serves():
    """Observed against the live endpoint 20261211; this is the contract, not a guess."""
    assert iedb.api_column("Receptor | Type") == "receptor__type"
    assert iedb.api_column("Receptor | IEDB Receptor ID") == "receptor__iedb_receptor_id"
    assert iedb.api_column("Reference | IEDB IRI") == "reference__iedb_iri"
    assert iedb.api_column("Epitope | Source Molecule") == "epitope__source_molecule"
    assert iedb.api_column("Assay | MHC Allele Names") == "assay__mhc_allele_names"
    assert iedb.api_column("Chain 1 | Junction Calculated") == "chain_1__junction_calculated"
    assert iedb.api_column("Chain 2 | Curated V Gene") == "chain_2__curated_v_gene"
    assert iedb.api_column("Chain 2 | Organism IRI") == "chain_2__organism_iri"


def test_every_column_trim_needs_has_an_api_spelling():
    names = iedb.wanted_flat_columns()
    assert "Chain 2 | Junction Calculated" in names
    assert all("__" in iedb.api_column(name) for name in names)
    assert len(set(map(iedb.api_column, names))) == len(names)


class _FakeResponse:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode()
        self.headers = {}

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def _fake_urlopen(pages, seen):
    """Serve `pages` in order, recording each Range header the loop sent."""
    def urlopen(request, timeout=None):
        seen.append(request.headers.get("Range"))
        return _FakeResponse(pages.pop(0) if pages else [])
    return urlopen


def _api_row():
    return {iedb.api_column(name): None for name in iedb.wanted_flat_columns()}


def test_read_api_does_not_stop_on_a_short_page(monkeypatch):
    """⚠️ The regression that cost a run: the server truncates to its own cap, so a page shorter
    than requested does NOT mean the end of the data."""
    pages = [[_api_row()] * 3, [_api_row()] * 3, [_api_row()] * 1]
    seen = []
    monkeypatch.setattr(URLOPEN, _fake_urlopen(pages, seen))
    pdf = iedb.read_api(page=1000)
    assert len(pdf) == 7, "a short page was treated as the end of the export"
    assert seen[:2] == ["0-999", "3-1002"], seen


def test_read_api_returns_trims_column_names(monkeypatch):
    monkeypatch.setattr(URLOPEN,
                        _fake_urlopen([[_api_row()]], []))
    pdf = iedb.read_api()
    assert list(pdf.columns) == iedb.wanted_flat_columns()


def test_read_api_raises_when_a_column_is_missing(monkeypatch):
    row = _api_row()
    row.pop("chain_2__junction_calculated")
    monkeypatch.setattr(URLOPEN, _fake_urlopen([[row]], []))
    with pytest.raises(RuntimeError, match="column names have changed"):
        iedb.read_api()


def test_read_api_raises_when_the_endpoint_is_empty(monkeypatch):
    monkeypatch.setattr(URLOPEN, _fake_urlopen([], []))
    with pytest.raises(RuntimeError, match="no rows at all"):
        iedb.read_api()


# --- combined's IEDB transport choice ------------------------------------------------------

ALL_VM = SpeciesPreset(slug="all_vm", vdjdb=ANY, mcpas=ANY, iedb=None)
IEDB_ONLY = SpeciesPreset(slug="iedb_only", iedb=ANY)


def test_the_api_transport_keeps_iedbs_zip_out_of_the_cache_key():
    """⚠️ The whole point: derived_frame downloads every release it keys on, so naming the zip
    while reading the API would fetch the archive the API exists to avoid."""
    assert "iedb/2026-10-23" in combined.scope_releases(ALL_ANTIGENS, "zip")
    assert not any(r.startswith("iedb/") for r in combined.scope_releases(ALL_ANTIGENS, "api"))


def test_zip_remains_the_default_transport():
    """No silent substitution: the transports disagree on row count, so the default is explicit."""
    assert combined.DEFAULT_IEDB_TRANSPORT == "zip"
    assert combined.scope_releases(ALL_ANTIGENS) == combined.scope_releases(ALL_ANTIGENS, "zip")


def test_an_api_built_table_cannot_be_read_back_as_the_pinned_release():
    zip_name = combined.ROWS_FILENAME.format(
        species="all", transport=combined.transport_suffix(ALL_ANTIGENS, "zip"))
    api_name = combined.ROWS_FILENAME.format(
        species="all", transport=combined.transport_suffix(ALL_ANTIGENS, "api"))
    assert zip_name != api_name
    assert iedb.DEFAULT_API_SNAPSHOT in api_name
    assert zip_name == "all_rows.parquet", "pre-transport cache names must keep their meaning"


def test_the_suffix_is_empty_when_iedb_is_not_in_scope():
    """A scope without IEDB is unaffected by the transport, so its filename must not move."""
    assert combined.transport_suffix(ALL_VM, "api") == ""
    assert combined.transport_suffix(ALL_VM, "zip") == ""


def test_source_loaders_routes_only_iedb():
    loaders = combined.source_loaders(ALL_ANTIGENS, "api")
    assert loaders["iedb"] is iedb.load_api
    assert loaders["vdjdb"] is vdjdb.load and loaders["mcpas"] is mcpas.load
    assert combined.source_loaders(ALL_ANTIGENS, "zip")["iedb"] is iedb.load


def test_an_iedb_only_scope_over_the_api_is_refused_with_advice():
    """There is no file-backed release to key on, and nothing to union either."""
    with pytest.raises(ValueError, match="load_api"):
        combined.scope_releases(IEDB_ONLY, "api")


@pytest.mark.parametrize("bad", ["API", "zipfile", "", None])
def test_an_unknown_transport_is_rejected(bad):
    with pytest.raises(ValueError, match="iedb_transport must be one of"):
        combined.scope_releases(ALL_ANTIGENS, bad)
