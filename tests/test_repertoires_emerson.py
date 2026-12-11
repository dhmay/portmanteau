"""The repertoire-cohort registry, the cache wiring, and the immunoSEQ reshape.

The cache *machinery* is tested in `test_release_cache.py` — pinning, the no-rehash fast path, the
content checks, the provenance record, `derived_frame`. What is left here is the wiring: which
releases are registered, that each is pinned and guarded, that the `downloads`/`derived` split
survives an environment override, and that the reshape does what the schema promises.

⚠️ **Nothing here touches the 19 GB archive.** The parse functions are exercised against a zip
built in a tmp_path with two members, which is the whole point of keeping the header parsing
separate from the download.
"""
from __future__ import annotations

import zipfile

import pandas as pd
import pytest

from portmanteau.data import download
from portmanteau.tcr.repertoires import cache as cache_module
from portmanteau.tcr.repertoires.cache import (
    CACHE_ENV_VAR,
    cache_root,
    databases,
    derived_root,
    get_release,
    release_dir,
)
from portmanteau.tcr.repertoires.common import (
    ADAPTIVE_COLUMNS,
    AMINO_ACIDS,
    REPERTOIRE_SCHEMA,
    add_adaptive_columns,
)
from portmanteau.tcr.repertoires.emerson import (
    RELEASE,
    build_sample_metadata,
    extracts_dir,
)
from portmanteau.tcr.repertoires.releases import RELEASES

# --- the registry --------------------------------------------------------------------------


def test_emerson_is_registered():
    assert databases() == ["emerson"]
    assert set(RELEASES) == {"emerson/2017-natgen"}
    assert RELEASE in RELEASES


@pytest.mark.parametrize("name", sorted(RELEASES))
def test_every_release_is_pinned_and_size_guarded(name):
    """An unpinned entry is fetched without the check that catches a 404 served as HTML."""
    release = get_release(name)
    assert release.sha256 and len(release.sha256) == 64
    assert release.min_bytes > 1024, "the default 1 KiB floor guards nothing on a 19 GB archive"
    assert release.citation, "a published cohort has a paper to cite"


@pytest.mark.parametrize("name", sorted(RELEASES))
def test_no_release_here_extracts_a_member(name):
    """`member` would route the fetch through fetch_zip, which expands the whole archive."""
    assert get_release(name).member is None


@pytest.mark.parametrize("name", sorted(RELEASES))
def test_no_release_here_is_rolling(name):
    """A cohort archive accompanies a paper: the URL names it, so a hash mismatch is an error."""
    assert get_release(name).rolling is False


# --- the cache wiring ----------------------------------------------------------------------


def test_downloads_and_derived_are_siblings_under_one_namespace():
    """The bug this cache's explicit root works around: derived_root() is cache_root().parent.

    With the default root that parent is the OS cache directory itself, so derived tables land
    outside the portmanteau namespace. Rooting downloads one level down fixes it.
    """
    assert cache_root().name == "downloads"
    assert derived_root().name == "derived"
    assert cache_root().parent == derived_root().parent
    assert cache_root().parent.name == "portmanteau"


def test_default_root_is_the_portable_os_cache_directory(monkeypatch):
    monkeypatch.delenv(CACHE_ENV_VAR, raising=False)
    assert cache_root() == download.cache_dir() / "downloads"


def test_environment_override_keeps_the_downloads_derived_split(monkeypatch, tmp_path):
    """An override must behave like the default, or it reintroduces the unnamespaced derived dir."""
    monkeypatch.setenv(CACHE_ENV_VAR, str(tmp_path))
    assert cache_root() == tmp_path / "downloads"
    assert derived_root() == tmp_path / "derived"
    assert release_dir(RELEASE) == tmp_path / "downloads" / "emerson" / "2017-natgen"
    assert extracts_dir() == tmp_path / "derived" / "emerson" / "2017-natgen" / "extracts"


def test_override_is_read_per_call_not_at_import(monkeypatch, tmp_path):
    """A notebook sets the variable after importing; resolving at import would ignore it."""
    monkeypatch.setenv(CACHE_ENV_VAR, str(tmp_path / "one"))
    first = cache_root()
    monkeypatch.setenv(CACHE_ENV_VAR, str(tmp_path / "two"))
    assert cache_root() != first


def test_download_log_command_names_something_runnable():
    command = cache_module.LOG_COMMAND.format(release=RELEASE)
    assert "portmanteau.tcr.repertoires.cache" in command
    assert RELEASE in command


# --- the immunoSEQ reshape -----------------------------------------------------------------

RAW_ROW = {
    "sample_name": "P00001", "amino_acid": "CASSLGQAYEQYF",
    "bio_identity": "CASSLGQAYEQYF+TCRBV20-01+TCRBJ02-07", "frame_type": "In", "templates": 3,
    "v_gene": "TCRBV20-01", "j_gene": "TCRBJ02-07",
    "v_resolved": "TCRBV20-01*01", "j_resolved": "TCRBJ02-07*01",
    "v_deletions": 2, "j_deletions": 4, "n1_insertions": 3, "n2_insertions": 5,
}


def _raw(*overrides):
    return pd.DataFrame([{**RAW_ROW, **o} for o in (overrides or ({},))])


def test_raw_row_fixture_covers_exactly_the_kept_columns():
    """If ADAPTIVE_COLUMNS gains a column, this fixture has to gain it too."""
    assert set(RAW_ROW) == set(ADAPTIVE_COLUMNS)


def test_reshape_emits_the_whole_schema():
    out = add_adaptive_columns(_raw())
    assert [c for c in REPERTOIRE_SCHEMA if c not in out.columns] == []


def test_reshape_keeps_adaptive_spelling_so_vfamily_joins_against_vgene():
    out = add_adaptive_columns(_raw())
    assert out.loc[0, "vgene"] == "TCRBV20-01"
    assert out.loc[0, "vfamily"] == "TCRBV20"


def test_cdr3len_counts_residues_not_nucleotides():
    out = add_adaptive_columns(_raw())
    assert out.loc[0, "cdr3len"] == len("CASSLGQAYEQYF") == 13


def test_out_of_frame_is_not_productive():
    out = add_adaptive_columns(_raw({"frame_type": "Out"}))
    assert not out.loc[0, "productive"]


def test_in_frame_with_a_nonstandard_residue_is_not_productive():
    """frame_type alone is not enough: a row can be "In" and still carry a * or an X."""
    out = add_adaptive_columns(_raw({"amino_acid": "CASSLGQAYEQ*F"}))
    assert out.loc[0, "frame_type"] == "In"
    assert not out.loc[0, "productive"]


def test_rows_with_no_amino_acid_are_dropped_whatever_productive_only_says():
    out = add_adaptive_columns(_raw({}, {"amino_acid": None}))
    assert len(out) == 1


def test_every_standard_residue_is_accepted():
    """A character class built by hand is easy to get wrong; check all twenty."""
    out = add_adaptive_columns(_raw({"amino_acid": "".join(AMINO_ACIDS)}))
    assert out.loc[0, "productive"]


def test_reshape_refuses_a_frame_that_is_not_immunoseq():
    with pytest.raises(ValueError, match="not an immunoSEQ frame"):
        add_adaptive_columns(pd.DataFrame([{"cdr3": "CASSF"}]))


# --- the metadata parse --------------------------------------------------------------------

_HEADER = ["productive_rearrangements", "sample_catalog_tags", "counting_method", "product_subtype"]

#: One typed cohort-1 subject and one untyped cohort-2 subject. The untyped one is the case the
#: original code got wrong: with no class I typing the bare category name appears *as a value*,
#: and because the key repeats it can sit among real alleles rather than replacing them.
_MEMBERS = {
    "P00001.tsv": ["161024", "Biological Sex:Male,Age:21 Years,Virus Diseases:Cytomegalovirus +,"
                             "HLA MHC class I:HLA-A*02,HLA MHC class I:HLA-B*07,"
                             "Tissue Source:PBMC,Tissue Source:T cells", "v1", "Deep"],
    "Keck0001_MC1.tsv": ["50000", "Biological Sex:Female,Virus Diseases:Cytomegalovirus -,"
                                  "HLA MHC class I:HLA MHC Class I,Tissue Source:PBMC", "v3", ""],
}


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "cohort.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for member, row in _MEMBERS.items():
            zf.writestr(member, "\t".join(_HEADER) + "\n" + "\t".join(row) + "\n")
    return path


def test_metadata_has_one_row_per_member_with_the_leading_columns_first(archive):
    pdf = build_sample_metadata(archive)
    assert len(pdf) == 2
    assert list(pdf.columns[:3]) == ["sample_name", "cmv_status", "cohort"]


def test_cohort_comes_from_the_sample_naming_convention(archive):
    pdf = build_sample_metadata(archive).set_index("sample_name")
    assert pdf.loc["P00001", "cohort"] == "cohort_1"
    assert pdf.loc["Keck0001_MC1", "cohort"] == "cohort_2"


def test_cmv_serostatus_is_mapped_to_one_and_zero(archive):
    pdf = build_sample_metadata(archive).set_index("sample_name")
    assert pdf.loc["P00001", "cmv_status"] == 1
    assert pdf.loc["Keck0001_MC1", "cmv_status"] == 0


def test_repeated_catalog_keys_are_joined_not_overwritten(archive):
    pdf = build_sample_metadata(archive).set_index("sample_name")
    assert pdf.loc["P00001", "hla_class_i"] == "HLA-A*02,HLA-B*07"
    assert pdf.loc["P00001", "Tissue Source"] == "PBMC,T cells"


def test_the_bare_category_name_is_not_read_as_an_allele(archive):
    """The regression the CMVividly code had: an untyped subject must come out with no alleles."""
    pdf = build_sample_metadata(archive).set_index("sample_name")
    assert "HLA MHC Class I" not in str(pdf.loc["Keck0001_MC1", "hla_class_i"])


def test_age_is_parsed_out_of_its_units_and_missing_age_is_none(archive):
    pdf = build_sample_metadata(archive).set_index("sample_name")
    assert pdf.loc["P00001", "age"] == 21
    assert pd.isna(pdf.loc["Keck0001_MC1", "age"])


def test_assay_generation_and_depth_tier_come_from_the_file_columns(archive):
    pdf = build_sample_metadata(archive).set_index("sample_name")
    assert pdf.loc["P00001", "counting_method"] == "v1"
    assert pdf.loc["P00001", "product_subtype"] == "Deep"
    assert pdf.loc["Keck0001_MC1", "counting_method"] == "v3"
    assert pd.isna(pdf.loc["Keck0001_MC1", "product_subtype"])  # empty in the file -> missing


def test_consumed_tags_do_not_survive_as_their_own_columns(archive):
    """Virus Diseases became cmv_status and Age became age; keeping both duplicates them."""
    pdf = build_sample_metadata(archive)
    assert "Virus Diseases" not in pdf.columns
    assert "Age" not in pdf.columns


# --- the generic Adaptive reader ------------------------------------------------------------

import gzip
import io

from portmanteau.tcr.repertoires.adaptive import (
    iter_adaptive_tsvs,
    iter_adaptive_zip,
    read_adaptive_tsv,
)

#: A two-row export carrying every kept column plus junk to be left behind. Row 2 is `Stop`, so
#: it is in the file but not productive - the distinction the module docstring is about.
_EXPORT_ROWS = [
    {**RAW_ROW, "species": "Human", "locus": "TCRB", "cdr3_length": "39"},
    {**RAW_ROW, "amino_acid": "CASSLGQAYEQ*F", "frame_type": "Stop",
     "species": "Human", "locus": "TCRB", "cdr3_length": "39"},
]


def _export_text(rows=None, drop=(), renames=None):
    rows = _EXPORT_ROWS if rows is None else rows
    names = [c for c in rows[0] if c not in drop]
    if renames:
        header = [renames.get(c, c) for c in names]
    else:
        header = names
    out = ["\t".join(header)]
    out += ["\t".join(str(r[c]) for c in names) for r in rows]
    return "\n".join(out) + "\n"


@pytest.fixture
def export(tmp_path):
    path = tmp_path / "S1.tsv"
    path.write_text(_export_text())
    return path


def test_reader_keeps_only_the_columns_worth_keeping(export):
    """An export has ~118 columns, most of them sample-level values repeated per row."""
    pdf = read_adaptive_tsv(export)
    assert "species" not in pdf.columns and "locus" not in pdf.columns
    assert {"cdr3", "vgene", "jgene", "vfamily", "cdr3len", "productive"} <= set(pdf.columns)


def test_reader_drops_the_stop_rearrangement_by_default(export):
    """frame_type == "In" is not the whole test: a Stop row has a CDR3, with a * in it."""
    assert len(read_adaptive_tsv(export)) == 1
    both = read_adaptive_tsv(export, productive_only=False)
    assert len(both) == 2
    assert both.productive.tolist() == [True, False]


def test_reader_uses_the_files_own_cdr3_length_for_nothing(export):
    """The export's cdr3_length is nucleotides; cdr3len must be residues."""
    pdf = read_adaptive_tsv(export)
    assert pdf.cdr3len.iloc[0] == len(RAW_ROW["amino_acid"])


def test_reader_accepts_a_path_a_handle_and_a_gzip(tmp_path, export):
    want = read_adaptive_tsv(export).cdr3.tolist()
    with export.open("rb") as handle:
        assert read_adaptive_tsv(handle).cdr3.tolist() == want
    gz = tmp_path / "S1.tsv.gz"
    gz.write_bytes(gzip.compress(export.read_bytes()))
    assert read_adaptive_tsv(gz).cdr3.tolist() == want


def test_reader_names_the_missing_columns_rather_than_failing_obscurely(tmp_path):
    path = tmp_path / "thin.tsv"
    path.write_text(_export_text(drop=("v_resolved", "n1_insertions")))
    with pytest.raises(ValueError, match=r"missing \['v_resolved', 'n1_insertions'\]"):
        read_adaptive_tsv(path)


def test_an_export_with_no_sample_name_needs_one_supplied(tmp_path):
    path = tmp_path / "anon.tsv"
    path.write_text(_export_text(drop=("sample_name",)))
    with pytest.raises(ValueError, match="carries no `sample_name`"):
        read_adaptive_tsv(path)
    pdf = read_adaptive_tsv(path, sample_name="S9")
    assert pdf.sample_name.unique().tolist() == ["S9"]


def test_renames_let_a_different_dialect_be_read(tmp_path):
    """Unvalidated against a real camelCase export, but the hook has to work."""
    renames = {"aminoAcid": "amino_acid", "vGeneName": "v_gene"}
    inverse = {v: k for k, v in renames.items()}
    path = tmp_path / "camel.tsv"
    path.write_text(_export_text(renames=inverse))
    pdf = read_adaptive_tsv(path, renames=renames)
    assert pdf.cdr3.iloc[0] == RAW_ROW["amino_acid"]
    assert pdf.vgene.iloc[0] == RAW_ROW["v_gene"]


def test_iter_adaptive_tsvs_yields_the_sample_name_with_each_frame(tmp_path, export):
    second = tmp_path / "S2.tsv"
    second.write_text(_export_text([{**_EXPORT_ROWS[0], "sample_name": "S2"}]))
    got = dict(iter_adaptive_tsvs([export, second]))
    assert sorted(got) == ["P00001", "S2"]


def test_iter_adaptive_zip_names_every_member_not_just_the_first(tmp_path):
    """The bug this pins: popping sample_name inside the loop named only member one."""
    archive = tmp_path / "cohort.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name in ("A1", "A2", "A3"):
            zf.writestr(f"{name}.tsv",
                        _export_text([{**_EXPORT_ROWS[0], "sample_name": name}]))
        zf.writestr("notes.txt", "ignore me")
    got = dict(iter_adaptive_zip(archive))
    assert sorted(got) == ["A1", "A2", "A3"], "a .txt member must not be read as an export"
    for name, pdf in got.items():
        assert pdf.sample_name.unique().tolist() == [name]


# --- cohort membership ----------------------------------------------------------------------


def test_cohort_subjects_rejects_an_unknown_cohort(monkeypatch):
    """A typo must name the cohorts that exist, not return an empty list."""
    from portmanteau.tcr.repertoires import emerson as emerson_mod

    monkeypatch.setattr(emerson_mod, "load_emerson_metadata",
                        lambda: pd.DataFrame({"sample_name": ["P1", "K1"],
                                              "cohort": ["cohort_1", "cohort_2"]}))
    with pytest.raises(ValueError, match=r"no cohort 'cohort_3'; have \['cohort_1', 'cohort_2'\]"):
        emerson_mod.cohort_subjects("cohort_3")


def test_cohort_subjects_returns_that_cohort_in_metadata_order(monkeypatch):
    from portmanteau.tcr.repertoires import emerson as emerson_mod

    monkeypatch.setattr(emerson_mod, "load_emerson_metadata",
                        lambda: pd.DataFrame({"sample_name": ["P2", "K1", "P1"],
                                              "cohort": ["cohort_1", "cohort_2", "cohort_1"]}))
    assert emerson_mod.cohort_subjects("cohort_1") == ["P2", "P1"]
    assert emerson_mod.cohort_subjects("cohort_2") == ["K1"]
