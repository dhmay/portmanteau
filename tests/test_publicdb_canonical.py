"""The canonical species maps, and the prefix traps that are the reason they are exact."""

import pandas as pd
import pytest

from portmanteau.tcr.publicdb.canonical import (
    HOMO_SAPIENS,
    IEDB_SPECIES,
    UNRESOLVED,
    VDJDB_SPECIES,
    canonical_species,
    canonical_species_by_source,
)


def test_both_maps_are_total_over_their_own_keys():
    for mapping in (VDJDB_SPECIES, IEDB_SPECIES):
        values = pd.Series(list(mapping), dtype="string")
        out = canonical_species(values, "vdjdb" if mapping is VDJDB_SPECIES else "iedb")
        assert out.notna().all()


def test_the_two_sars_viruses_never_merge():
    """⛔ The trap: a `SARS-CoV` prefix merges 158,081 IEDB rows across two different viruses."""
    assert VDJDB_SPECIES["SARS-CoV"] == "sars_cov_1"
    assert VDJDB_SPECIES["SARS-CoV-2"] == "sars_cov_2"
    assert IEDB_SPECIES["SARS-CoV1"] == "sars_cov_1"
    assert IEDB_SPECIES["SARS-CoV2"] == "sars_cov_2"


def test_sars_cov_2_is_recognised_under_the_spelling_a_prefix_would_miss():
    """63 IEDB rows are spelled out in full and start with neither "SARS" nor "SARS-CoV2"."""
    spelled_out = "Severe acute respiratory syndrome coronavirus 2 Wuhan/Hu-1/2019"
    assert not spelled_out.startswith("SARS")
    assert IEDB_SPECIES[spelled_out] == "sars_cov_2"


def test_the_human_herpesvirus_prefix_is_both_too_wide_and_too_narrow():
    """⛔ It catches 7 values / 79,961 rows across five viruses, and still misses HHV-6B."""
    shared = [v for v in IEDB_SPECIES if v.startswith("Human herpesvirus")]
    assert len(shared) == 7
    assert {IEDB_SPECIES[v] for v in shared} == {
        "herpes_simplex_1", "herpes_simplex_2", "varicella_zoster_virus",
        "epstein_barr_virus", "cytomegalovirus"}
    missed = "Human betaherpesvirus 6B (Human herpes virus 6B)"
    assert not missed.startswith("Human herpesvirus")
    assert IEDB_SPECIES[missed] == "human_herpesvirus_6b"


def test_strains_fold_onto_their_species():
    assert (IEDB_SPECIES["Human herpesvirus 5 (Human cytomegalovirus)"]
            == IEDB_SPECIES["Human herpesvirus 5 strain AD169 "
                            "(Human cytomegalovirus (strain AD169))"]
            == "cytomegalovirus")
    influenza_a = {v: t for v, t in IEDB_SPECIES.items() if v.startswith("Influenza A virus")}
    assert len(influenza_a) >= 10
    assert set(influenza_a.values()) == {"influenza_a_virus"}


def test_case_differences_between_spellings_are_both_mapped():
    """HPV16 is capitalised in IEDB and HPV18 is not; dengue appears both ways."""
    assert IEDB_SPECIES["Human papillomavirus 16 (Human papilloma virus type 16)"] == "hpv_16"
    assert IEDB_SPECIES["human papillomavirus 18 (Human papilloma virus type 18)"] == "hpv_18"
    assert IEDB_SPECIES["Dengue virus"] == IEDB_SPECIES[
        "dengue virus type 1 (dengue type 1 D1 virus)"] == "dengue_virus"


def test_the_two_sources_agree_on_the_species_they_share():
    shared = set(VDJDB_SPECIES.values()) & set(IEDB_SPECIES.values())
    assert {"cytomegalovirus", "epstein_barr_virus", "influenza_a_virus", "sars_cov_2",
            "mycobacterium_tuberculosis", HOMO_SAPIENS} <= shared


def test_genus_level_and_non_biological_values_stay_unresolved():
    assert VDJDB_SPECIES["HHV"] == "human_herpesvirus_unspecified"
    assert IEDB_SPECIES["Bacillus [genus]"] == "bacillus_unspecified"
    assert VDJDB_SPECIES["Synthetic"] in UNRESOLVED
    assert VDJDB_SPECIES["Unknown"] in UNRESOLVED
    assert VDJDB_SPECIES["HHV"] in UNRESOLVED


def test_human_self_antigen_is_its_own_token_and_not_unresolved():
    """⚠️ The largest single value in both sources; it must be excludable, not hidden."""
    assert VDJDB_SPECIES["HomoSapiens"] == IEDB_SPECIES["Homo sapiens (human)"] == HOMO_SAPIENS
    assert HOMO_SAPIENS not in UNRESOLVED


def test_an_unmapped_value_raises_rather_than_becoming_null():
    values = pd.Series(["CMV", "Nosuchvirus"], dtype="string")
    with pytest.raises(KeyError, match="Nosuchvirus"):
        canonical_species(values, "vdjdb")


def test_a_null_value_stays_null_without_raising():
    out = canonical_species(pd.Series(["CMV", None], dtype="string"), "vdjdb")
    assert out.tolist()[0] == "cytomegalovirus"
    assert pd.isna(out.tolist()[1])


def test_mcpas_yields_all_null_because_it_records_no_species():
    out = canonical_species(pd.Series(["anything", "at all"], dtype="string"), "mcpas")
    assert out.isna().all()
    assert out.dtype == "string"


def test_by_source_routes_each_row_through_its_own_map():
    pdf = pd.DataFrame({
        "database": ["vdjdb", "iedb", "mcpas"],
        "antigen.species": ["CMV", "Human herpesvirus 5 (Human cytomegalovirus)", "Influenza"],
    })
    out = canonical_species_by_source(pdf)
    assert out.tolist()[:2] == ["cytomegalovirus", "cytomegalovirus"]
    assert pd.isna(out.tolist()[2])


def test_by_source_keeps_the_frames_index():
    pdf = pd.DataFrame({"database": ["vdjdb"], "antigen.species": ["EBV"]}, index=[7])
    out = canonical_species_by_source(pdf)
    assert out.index.tolist() == [7]
