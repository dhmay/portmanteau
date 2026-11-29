"""Germline tables and the Adaptive->IMGT gene mapping.

Moved here from tcrsmalldist in Nov 2026 because every project touching Adaptive TCR data
needs the mapping, and it is not a string rewrite: see test_mapping_is_not_a_string_rewrite.
"""
import pandas as pd
import pytest

from portmanteau.tcr import germline


def test_tables_load():
    v, j = germline.load_v_alleles(), germline.load_j_alleles()
    assert len(v) > 100 and len(j) > 10
    assert {"allele", "gene", "imgt_family", "n_germline_residues"} <= set(v.columns)


def test_gene_level_tables_are_one_row_per_gene():
    v = germline.v_genes()
    assert v.index.is_unique
    assert v.index.name == "gene"
    assert (v.n_germline_residues.between(3, 8)).all()


def test_v_family_germline_residues_is_consistent():
    # raises if IMGT ever makes a family's genes disagree
    s = germline.v_family_germline_residues()
    assert s.index.str.startswith("TRBV").all()


def test_gene_name_conversion_lives_in_tcr_genes():
    """germline deliberately does not duplicate it; see the module docstring."""
    from portmanteau.tcr import genes
    assert genes.normalize_gene("TCRBV19-01") == "TRBV19"      # not TRBV19-1
    assert not hasattr(germline, "adaptive_to_imgt_gene")


def test_adaptive_family_fills_the_gap_genes_leaves():
    """normalize_gene rejects ambiguous and family-level Adaptive calls; this resolves them.

    About a fifth of V calls in Adaptive repertoire data are of these two shapes, so the gap
    is not an edge case.
    """
    from portmanteau.tcr import genes
    for call in ("TCRBV06-02/06-03", "TCRBV06-X"):
        assert genes.normalize_gene(call) is None
        assert germline.adaptive_to_imgt_family(call) == "TRBV6"


def test_adaptive_to_imgt_family():
    assert germline.adaptive_to_imgt_family("TCRBV06-05") == "TRBV6"
    assert germline.adaptive_to_imgt_family("TCRBV06-X") == "TRBV6"       # family-only still maps
    assert germline.adaptive_to_imgt_family("TCRBV06-02/06-03") == "TRBV6"  # ambiguous still maps
    assert germline.adaptive_to_imgt_family("unresolved") is None


def test_germline_residues_for_adaptive_series():
    s = germline.v_germline_residues_for_adaptive(pd.Series(["TCRBV06-05", "unresolved"]))
    assert s.iloc[0] > 0 and pd.isna(s.iloc[1])
