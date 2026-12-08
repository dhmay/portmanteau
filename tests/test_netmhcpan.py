"""netMHCpan output parsing, on output captured from the real 4.2 binary."""

import pytest

from portmanteau.mhc import netmhcpan as nm

#: Real output, three peptides on HLA-A*02:01. The first is a strong binder, so its line carries a
#: `<= SB` token and has 18 tokens; the others are non-binders and have 16.
REAL = """\
--------------------------------------------------------------------------------------------------------------------------------------------------------------
 Pos         MHC           Peptide      Core Of Gp Gl Ip Il             Icore        Identity    Score    %Rank Score_BA %Rank_BA  Aff(nM) BindLevel
--------------------------------------------------------------------------------------------------------------------------------------------------------------
   1 HLA-A*02:01         NLVPMVATV NLVPMVATV  0  0  0  0  0         NLVPMVATV         PEPLIST 0.904030    0.047 0.711055    0.225    22.79 <= SB
   2 HLA-A*02:01         NLVPMVATG NLVPMVATG  0  0  0  0  0         NLVPMVATG         PEPLIST 0.004647    9.644 0.179659    9.738  7157.47
   3 HLA-A*02:01          NLVPMVAT NLV-PMVAT  0  0  0  3  1          NLVPMVAT         PEPLIST 0.001314   15.957 0.083385   22.427 20283.72
--------------------------------------------------------------------------------------------------------------------------------------------------------------
"""
PEPTIDES = ["NLVPMVATV", "NLVPMVATG", "NLVPMVAT"]


def test_parses_binders_and_non_binders_with_the_right_columns():
    pdf = nm.parse_output(REAL, PEPTIDES, "HLA-A*02:01").set_index("peptide")
    assert pdf.loc["NLVPMVATV", "rank_el"] == 0.047
    assert pdf.loc["NLVPMVATV", "rank_ba"] == 0.225
    assert pdf.loc["NLVPMVATV", "aff_nm"] == 22.79
    assert pdf.loc["NLVPMVATV", "bind_level"] == "SB"
    assert pdf.loc["NLVPMVATG", "rank_el"] == 9.644 and pdf.loc["NLVPMVATG", "bind_level"] == ""
    assert pdf.loc["NLVPMVAT", "core"] == "NLV-PMVAT"   # a bulged core is kept, not normalised


def test_a_missing_peptide_raises_rather_than_returning_a_smaller_frame():
    with pytest.raises(RuntimeError, match="no score for 1 of 4"):
        nm.parse_output(REAL, PEPTIDES + ["AAAAAAAAA"], "HLA-A*02:01")


def test_a_different_allele_in_the_output_raises():
    with pytest.raises(RuntimeError, match="asked for HLA-A\\*24:02"):
        nm.parse_output(REAL, PEPTIDES, "HLA-A*24:02")


def test_a_duplicated_row_raises():
    doubled = REAL.replace("   2 HLA-A*02:01         NLVPMVATG", "   2 HLA-A*02:01         NLVPMVATV")
    with pytest.raises(RuntimeError, match="twice"):
        nm.parse_output(doubled, PEPTIDES, "HLA-A*02:01")


@pytest.mark.parametrize("peptide", ["NLVPMVA", "NLVPMVATVAAA", "NLVPMVAXV", "nlvpmvatv"])
def test_a_peptide_outside_8_to_11_or_non_standard_is_refused(peptide, monkeypatch, tmp_path):
    # The binary is resolved first, so give it one that exists; the refusal must still come from
    # the peptide check and not from a missing executable.
    stub = tmp_path / "netMHCpan"
    stub.write_text("#!/bin/sh\nexit 1\n")
    stub.chmod(0o755)
    monkeypatch.setenv(nm.BINARY_ENV_VAR, str(stub))
    with pytest.raises(ValueError, match="8-11mers"):
        nm.score_peptides([peptide], "HLA-A*02:01")


def test_an_explicit_binary_wins_over_the_environment(monkeypatch, tmp_path):
    stub = tmp_path / "netMHCpan"
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)
    monkeypatch.setenv(nm.BINARY_ENV_VAR, "/nowhere/netMHCpan")
    assert nm.resolve_binary(stub) == stub


def test_the_environment_variable_is_used_when_no_binary_is_passed(monkeypatch, tmp_path):
    stub = tmp_path / "netMHCpan"
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)
    monkeypatch.setenv(nm.BINARY_ENV_VAR, str(stub))
    assert nm.resolve_binary() == stub


def test_a_bad_path_raises_and_names_where_it_came_from(monkeypatch):
    monkeypatch.setenv(nm.BINARY_ENV_VAR, "/nowhere/netMHCpan")
    with pytest.raises(FileNotFoundError, match=r"\$NETMHCPAN"):
        nm.resolve_binary()


def test_no_binary_anywhere_raises_naming_all_three_places(monkeypatch):
    monkeypatch.delenv(nm.BINARY_ENV_VAR, raising=False)
    monkeypatch.setattr(nm.shutil, "which", lambda _: None)
    with pytest.raises(FileNotFoundError, match="pass binary=, set"):
        nm.resolve_binary()


def _binary_available() -> bool:
    """Whether a netMHCpan can be resolved at all — `$NETMHCPAN` counts, not just `PATH`."""
    try:
        nm.resolve_binary()
    except FileNotFoundError:
        return False
    return True


@pytest.mark.skipif(not _binary_available(), reason="no netMHCpan resolvable here")
def test_live_binary_reproduces_the_known_nlv_score_and_keeps_input_order():
    pdf = nm.score_peptides(["NLVPMVATG", "NLVPMVATV", "NLVPMVATG"], "HLA-A*02:01")
    assert list(pdf.peptide) == ["NLVPMVATG", "NLVPMVATV"]      # distinct, in input order
    assert pdf.set_index("peptide").loc["NLVPMVATV", "rank_el"] == 0.047
