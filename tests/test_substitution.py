"""BLOSUM62: the generated table must have the right shape, symmetry and well-known values."""
import pytest

from portmanteau.sequence import substitution as sub


@pytest.mark.parametrize("a,b,want", [("A", "A", 4), ("W", "W", 11), ("C", "C", 9), ("A", "R", -1),
                                      ("L", "I", 2), ("K", "R", 2), ("D", "E", 2), ("W", "G", -2),
                                      ("P", "P", 7), ("F", "Y", 3), ("M", "L", 2), ("M", "G", -3)])
def test_known_values_in_both_directions(a, b, want):
    assert sub.blosum62(a, b) == want == sub.blosum62(b, a)


def test_the_table_is_20_by_20_and_symmetric_with_a_positive_diagonal():
    assert len(sub.RESIDUE_PAIR_BLOSUM62_MAP) == 400
    assert len(sub.AMINO_ACIDS) == 20
    for a in sub.AMINO_ACIDS:
        assert sub.blosum62(a, a) > 0
        for b in sub.AMINO_ACIDS:
            assert sub.blosum62(a, b) == sub.blosum62(b, a)


def test_every_pair_of_standard_residues_is_scored():
    for a in sub.AMINO_ACIDS:
        for b in sub.AMINO_ACIDS:
            assert isinstance(sub.blosum62(a, b), int)


def test_a_non_standard_residue_raises_rather_than_scoring():
    with pytest.raises(KeyError, match="no BLOSUM62 score"):
        sub.blosum62("A", "X")
    with pytest.raises(KeyError, match="no BLOSUM62 score"):
        sub.blosum62("B", "A")


def test_the_scores_span_the_expected_range():
    values = sub.RESIDUE_PAIR_BLOSUM62_MAP.values()
    assert min(values) == -4
    assert max(values) == 11
