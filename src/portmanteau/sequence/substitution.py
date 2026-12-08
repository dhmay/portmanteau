"""Amino-acid substitution scores: how conservative is replacing one residue with another.

    from portmanteau.sequence.substitution import blosum62

    blosum62("M", "L")    # 2   a swap seen more often than chance
    blosum62("M", "G")    # -3  less often

⚠️ **A substitution score is a PRIOR, not a prediction.** BLOSUM62 says how often evolution
accepts a swap in aligned protein families, and that is all it says. It is not a model of whether
a protein keeps its function, whether a peptide is still presented, or whether a receptor still
recognizes it. Name columns carrying it so a reader cannot mistake it for one — a `prior_` prefix
works — and keep it in a separate column from any measurement or prediction it sits beside.

Positive means a substitution seen more often than chance, zero chance, negative less often. The
matrix is symmetric, and its diagonal is positive everywhere.

⚠️ **The 20 x 20 table below is GENERATED, not hand-typed**, and `tests/test_substitution.py`
checks its shape, its symmetry and a spread of well-known values. Never edit a cell by hand.

This module needs nothing beyond the standard library.
"""
from __future__ import annotations

__all__ = ["AMINO_ACIDS", "RESIDUE_PAIR_BLOSUM62_MAP", "blosum62"]

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

_BLOSUM62_TEXT = """
     A  C  D  E  F  G  H  I  K  L  M  N  P  Q  R  S  T  V  W  Y
A    4  0 -2 -1 -2  0 -2 -1 -1 -1 -1 -2 -1 -1 -1  1  0  0 -3 -2
C    0  9 -3 -4 -2 -3 -3 -1 -3 -1 -1 -3 -3 -3 -3 -1 -1 -1 -2 -2
D   -2 -3  6  2 -3 -1 -1 -3 -1 -4 -3  1 -1  0 -2  0 -1 -3 -4 -3
E   -1 -4  2  5 -3 -2  0 -3  1 -3 -2  0 -1  2  0  0 -1 -2 -3 -2
F   -2 -2 -3 -3  6 -3 -1  0 -3  0  0 -3 -4 -3 -3 -2 -2 -1  1  3
G    0 -3 -1 -2 -3  6 -2 -4 -2 -4 -3  0 -2 -2 -2  0 -2 -3 -2 -3
H   -2 -3 -1  0 -1 -2  8 -3 -1 -3 -2  1 -2  0  0 -1 -2 -3 -2  2
I   -1 -1 -3 -3  0 -4 -3  4 -3  2  1 -3 -3 -3 -3 -2 -1  3 -3 -1
K   -1 -3 -1  1 -3 -2 -1 -3  5 -2 -1  0 -1  1  2  0 -1 -2 -3 -2
L   -1 -1 -4 -3  0 -4 -3  2 -2  4  2 -3 -3 -2 -2 -2 -1  1 -2 -1
M   -1 -1 -3 -2  0 -3 -2  1 -1  2  5 -2 -2  0 -1 -1 -1  1 -1 -1
N   -2 -3  1  0 -3  0  1 -3  0 -3 -2  6 -2  0  0  1  0 -3 -4 -2
P   -1 -3 -1 -1 -4 -2 -2 -3 -1 -3 -2 -2  7 -1 -2 -1 -1 -2 -4 -3
Q   -1 -3  0  2 -3 -2  0 -3  1 -2  0  0 -1  5  1  0 -1 -2 -2 -1
R   -1 -3 -2  0 -3 -2  0 -3  2 -2 -1  0 -2  1  5 -1 -1 -3 -3 -2
S    1 -1  0  0 -2  0 -1 -2  0 -2 -1  1 -1  0 -1  4  1 -2 -3 -2
T    0 -1 -1 -1 -2 -2 -2 -1 -1 -1 -1  0 -1 -1 -1  1  5  0 -2 -2
V    0 -1 -3 -2 -1 -3 -3  3 -2  1  1 -3 -2 -2 -3 -2  0  4 -3 -1
W   -3 -2 -4 -3  1 -2 -2 -3 -3 -2 -1 -4 -4 -2 -3 -3 -2 -3 11  2
Y   -2 -2 -3 -2  3 -3  2 -1 -2 -1 -1 -2 -3 -1 -2 -2 -2 -1  2  7
"""


def blosum62(seed_residue: str, variant_residue: str) -> int:
    """The BLOSUM62 score for replacing `seed_residue` with `variant_residue` (symmetric).

    Positive means a substitution seen more often than chance, zero chance, negative less often.
    A prior only; see the module docstring. Raises `KeyError` on a non-standard residue.
    """
    try:
        return RESIDUE_PAIR_BLOSUM62_MAP[(seed_residue, variant_residue)]
    except KeyError:
        raise KeyError(f"no BLOSUM62 score for ({seed_residue!r}, {variant_residue!r}); "
                       f"residues must be one of {AMINO_ACIDS}") from None


def _parse(text: str) -> dict[tuple[str, str], int]:
    lines = [line for line in text.strip("\n").splitlines() if line.strip()]
    columns = lines[0].split()
    parsed = {}
    for line in lines[1:]:
        row, *values = line.split()
        assert len(values) == len(columns), f"row {row} has {len(values)} values"
        for column, value in zip(columns, values):
            parsed[(row, column)] = int(value)
    return parsed


#: (seed residue, variant residue) -> BLOSUM62 score.
RESIDUE_PAIR_BLOSUM62_MAP: dict[tuple[str, str], int] = _parse(_BLOSUM62_TEXT)
assert len(RESIDUE_PAIR_BLOSUM62_MAP) == 400, "BLOSUM62 table is not 20 x 20"
