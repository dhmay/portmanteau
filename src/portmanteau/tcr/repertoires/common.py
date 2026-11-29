"""The column vocabulary every repertoire loader here emits, and the immunoSEQ reshape.

Two separate things live in this module and it is worth keeping them apart.

**`REPERTOIRE_SCHEMA` is the output contract** — `tcr`, `cdr3`, `vgene`, `jgene`, `vfamily`,
`cdr3len`, `productive`. It is deliberately the same vocabulary `portmanteau.tcr.publicdb.common`
reshapes into, so a function written against one can be handed the other. A loader that cannot
produce a column leaves it out rather than inventing it.

**`ADAPTIVE_COLUMNS` and `add_adaptive_columns` are immunoSEQ-specific** — the subset of Adaptive's
~100 columns worth keeping, and the derived columns computed from them. They are shared because
most published bulk cohorts (Emerson, ImmuneCODE, Elyanow, Towlerton) are immunoSEQ runs with the
same header; a cohort from another pipeline supplies its own reshape and reuses only the schema.

⚠️ **`cdr3len` counts residues, not nucleotides.** Adaptive's own `cdr3_length` column is in
nucleotides. Anything comparing a length here against a number from an Adaptive file has to know
which one it is holding, so this module never passes that column through.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["ADAPTIVE_COLUMNS", "ADAPTIVE_RENAMES", "AMINO_ACIDS", "REPERTOIRE_SCHEMA",
           "add_adaptive_columns"]

#: The 20 standard amino acids. A CDR3 containing anything else does not encode a protein.
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

#: The columns every loader in this subpackage emits. See the module docstring.
REPERTOIRE_SCHEMA = ["tcr", "cdr3", "vgene", "jgene", "vfamily", "cdr3len", "productive"]

#: Columns kept from an Adaptive immunoSEQ repertoire file. The files carry ~100, most of them
#: sample-level values repeated on every row, which is why they are so large. The trimming and
#: insertion counts are kept because they give the actual germline boundary for each
#: rearrangement, where `portmanteau.tcr.germline` can only infer a per-gene constant.
ADAPTIVE_COLUMNS = [
    "sample_name", "amino_acid", "bio_identity", "frame_type", "templates",
    "v_gene", "j_gene", "v_resolved", "j_resolved",
    "v_deletions", "j_deletions", "n1_insertions", "n2_insertions",
]

#: Adaptive's column names to `REPERTOIRE_SCHEMA`'s.
ADAPTIVE_RENAMES = {"bio_identity": "tcr", "amino_acid": "cdr3",
                    "v_gene": "vgene", "j_gene": "jgene"}


def add_adaptive_columns(pdf: pd.DataFrame) -> pd.DataFrame:
    """Rename an immunoSEQ frame to `REPERTOIRE_SCHEMA` and add the derived columns.

    Drops rows with no amino acid sequence at all — out-of-frame and stop-codon rearrangements
    have none — because every derived column below is a function of the CDR3 string.

    Adds:
        vfamily: the V gene's family, by truncating at the first "-". ⚠️ A string operation, not
            `portmanteau.tcr.genes.gene_family`, which normalises to IMGT spelling first; this
            keeps Adaptive's own spelling so it still joins against the `vgene` column beside it.
        cdr3len: CDR3 length in **residues**.
        productive: in-frame *and* encoding only standard amino acids. Adaptive's `frame_type`
            alone is not enough: a row can be "In" and still carry a non-standard residue.

    Args:
        pdf: a frame with Adaptive's own column names, at least those in `ADAPTIVE_RENAMES`.

    Returns:
        A new frame. Row order is preserved; the index is not reset.
    """
    missing = set(ADAPTIVE_RENAMES) - set(pdf.columns)
    if missing:
        raise ValueError(
            f"not an immunoSEQ frame: missing {sorted(missing)}. Got {list(pdf.columns)}")
    pdf = pdf.rename(columns=ADAPTIVE_RENAMES)
    pdf = pdf[pdf.cdr3.notna()].copy()
    pdf["vfamily"] = pdf.vgene.str.split("-").str[0]
    pdf["cdr3len"] = pdf.cdr3.str.len()
    encodes_protein = ~pdf.cdr3.str.contains(f"[^{''.join(AMINO_ACIDS)}]", regex=True)
    pdf["productive"] = (pdf.frame_type == "In") & encodes_protein
    return pdf
