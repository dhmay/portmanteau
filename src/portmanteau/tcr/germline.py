"""Germline-encoded CDR3 residues of human TRBV and TRBJ genes, from IMGT reference sequences.

A V gene encodes the start of the CDR3, from the conserved Cys (IMGT position 104), and a J gene
encodes its end, through the Phe or Trp of the J motif FGXG (IMGT position 118). The CDR3s in
ImmuneCODE include both, so a V gene's germline residues are CDR3 positions 0..n-1, and a J gene's
are the last n positions. Exonuclease trimming and N additions often change the innermost
germline residues, so these counts are upper bounds on how much of any one CDR3 is germline.

The per-allele tables are committed in portmanteau/tcr/data/ and loaded from there. To
rebuild them
from IMGT's current reference sequences:

    python -m portmanteau.tcr.germline

which also records the source files' URLs and sha256 hashes in data/germline_provenance.json.

Gene-*name* conversion is not here: :mod:`portmanteau.tcr.genes` resolves any single gene call,
Adaptive spellings included, to an allele-free IMGT name. What this module adds is the
germline residue counts, and :func:`adaptive_to_imgt_family`, which resolves the ambiguous
(``TCRBV06-02/06-03``) and family-level (``TCRBV20-X``) Adaptive calls that
``genes.normalize_gene`` rejects - about a fifth of calls in Adaptive repertoire data.
"""

import datetime
import hashlib
import json
import re
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

IMGT_REFERENCE_URL = (
    "https://www.imgt.org/download/V-QUEST/IMGT_V-QUEST_reference_directory/Homo_sapiens/TR/{segment}.fasta"
)
DATA_DIR = Path(str(files("portmanteau.tcr") / "data"))
V_ALLELES_CSV = DATA_DIR / "germline_trbv_alleles.csv"
J_ALLELES_CSV = DATA_DIR / "germline_trbj_alleles.csv"
PROVENANCE_JSON = DATA_DIR / "germline_provenance.json"

# In IMGT-gapped V-REGION nucleotide sequences, codon 104 (the conserved Cys) is at nt 310-312
_V_CYS104_NT_START = 309

_CODON_TABLE = dict(
    zip(
        (a + b + c for a in "tcag" for b in "tcag" for c in "tcag"),
        "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
    )
)


def _translate(nt: str) -> str:
    """Translate complete codons of a lowercase nucleotide sequence; unknown codons become X."""
    return "".join(_CODON_TABLE.get(nt[i : i + 3], "X") for i in range(0, len(nt) - 2, 3))


def _read_imgt_fasta(path) -> list[tuple[list[str], str]]:
    """(header fields, sequence) for each record of an IMGT FASTA file."""
    records = []
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            records.append((line[1:].split("|"), ""))
        elif records:
            header, seq = records[-1]
            records[-1] = (header, seq + line.strip().lower())
    return records


def build_v_alleles(fasta_path) -> pd.DataFrame:
    """One row per TRBV allele, with its germline-encoded CDR3 residues.

    Columns: allele, gene, imgt_family, functionality (IMGT: F, ORF, P, or in parentheses if
    partial), orphon, cys104 (amino acid at position 104, normally C), germline_aa (CDR3 residues
    from position 104 on, complete codons only), n_germline_residues, partial_codon_nt (germline
    nucleotides past the last complete codon).
    """
    rows = []
    for header, seq in _read_imgt_fasta(fasta_path):
        cdr3_nt = seq[_V_CYS104_NT_START:].replace(".", "")
        germline_aa = _translate(cdr3_nt)
        allele = header[1]
        gene = allele.split("*")[0]
        rows.append(
            {
                "allele": allele,
                "gene": gene,
                "imgt_family": re.match(r"TRBV\d+", gene).group(0),
                "functionality": header[3],
                "orphon": "/OR" in gene,
                "cys104": germline_aa[:1],
                "germline_aa": germline_aa,
                "n_germline_residues": len(germline_aa),
                "partial_codon_nt": len(cdr3_nt) % 3,
            }
        )
    return pd.DataFrame(rows)


def build_j_alleles(fasta_path) -> pd.DataFrame:
    """One row per TRBJ allele, with its germline-encoded CDR3 residues.

    Columns: allele, gene, imgt_family, functionality, germline_aa (the J-REGION's complete
    codons, in IMGT's reading frame), germline_cdr3_aa (the part in the CDR3: through the F/W of
    the FGXG motif), n_germline_residues (NA if the allele has no FGXG motif).
    """
    rows = []
    for header, seq in _read_imgt_fasta(fasta_path):
        codon_start = int(header[7]) - 1  # IMGT's 1-based codon start
        germline_aa = _translate(seq[codon_start:])
        motif = re.search("[FW]G.G", germline_aa)
        germline_cdr3_aa = germline_aa[: motif.start() + 1] if motif else ""
        allele = header[1]
        gene = allele.split("*")[0]
        rows.append(
            {
                "allele": allele,
                "gene": gene,
                "imgt_family": re.match(r"TRBJ\d+", gene).group(0),
                "functionality": header[3],
                "germline_aa": germline_aa,
                "germline_cdr3_aa": germline_cdr3_aa,
                "n_germline_residues": len(germline_cdr3_aa) if motif else pd.NA,
            }
        )
    return pd.DataFrame(rows).astype({"n_germline_residues": "Int64"})


def load_v_alleles() -> pd.DataFrame:
    """The committed per-allele TRBV table (see build_v_alleles)."""
    return pd.read_csv(V_ALLELES_CSV)


def load_j_alleles() -> pd.DataFrame:
    """The committed per-allele TRBJ table (see build_j_alleles)."""
    return pd.read_csv(J_ALLELES_CSV, dtype={"n_germline_residues": "Int64"})


def _gene_level(alleles: pd.DataFrame, preferred: pd.Series) -> pd.DataFrame:
    """One row per gene: its preferred allele with the most germline residues.

    Partial alleles are truncated, so the longest is the most complete. Alleles where
    `preferred` is False are used only if a gene has no preferred allele.
    """
    alleles = alleles.assign(_preferred=preferred)
    return (
        alleles.sort_values(["_preferred", "n_germline_residues", "allele"], ascending=[False, False, True])
        .drop_duplicates("gene")
        .drop(columns="_preferred")
        .set_index("gene")
        .sort_index()
    )


def v_genes(v_alleles: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per non-orphon TRBV gene, from its longest allele with a Cys at position 104."""
    v_alleles = load_v_alleles() if v_alleles is None else v_alleles
    v_alleles = v_alleles[~v_alleles.orphon]
    return _gene_level(v_alleles, v_alleles.cys104 == "C")


def j_genes(j_alleles: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per TRBJ gene, from its longest allele with an FGXG motif."""
    j_alleles = load_j_alleles() if j_alleles is None else j_alleles
    return _gene_level(j_alleles, j_alleles.n_germline_residues.notna())


def v_family_germline_residues(v_alleles: pd.DataFrame | None = None) -> pd.Series:
    """Germline CDR3 residues per TRBV family, indexed by IMGT family, e.g. TRBV6.

    Every gene in a family has the same count in IMGT's reference sequences; this raises if that
    stops being true.
    """
    by_family = v_genes(v_alleles).groupby("imgt_family").n_germline_residues
    inconsistent = by_family.nunique() > 1
    if inconsistent.any():
        raise ValueError(
            f"V families whose genes differ in germline CDR3 residues: {by_family.unique()[inconsistent].to_dict()}"
        )
    return by_family.first()


def adaptive_to_imgt_family(name: str) -> str | None:
    """Adaptive V or J family or gene name to IMGT family, e.g. TCRBV06-05 or TCRBV06 -> TRBV6.

    Works for ambiguous (TCRBV06-02/06-03) and family-only (TCRBV06-X) calls. None if unparseable.
    """
    match = re.match(r"TCRB([VJ])(\d+)", str(name))
    return f"TRB{match.group(1)}{int(match.group(2))}" if match else None


def v_germline_residues_for_adaptive(vnames: pd.Series) -> pd.Series:
    """Germline CDR3 residues for Adaptive V gene or family names, by family. NA if unmappable."""
    by_family = v_family_germline_residues()
    return vnames.map(adaptive_to_imgt_family).map(by_family).astype("Int64")


def j_germline_residues_for_adaptive(jgenes: pd.Series) -> pd.Series:
    """Germline CDR3 residues for Adaptive J gene names, by gene (J families aren't consistent).
    NA for family-only calls like TCRBJ02-X."""
    from .genes import normalize_gene

    table = j_genes()
    imgt_names = {name: normalize_gene(name) for name in jgenes.unique()}
    return jgenes.map(imgt_names).map(table.n_germline_residues).astype("Int64")


def rebuild(cache_dir=None) -> None:
    """Download IMGT's TRBV and TRBJ reference sequences and rewrite the committed tables.

    Downloads are cached by portmanteau; pass cache_dir (or delete the cached files) to fetch
    IMGT's current versions.
    """
    from ..data.download import fetch

    sources = {}
    tables = {"TRBV": (build_v_alleles, V_ALLELES_CSV), "TRBJ": (build_j_alleles, J_ALLELES_CSV)}
    for segment, (build, csv_path) in tables.items():
        url = IMGT_REFERENCE_URL.format(segment=segment)
        path = fetch(url, dest_dir=cache_dir)
        build(path).to_csv(csv_path, index=False)
        sources[segment] = {
            "url": url,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "output": csv_path.name,
        }
    # fail now, rather than at load time, if the V-family rule no longer holds
    v_family_germline_residues()
    PROVENANCE_JSON.write_text(
        json.dumps(
            {"built": datetime.date.today().isoformat(), "command": "python -m portmanteau.tcr.germline",
             "sources": sources},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    rebuild()
    print(f"Wrote {V_ALLELES_CSV}, {J_ALLELES_CSV} and {PROVENANCE_JSON}")


def position_entropy(sequences: pd.Series, n_positions: int, from_end: bool = False) -> pd.Series:
    """Shannon entropy in bits of the amino acid at each of the first (or last) n_positions."""
    entropies = {}
    for position in range(n_positions):
        column = sequences.str[-(position + 1)] if from_end else sequences.str[position]
        proportions = column.value_counts(normalize=True)
        entropies[position] = -(proportions * np.log2(proportions)).sum()
    return pd.Series(entropies)


def entropy_by_extent(pdf: pd.DataFrame, gene_col: str, extent_col: str, n_positions: int = 8,
                      from_end: bool = False, min_tcrs: int = 200):
    """Per-position CDR3 entropy within each gene, averaged over genes of the same extent.

    Computing entropy *within* a gene is the point: pooling across genes would mix their
    different germline sequences and show diversity where there is none. Genes with fewer than
    `min_tcrs` TCRs are left out.

    Returns:
        (extent x position table, the per-gene table it was averaged from).
    """
    per_gene = pd.DataFrame([
        {"gene": gene, "extent": group[extent_col].iloc[0], "n": len(group),
         **position_entropy(group.cdr3, n_positions, from_end=from_end)}
        for gene, group in pdf.groupby(gene_col) if len(group) >= min_tcrs
    ])
    by_extent = pd.DataFrame({
        extent: pd.Series({position: np.average(group[position], weights=group.n)
                           for position in range(n_positions)})
        for extent, group in per_gene.groupby("extent")}).T
    return by_extent.rename_axis("germline residues"), per_gene
