"""Run class I netMHCpan on a peptide list, and parse what comes back, loudly.

    from portmanteau.mhc.netmhcpan import score_peptides

    pdf = score_peptides(["NLVPMVATV", "NLVPMVATG"], "HLA-A*02:01")

One call per allele. The binary is single-threaded and fast on a list of a few thousand peptides
(a few seconds), but on a cluster it is still a cluster executable: run a real batch through the
scheduler rather than on a login node.

**Finding the binary.** `binary=`, else `$NETMHCPAN`, else `netMHCpan` on `PATH`. If none of the
three resolves, the call raises and names all three — it never falls back to a guessed path,
because a wrong path fails later and further from the cause.

⚠️ **Resolve it explicitly rather than through an environment module of the same name.** On a
machine where `netmhcpan` is a module, the default version may be the **class II** binary, which
this parser does not understand, and loading it need not put anything on `PATH`.

⚠️ **Every requested peptide must come back scored, on the requested allele.** A silently missing
row would read downstream as "does not present", which is the wrong answer for the wrong reason,
so a shortfall, a duplicate, or a different allele in the output raises rather than returning a
smaller frame.

The columns are netMHCpan's own, with the EL score labelled `Score` and `%Rank` in its header:

    Pos MHC Peptide Core Of Gp Gl Ip Il Icore Identity Score %Rank Score_BA %Rank_BA Aff(nM) [BindLevel]

`BindLevel` (`<= SB` strong, `<= WB` weak) appears **only on binders**, so a line has 16 tokens or
18, and `bind_level` is `""` for a non-binder. The thresholds are netMHCpan's, not ours.

Written against netMHCpan 4.2; `parse_output` is tested on output captured from that binary.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

__all__ = ["BINARY_ENV_VAR", "COLUMNS", "SCOREABLE_LENGTHS", "parse_output", "resolve_binary",
           "score_peptides"]

#: Names the netMHCpan executable when `binary=` is not passed.
BINARY_ENV_VAR = "NETMHCPAN"
#: netMHCpan is fitted on 8-11mers.
SCOREABLE_LENGTHS = range(8, 12)
COLUMNS = ["peptide", "allele", "core", "score_el", "rank_el", "score_ba", "rank_ba", "aff_nm",
           "bind_level"]

_AMINO_ACIDS = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")


def score_peptides(peptides: list[str], allele: str, *, binary: str | Path | None = None,
                   tmpdir: str | Path | None = None) -> pd.DataFrame:
    """Score `peptides` against one two-field class I allele, e.g. `"HLA-A*02:01"`.

    Args:
        peptides: 8-11mers of standard residues. Duplicates are collapsed.
        allele: one allele, spelled `HLA-A*02:01`; the asterisk is dropped for netMHCpan.
        binary: the netMHCpan executable. Default: `$NETMHCPAN`, else `netMHCpan` on `PATH`.
        tmpdir: where the peptide list is written. Default: the system temporary directory,
            which honours `$TMPDIR`. Pass one where the default is the wrong filesystem.

    Returns:
        One row per distinct input peptide, in input order, with the columns in `COLUMNS`.

    Raises:
        FileNotFoundError: if no netMHCpan executable can be resolved.
        ValueError: if a peptide is not an 8-11mer of standard residues.
        RuntimeError: if the output is missing a peptide, repeats one, or names another allele.
    """
    executable = resolve_binary(binary)
    distinct = list(dict.fromkeys(peptides))
    bad = [p for p in distinct
           if not _AMINO_ACIDS.match(p) or len(p) not in SCOREABLE_LENGTHS]
    if bad:
        raise ValueError(f"netMHCpan takes 8-11mers of standard residues; refusing {bad[:5]} "
                         f"({len(bad)} of {len(distinct)})")
    directory = Path(tmpdir) if tmpdir is not None else Path(tempfile.gettempdir())
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=directory, delete=False) as handle:
        handle.write("\n".join(distinct) + "\n")
        listing = Path(handle.name)
    try:
        # netMHCpan spells alleles without the asterisk: HLA-A*02:01 -> HLA-A02:01
        out = subprocess.run([str(executable), "-p", str(listing), "-a", allele.replace("*", ""),
                              "-BA"],
                             capture_output=True, text=True, check=True,
                             env={**os.environ, "TMPDIR": str(directory)}).stdout
    finally:
        listing.unlink(missing_ok=True)
    scored = parse_output(out, distinct, allele)
    return scored.set_index("peptide").loc[distinct].reset_index()[COLUMNS]


def parse_output(text: str, peptides: list[str], allele: str) -> pd.DataFrame:
    """The scored rows in netMHCpan's text output, raising unless every peptide is there once."""
    wanted = set(peptides)
    rows = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 16 or not parts[0].isdigit() or parts[2] not in wanted:
            continue
        if parts[1] != allele:
            raise RuntimeError(f"asked for {allele} but netMHCpan scored {parts[2]} on {parts[1]}")
        if parts[2] in rows:
            raise RuntimeError(f"netMHCpan returned {parts[2]} twice for {allele}")
        level = parts[-1] if parts[-1] in ("SB", "WB") else ""
        rows[parts[2]] = {"peptide": parts[2], "allele": allele, "core": parts[3],
                          "score_el": float(parts[11]), "rank_el": float(parts[12]),
                          "score_ba": float(parts[13]), "rank_ba": float(parts[14]),
                          "aff_nm": float(parts[15]), "bind_level": level}
    missing = sorted(wanted - set(rows))
    if missing:
        raise RuntimeError(f"netMHCpan returned no score for {len(missing)} of {len(wanted)} "
                           f"peptides on {allele}, which would read downstream as 'does not "
                           f"present': {missing[:5]}")
    return pd.DataFrame(list(rows.values()))


def resolve_binary(binary: str | Path | None = None) -> Path:
    """The netMHCpan executable: `binary`, else `$NETMHCPAN`, else `netMHCpan` on `PATH`.

    ⚠️ Raises rather than returning a guessed path, and names every place it looked. A default
    that does not exist fails inside `subprocess`, far from the thing that is actually wrong.
    """
    candidate = binary or os.environ.get(BINARY_ENV_VAR)
    if candidate:
        path = Path(candidate)
        found = path if path.exists() else (shutil.which(str(candidate)) or None)
        if found is None:
            source = "binary=" if binary else f"${BINARY_ENV_VAR}"
            raise FileNotFoundError(f"{source} is {candidate!r}, which is not an executable here")
        return Path(found)
    on_path = shutil.which("netMHCpan")
    if on_path is None:
        raise FileNotFoundError(
            "no netMHCpan executable: pass binary=, set $" + BINARY_ENV_VAR + ", or put "
            "netMHCpan on PATH. It is licensed separately and is not installed with portmanteau.")
    return Path(on_path)
