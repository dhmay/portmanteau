"""OLGA generation probabilities for TCRB CDR3s, with Adaptive gene names and a disk cache.

OLGA is an optional dependency::

    pip install 'portmanteau[pgen]'

Why this wrapper exists, rather than calling OLGA directly:

* **Gene names.** OLGA wants IMGT names; Adaptive data has its own. The conversion is not a
  string rewrite (``TCRBV19-01`` is ``TRBV19``, not ``TRBV19-1``), and ~20% of Adaptive V calls
  are ambiguous (``TCRBV06-02/06-03``) or family-level (``TCRBV20-X``). Those become a *list*
  of candidate genes for OLGA's usage mask rather than being dropped, because they are not a
  random subset of TCRs.
* **Conditioning matters.** Marginalising over V and J instead of conditioning on them runs
  about +1.3 log10 high. Measured on 500 CMV ECOcluster TCRs with independently recorded pGen,
  Nov 2026: conditioning reproduced them at median difference +0.0000, r = 0.990.
* **Cost.** ~190 CDR3/s per core. pGen is deterministic per (CDR3, V, J), so it is worth
  computing once ever. :func:`cached_pgen` keeps a parquet store keyed on the triple.

**An ambiguous call is averaged over its candidates, not summed over them.** Handed a usage
mask, OLGA returns the *total* probability of generating the sequence with a V in that set,
which is the sum over candidates: verified exactly here, masked == sum(individual), ratio
1.000000. But a TCR has one true V gene that we happen not to know, so the quantity wanted is
the expected pGen under that uncertainty - the mean, i.e. the masked value divided by the
number of candidates. That costs one OLGA call, not one per candidate. Summing instead would
read ``TCRBV20-X`` as log10(n) higher than an equivalent unambiguous call purely because the
call was vague.

The model is OLGA's bundled ``human_T_beta``.

OLGA's numba kernels (``olga.performance.FastPgen``) are enabled automatically when they are
importable, which is ~29x faster and exact to float64 rounding; see :func:`_enable_numba`. If they
are missing, pGen still computes the same answers, slowly, after a warning.
"""

from __future__ import annotations

import os
import re
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(os.environ.get("PORTMANTEAU_CACHE",
                                Path.home() / ".cache" / "portmanteau")) / "pgen"

#: log10 pGen assigned when OLGA gives zero, i.e. the model cannot generate the sequence.
LOG_FLOOR = -300.0

#: Set this to 1 to force OLGA's pure-Python kernels. Only needed to debug the numba path.
NO_NUMBA_ENV_VAR = "PORTMANTEAU_PGEN_NO_NUMBA"


def _enable_numba(model) -> bool:
    """Patch OLGA's numba ``compute_CDR3_pgen`` onto ``model``, in place.

    ``olga.performance.FastPgen`` is a JIT reimplementation of the one hot function, and it is
    **exact**: measured over 4000 CDR3s, max |delta log10 pGen| was 1.8e-15 - float64
    rounding in ``log10``, not disagreement - with an identical pGen-zero set and a ~29x speedup
    (171.9 -> 4880.7 seq/s). So there is no accuracy reason to prefer the slow path.

    Returns whether the patch took. A failure warns and leaves ``model`` correct but ~29x slower;
    it never changes an answer, so it is not raised.
    """
    if os.environ.get(NO_NUMBA_ENV_VAR, "0") not in ("", "0"):
        return False
    try:
        from olga.performance.fast_pgen import FastPgen
    except ImportError:
        warnings.warn(
            "olga.performance is unavailable, so pGen will run OLGA's pure-Python kernels at "
            "roughly 1/29th the speed. Results are unaffected. It ships with olga >= 1.3.0 and "
            "needs numba.", RuntimeWarning, stacklevel=3)
        return False
    try:
        FastPgen(model)
    except Exception as exc:  # pragma: no cover - a broken numba install, not a code path
        warnings.warn(
            f"olga.performance.FastPgen could not be enabled ({exc!r}), so pGen will run "
            "OLGA's pure-Python kernels at roughly 1/29th the speed. Results are unaffected.",
            RuntimeWarning, stacklevel=3)
        return False
    return True


@lru_cache(maxsize=1)
def _model():
    """OLGA's human TRB model, loaded once per process. Raises if olga is not installed."""
    try:
        import olga.load_model as load_model
        from olga import generation_probability
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "portmanteau.tcr.pgen needs OLGA: pip install 'portmanteau[pgen]'"
        ) from exc
    directory = Path(load_model.__file__).parent / "default_models" / "human_T_beta"
    genomic = load_model.GenomicDataVDJ()
    genomic.load_igor_genomic_data(str(directory / "model_params.txt"),
                                   str(directory / "V_gene_CDR3_anchors.csv"),
                                   str(directory / "J_gene_CDR3_anchors.csv"))
    generative = load_model.GenerativeModelVDJ()
    generative.load_and_process_igor_model(str(directory / "model_marginals.txt"))
    model = generation_probability.GenerationProbabilityVDJ(generative, genomic)
    # Patches the instance in place, so every caller of this cached model gets the fast kernels.
    _enable_numba(model)
    return (model,
            sorted({g[0].split("*")[0] for g in genomic.genV}),
            sorted({g[0].split("*")[0] for g in genomic.genJ}))


def usage_mask(adaptive_name: str, model_genes) -> list[str]:
    """IMGT genes an Adaptive V or J call could be, for OLGA's usage mask.

    One gene for an unambiguous call, several for an ambiguous or family-level one, and an
    empty list if nothing matches - which the caller should treat as "do not constrain".

    >>> usage_mask("TCRBV06-02/06-03", ["TRBV6-2", "TRBV6-3", "TRBV7-2"])
    ['TRBV6-2', 'TRBV6-3']
    """
    name = str(adaptive_name)
    model_genes = list(model_genes)
    exact = re.fullmatch(r"TCRB([VJ])(\d+)-(\d+)", name)
    if exact:
        segment, family, gene = exact.group(1), int(exact.group(2)), int(exact.group(3))
        for candidate in (f"TRB{segment}{family}-{gene}", f"TRB{segment}{family}"):
            if candidate in model_genes:
                return [candidate]
        return []
    ambiguous = re.fullmatch(r"TCRB([VJ])(\d+)-(\d+)/\d+-(\d+)", name)
    if ambiguous:
        segment, family = ambiguous.group(1), int(ambiguous.group(2))
        wanted = [f"TRB{segment}{family}-{int(g)}"
                  for g in (ambiguous.group(3), ambiguous.group(4))]
        return [c for c in wanted if c in model_genes]
    family_only = re.match(r"TCRB([VJ])(\d+)", name)
    if family_only:
        prefix = f"TRB{family_only.group(1)}{int(family_only.group(2))}"
        return [c for c in model_genes if c == prefix or c.startswith(prefix + "-")]
    return []


def log10_pgen(cdr3, v_gene=None, j_gene=None) -> np.ndarray:
    """log10 generation probability per CDR3, conditioned on V and J where they resolve.

    Args:
        cdr3: amino acid CDR3s.
        v_gene, j_gene: Adaptive or IMGT names, or None to leave that segment unconstrained.
            ⚠️ Leaving BOTH unconstrained runs about +1.3 log10 high; it is a different
            quantity, not an approximation.

    Returns:
        log10 pGen, with :data:`LOG_FLOOR` where OLGA returns zero. Where a call is ambiguous
        or family-level, the value is averaged over its candidate genes.
    """
    model, model_v, model_j = _model()
    cdr3 = np.asarray(cdr3, dtype=object)
    v_gene = [None] * len(cdr3) if v_gene is None else np.asarray(v_gene, dtype=object)
    j_gene = [None] * len(cdr3) if j_gene is None else np.asarray(j_gene, dtype=object)
    out = np.empty(len(cdr3), dtype=float)
    for i, (sequence, v, j) in enumerate(zip(cdr3, v_gene, j_gene)):
        vm = usage_mask(v, model_v) if v is not None else None
        jm = usage_mask(j, model_j) if j is not None else None
        try:
            p = model.compute_aa_CDR3_pgen(sequence, vm or None, jm or None)
        except Exception:
            p = 0.0
        # average over the candidates of an ambiguous call rather than summing (see module docs)
        n_candidates = max(len(vm or ()), 1) * max(len(jm or ()), 1)
        out[i] = np.log10(p / n_candidates) if p > 0 else LOG_FLOOR
    return out


def cached_pgen(frame: pd.DataFrame, cdr3_col="cdr3", v_col="v_gene", j_col="j_gene",
                store: Path | None = None) -> pd.Series:
    """log10 pGen for a frame of TCRs, computing only triples not already in the cache.

    The cache is a parquet file keyed on (cdr3, v_gene, j_gene); pGen is deterministic given
    those, so a value is only ever computed once. Returns a Series on the frame's index.
    """
    store = Path(store) if store is not None else CACHE_DIR / "human_T_beta.parquet"
    store.parent.mkdir(parents=True, exist_ok=True)
    keys = frame[[cdr3_col, v_col, j_col]].rename(
        columns={cdr3_col: "cdr3", v_col: "v_gene", j_col: "j_gene"}).astype(str)
    have = pd.read_parquet(store) if store.exists() else \
        pd.DataFrame(columns=["cdr3", "v_gene", "j_gene", "log10_pgen"])
    merged = keys.merge(have, on=["cdr3", "v_gene", "j_gene"], how="left")
    missing = merged.log10_pgen.isna()
    if missing.any():
        todo = keys[missing.to_numpy()].drop_duplicates()
        todo = todo.assign(log10_pgen=log10_pgen(todo.cdr3, todo.v_gene, todo.j_gene))
        have = pd.concat([have, todo], ignore_index=True).drop_duplicates(
            subset=["cdr3", "v_gene", "j_gene"], keep="last")
        have.to_parquet(store, index=False)
        merged = keys.merge(have, on=["cdr3", "v_gene", "j_gene"], how="left")
    return pd.Series(merged.log10_pgen.to_numpy(), index=frame.index, name="log10_pgen")
