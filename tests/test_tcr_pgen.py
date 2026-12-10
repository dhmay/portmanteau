"""OLGA pGen wrapper. Skipped entirely when the optional `pgen` extra is absent."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

olga = pytest.importorskip("olga", reason="needs the 'pgen' extra")
from portmanteau.tcr import pgen  # noqa: E402

V = ["TRBV6-2", "TRBV6-3", "TRBV7-2", "TRBV19", "TRBV20-1"]


@pytest.mark.parametrize("name,expected", [
    ("TCRBV06-02/06-03", ["TRBV6-2", "TRBV6-3"]),   # ambiguous -> both candidates
    ("TCRBV19-01", ["TRBV19"]),                      # IMGT drops -1 in single-gene families
    ("TCRBV20-X", ["TRBV20-1"]),                     # family-only -> every gene in the family
    ("TCRBV06", ["TRBV6-2", "TRBV6-3"]),             # bare family
    ("unresolved", []),                              # Adaptive's no-call
])
def test_usage_mask(name, expected):
    assert pgen.usage_mask(name, V) == expected


def test_usage_mask_drops_genes_the_model_lacks():
    assert pgen.usage_mask("TCRBV06-02/06-99", V) == ["TRBV6-2"]


def test_log10_pgen_runs_and_is_negative():
    out = pgen.log10_pgen(["CASSLTGDYEQYF"], ["TCRBV05-05"], ["TCRBJ02-05"])
    assert out.shape == (1,) and -30 < out[0] < 0


def test_nonsense_sequence_hits_the_floor():
    out = pgen.log10_pgen(["KKKKWWWWPPPP"], ["TCRBV19-01"], ["TCRBJ02-05"])
    assert out[0] == pgen.LOG_FLOOR


def test_marginalising_runs_high_not_equal():
    """Leaving V and J unconstrained is a different quantity, not an approximation."""
    seq = ["CASSLTGDYEQYF"]
    conditioned = pgen.log10_pgen(seq, ["TCRBV05-05"], ["TCRBJ02-05"])[0]
    marginal = pgen.log10_pgen(seq)[0]
    assert marginal > conditioned + 0.5


def test_cached_pgen_round_trips_and_reuses(tmp_path):
    df = pd.DataFrame({"cdr3": ["CASSLTGDYEQYF", "CASSSPGQGQETQYF"],
                       "v_gene": ["TCRBV05-05", "TCRBV05-05"],
                       "j_gene": ["TCRBJ02-05", "TCRBJ02-05"]})
    store = tmp_path / "cache.parquet"
    first = pgen.cached_pgen(df, store=store)
    assert store.exists() and first.notna().all()
    assert first.index.equals(df.index)
    second = pgen.cached_pgen(df, store=store)          # served from cache
    assert np.allclose(first.to_numpy(), second.to_numpy())
    assert len(pd.read_parquet(store)) == 2             # no duplicate rows


def test_cached_pgen_extends_an_existing_store(tmp_path):
    store = tmp_path / "cache.parquet"
    base = pd.DataFrame({"cdr3": ["CASSLTGDYEQYF"], "v_gene": ["TCRBV05-05"],
                         "j_gene": ["TCRBJ02-05"]})
    pgen.cached_pgen(base, store=store)
    more = pd.DataFrame({"cdr3": ["CASSLTGDYEQYF", "CASSLGQAYEQYF"],
                         "v_gene": ["TCRBV05-05", "TCRBV05-05"],
                         "j_gene": ["TCRBJ02-05", "TCRBJ02-05"]})
    out = pgen.cached_pgen(more, store=store)
    assert out.notna().all()
    assert len(pd.read_parquet(store)) == 2


def test_ambiguous_call_is_averaged_not_summed():
    """A vague call must not score higher just for being vague.

    OLGA's usage mask returns the SUM over candidates; we want the mean, so an ambiguous
    call sits between its candidates rather than above both.
    """
    seq, j = ["CASSLTGDYEQYF"], ["TCRBJ02-05"]
    one = pgen.log10_pgen(seq, ["TCRBV06-02"], j)[0]
    two = pgen.log10_pgen(seq, ["TCRBV06-03"], j)[0]
    both = pgen.log10_pgen(seq, ["TCRBV06-02/06-03"], j)[0]
    assert min(one, two) <= both <= max(one, two)
    expected = np.log10((10 ** one + 10 ** two) / 2)
    assert both == pytest.approx(expected, abs=1e-9)


def test_family_level_call_is_averaged_over_the_family():
    seq, j = ["CASSLTGDYEQYF"], ["TCRBJ02-05"]
    model, model_v, _ = pgen._model()
    n = len(pgen.usage_mask("TCRBV06-X", model_v))
    assert n > 2
    summed = np.log10(model.compute_aa_CDR3_pgen("CASSLTGDYEQYF",
                                                 pgen.usage_mask("TCRBV06-X", model_v),
                                                 ["TRBJ2-5"]))
    averaged = pgen.log10_pgen(seq, ["TCRBV06-X"], j)[0]
    assert averaged == pytest.approx(summed - np.log10(n), abs=1e-9)


# --- OLGA's numba kernels ------------------------------------------------------------------
# The risk these guard is a SILENT fall back to the pure-Python path: same answers, ~29x
# slower, and nothing in a result would look wrong. See incrops work_log 20261209.

def test_numba_kernels_are_enabled_by_default():
    """The cached model must come back already patched, or every caller silently pays 29x."""
    pytest.importorskip("numba", reason="the numba path needs numba")
    model, _, _ = pgen._model()
    # FastPgen replaces the bound method with a closure over its own instance
    assert model.compute_CDR3_pgen.__func__.__name__ == "_proxy", (
        "olga.performance.FastPgen is not patched onto the cached model: pGen has fallen back "
        "to OLGA's pure-Python kernels")


def test_numba_can_be_switched_off_for_debugging(monkeypatch):
    from olga import generation_probability, load_model

    pytest.importorskip("numba", reason="the numba path needs numba")
    monkeypatch.setenv(pgen.NO_NUMBA_ENV_VAR, "1")
    directory = Path(load_model.__file__).parent / "default_models" / "human_T_beta"
    genomic = load_model.GenomicDataVDJ()
    genomic.load_igor_genomic_data(str(directory / "model_params.txt"),
                                   str(directory / "V_gene_CDR3_anchors.csv"),
                                   str(directory / "J_gene_CDR3_anchors.csv"))
    generative = load_model.GenerativeModelVDJ()
    generative.load_and_process_igor_model(str(directory / "model_marginals.txt"))
    plain = generation_probability.GenerationProbabilityVDJ(generative, genomic)
    assert pgen._enable_numba(plain) is False
    assert plain.compute_CDR3_pgen.__func__.__name__ != "_proxy"


def test_numba_and_pure_python_agree_exactly():
    """Exactness is the whole reason the fast path is on by default, so pin it."""
    pytest.importorskip("numba", reason="the numba path needs numba")
    from olga import generation_probability, load_model

    seqs = ["CASSIRSSYEQYF", "CASSLTGDYEQYF", "CASSQDRGWQETQYF", "CAWSVAPDRGGYTF"]
    v, j = ["TCRBV19-01"] * 4, ["TCRBJ02-07"] * 4
    fast = pgen.log10_pgen(seqs, v, j)

    # a second, deliberately unpatched model to compare against
    directory = Path(load_model.__file__).parent / "default_models" / "human_T_beta"
    genomic = load_model.GenomicDataVDJ()
    genomic.load_igor_genomic_data(str(directory / "model_params.txt"),
                                   str(directory / "V_gene_CDR3_anchors.csv"),
                                   str(directory / "J_gene_CDR3_anchors.csv"))
    generative = load_model.GenerativeModelVDJ()
    generative.load_and_process_igor_model(str(directory / "model_marginals.txt"))
    plain = generation_probability.GenerationProbabilityVDJ(generative, genomic)
    _, model_v, model_j = pgen._model()
    slow = np.array([
        np.log10(plain.compute_aa_CDR3_pgen(s, pgen.usage_mask(vv, model_v),
                                            pgen.usage_mask(jj, model_j)))
        for s, vv, jj in zip(seqs, v, j)])
    assert np.abs(fast - slow).max() < 1e-12
