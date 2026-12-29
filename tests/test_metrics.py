import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from portmanteau.metrics.roc import (  # noqa: E402
    DEFAULT_CROC_ALPHA,
    _aucroc_from_curve,
    aucroc,
    calc_aucroc,
    calc_auroc,
    compute_roc,
    croc_transform,
    labeled_rows,
    random_aucroc,
    sensitivity_at_specificity,
)


def brute_force_sensitivity(labels, scores, specificity):
    """Highest sensitivity over every threshold meeting the specificity."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    neg, pos = labels == 0, labels == 1
    return max(
        (scores >= t)[pos].mean()
        for t in np.unique(np.r_[scores, np.inf])
        if (scores < t)[neg].mean() >= specificity - 1e-12
    )


@pytest.fixture
def predictions():
    rng = np.random.default_rng(0)
    pdf = pd.DataFrame({"label": rng.integers(0, 2, 200).astype(float), "score": rng.normal(size=200)})
    pdf.loc[pdf.label == 1, "score"] += 1
    pdf.loc[::17, "label"] = np.nan
    return pdf


def test_compute_roc(predictions):
    labeled = predictions.dropna()
    roc = compute_roc(predictions, "score")
    assert roc.auroc == pytest.approx(roc_auc_score(labeled.label, labeled.score))
    assert (roc.n_pos, roc.n_neg) == ((labeled.label == 1).sum(), (labeled.label == 0).sum())
    assert len(roc.fpr) == len(roc.tpr) == len(roc.thresholds)
    assert calc_auroc(predictions, "score") == roc.auroc


def test_pos_label_with_string_labels(predictions):
    labeled = predictions.dropna()
    strs = labeled.assign(label=labeled.label.map({0.0: "control", 1.0: "case"}))
    assert calc_auroc(strs, "score", pos_label="case") == pytest.approx(calc_auroc(labeled, "score"))
    assert calc_auroc(strs, "score", pos_label="control") == pytest.approx(1 - calc_auroc(labeled, "score"))


def test_bool_labels(predictions):
    labeled = predictions.dropna()
    bools = labeled.assign(label=labeled.label == 1)
    assert calc_auroc(bools, "score", pos_label=True) == pytest.approx(calc_auroc(labeled, "score"))


def test_labeled_rows_validation(predictions):
    assert len(labeled_rows(predictions, "score")) == predictions.label.notnull().sum()
    with pytest.raises(ValueError, match="null scores"):
        labeled_rows(predictions.assign(score=np.nan), "score")
    with pytest.raises(ValueError, match="two classes"):
        labeled_rows(predictions, "score", pos_label="case")
    with pytest.raises(ValueError, match="two classes"):
        labeled_rows(predictions.assign(label=predictions.label.fillna(2)), "score")
    with pytest.raises(ValueError, match="two classes"):
        labeled_rows(predictions[predictions.label == 1], "score")
    # null score in an unlabeled row is fine
    unlabeled_null = predictions.copy()
    unlabeled_null.loc[predictions.label.isnull(), "score"] = np.nan
    labeled_rows(unlabeled_null, "score")


def test_sensitivity_at_exact_specificity():
    # 1 false positive out of 10 negatives is exactly specificity 0.9, despite 1 - 0.9 < 0.1
    labels = [0] * 10 + [1] * 10
    scores = [0] * 9 + [5] + [4] * 5 + [6] * 5
    assert sensitivity_at_specificity(labels, scores, 0.9) == 1.0


def test_sensitivity_at_specificity_uses_collinear_points():
    # (fpr 1/3, tpr 0.6) lies on the line between its neighbors, so roc_curve drops it by default
    labels = np.array([0] * 6 + [1] * 5)
    scores = np.array([0, 0, 2, 3, 4, 6, 1, 3, 4, 5, 6])
    assert 1 / 3 not in roc_curve(labels, scores)[0]
    assert sensitivity_at_specificity(labels, scores, 2 / 3) == pytest.approx(0.6)


def test_sensitivity_at_specificity_matches_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(300):
        n = rng.integers(5, 40)
        labels = rng.integers(0, 2, n)
        labels[:2] = [0, 1]
        scores = rng.integers(0, 8, n).astype(float) if rng.random() < 0.5 else rng.normal(size=n)
        for spec in (0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0):
            assert sensitivity_at_specificity(labels, scores, spec) == brute_force_sensitivity(labels, scores, spec)


def test_sensitivities_at_matches_function(predictions):
    labeled = predictions.dropna()
    roc = compute_roc(predictions, "score")
    sens = roc.sensitivities_at()
    assert list(sens) == [0.9, 0.95, 0.99]
    for spec, value in sens.items():
        assert value == sensitivity_at_specificity(labeled.label, labeled.score, spec)


def test_specificity_out_of_range():
    with pytest.raises(ValueError):
        sensitivity_at_specificity([0, 1], [0, 1], 1.5)


def brute_force_aucroc(labels, scores, alpha=DEFAULT_CROC_ALPHA):
    """AUCROC as the mean over positives of 1 - f(FPR at that positive's rank).

    This is the characterisation on p.1351 of Swamidass et al. 2010, derived from the
    ranks rather than by integrating a curve. Valid only for untied scores.
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    assert len(np.unique(scores)) == len(scores), "untied scores only"
    n_neg = (labels == 0).sum()
    # FPR of each positive: fraction of negatives scoring strictly higher than it
    fprs = [(scores[labels == 0] > s).sum() / n_neg for s in scores[labels == 1]]
    return np.mean([1 - croc_transform(fpr, alpha) for fpr in fprs])


def test_croc_transform_endpoints_and_shape():
    assert croc_transform(0.0) == 0.0
    assert croc_transform(1.0) == pytest.approx(1.0)
    x = np.linspace(0, 1, 101)
    fx = croc_transform(x)
    assert np.all(np.diff(fx) > 0)  # increasing
    assert np.all(np.diff(fx, 2) < 0)  # concave: magnifies small x
    # alpha=14 sends FPR 0.05 to the middle of the axis (Swamidass et al. 2010, Fig. 2c)
    assert croc_transform(0.05, 14) == pytest.approx(0.5, abs=0.01)
    assert croc_transform(0.1, 7) == pytest.approx(0.5, abs=0.01)


def test_croc_transform_approaches_identity_as_alpha_falls():
    x = np.linspace(0, 1, 11)
    assert croc_transform(x, 1e-9) == pytest.approx(x)


def test_croc_transform_validation():
    for bad_alpha in (0, -1, -0.5):
        with pytest.raises(ValueError, match="alpha"):
            croc_transform(0.5, bad_alpha)
        with pytest.raises(ValueError, match="alpha"):
            random_aucroc(bad_alpha)
    for bad_x in (-0.01, 1.01, np.nan):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            croc_transform(bad_x)


def test_random_aucroc_matches_paper():
    # RANDOM row of Table 1, Swamidass et al. 2010
    assert random_aucroc(7) == pytest.approx(0.142, abs=0.0005)
    assert random_aucroc(14) == pytest.approx(0.071, abs=0.0005)
    assert random_aucroc(80) == pytest.approx(0.013, abs=0.0005)
    assert random_aucroc() == random_aucroc(DEFAULT_CROC_ALPHA)


def test_aucroc_of_random_scores_converges_to_baseline():
    """Prediction: scores independent of labels give AUCROC ~= random_aucroc(alpha),
    which is ~0.071 at alpha=14 -- nowhere near the 0.5 that AUROC would give."""
    rng = np.random.default_rng(7)
    labels, scores = rng.integers(0, 2, 100_000), rng.normal(size=100_000)
    assert roc_auc_score(labels, scores) == pytest.approx(0.5, abs=0.01)
    for alpha in (7, 14, 80):
        assert aucroc(labels, scores, alpha=alpha) == pytest.approx(
            random_aucroc(alpha), abs=0.005
        )


def test_aucroc_perfect_and_inverted():
    assert aucroc([0, 0, 1, 1], [0.0, 1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert aucroc([1, 1, 0, 0], [0.0, 1.0, 2.0, 3.0]) == pytest.approx(0.0)


def test_aucroc_equals_mean_transformed_fpr():
    """Against the paper's rank-based derivation, which is independent of our integral."""
    rng = np.random.default_rng(2)
    for _ in range(200):
        n = rng.integers(6, 40)
        labels = rng.integers(0, 2, n)
        labels[:2] = [0, 1]
        scores = rng.normal(size=n)  # continuous, so untied
        for alpha in (1.0, 7.0, 14.0):
            assert aucroc(labels, scores, alpha=alpha) == pytest.approx(
                brute_force_aucroc(labels, scores, alpha)
            )


def test_aucroc_approaches_auroc_as_alpha_falls(predictions):
    labeled = predictions.dropna()
    auroc = calc_auroc(predictions, "score")
    assert calc_aucroc(predictions, "score", alpha=1e-7) == pytest.approx(auroc, abs=1e-6)
    # and at the default it is far lower, because the baseline is far lower
    assert calc_aucroc(predictions, "score") < auroc
    assert calc_aucroc(predictions, "score") > random_aucroc()
    assert len(labeled) == predictions.label.notnull().sum()


def test_aucroc_discriminates_early_retrieval_at_equal_auroc():
    """The reason CROC exists: two rankings, same AUROC, very different early retrieval.

    10 positives among 90 negatives. 'split' puts 5 positives at the very top and 5 at
    the very bottom; 'middle' puts all 10 in the middle. These are Truchon and Bayly's
    cases 1 and 3, cited in the paper's introduction: both have AUROC 0.5, but only
    the first retrieves anything early.
    """
    descending = lambda labels: np.arange(len(labels))[::-1].astype(float)  # noqa: E731
    split_labels = np.array([1] * 5 + [0] * 90 + [1] * 5)
    middle_labels = np.array([0] * 45 + [1] * 10 + [0] * 45)

    split, middle = descending(split_labels), descending(middle_labels)
    assert roc_auc_score(split_labels, split) == pytest.approx(0.5)
    assert roc_auc_score(middle_labels, middle) == pytest.approx(0.5)

    split_aucroc = aucroc(split_labels, split)
    middle_aucroc = aucroc(middle_labels, middle)
    assert split_aucroc > middle_aucroc + 0.3
    # ... and only the middle one is indistinguishable from random
    assert middle_aucroc < random_aucroc() * 1.5
    assert split_aucroc > random_aucroc() * 5


def test_aucroc_entry_points_agree(predictions):
    labeled = predictions.dropna()
    roc = compute_roc(predictions, "score")
    for alpha in (3.0, DEFAULT_CROC_ALPHA):
        expected = aucroc(labeled.label, labeled.score, alpha=alpha)
        assert roc.aucroc(alpha) == pytest.approx(expected)
        assert calc_aucroc(predictions, "score", alpha=alpha) == pytest.approx(expected)
    assert roc.aucroc() == pytest.approx(roc.aucroc(DEFAULT_CROC_ALPHA))


def test_aucroc_pos_label(predictions):
    labeled = predictions.dropna()
    strs = labeled.assign(label=labeled.label.map({0.0: "control", 1.0: "case"}))
    assert calc_aucroc(strs, "score", pos_label="case") == pytest.approx(
        calc_aucroc(labeled, "score")
    )
    assert calc_aucroc(strs, "score", pos_label="control") < calc_aucroc(
        strs, "score", pos_label="case"
    )


def test_aucroc_invariant_to_collinear_points():
    """Exact integration makes AUCROC independent of whether collinear ROC vertices are
    kept, because the exact area of a straight segment is the sum over any subdivision
    of it. REVERSED 20261228: while AUCROC was trapezoided in magnified coordinates the
    opposite held -- collinear points were not collinear once magnified, so dropping
    them changed the answer, and this test asserted that it did.

    compute_roc still keeps them, for sensitivity_at(); see test_sensitivity_at_
    specificity_uses_collinear_points, which is where that requirement now lives alone.
    """
    labels = np.array([0] * 6 + [1] * 5)
    scores = np.array([0, 0, 2, 3, 4, 6, 1, 3, 4, 5, 6], dtype=float)
    roc = compute_roc(pd.DataFrame({"label": labels, "score": scores}), "score")

    thin_fpr, thin_tpr, _ = roc_curve(labels, scores, drop_intermediate=True)
    assert len(thin_fpr) < len(roc.fpr)
    assert roc.aucroc() == pytest.approx(
        _aucroc_from_curve(thin_fpr, thin_tpr, DEFAULT_CROC_ALPHA), abs=1e-12
    )

    # And the trapezoid this replaced is NOT the same number, on this very curve.
    trapezoided = float(
        np.sum(np.diff(croc_transform(roc.fpr)) * (roc.tpr[:-1] + roc.tpr[1:]) / 2)
    )
    assert trapezoided > roc.aucroc() + 0.01


def test_aucroc_of_all_tied_scores_is_exactly_chance():
    """Prediction, written before running: one score for everybody is one diagonal ROC
    segment from (0,0) to (1,1) -- a ranking with no information -- so its AUCROC must
    be random_aucroc(alpha) to float error, at every alpha. The trapezoid this replaced
    returned 0.5 regardless of alpha, which is AUROC's baseline, not this metric's.
    """
    labels = np.array([0, 1] * 50)
    scores = np.zeros(100)
    for alpha in (1.0, 7.0, DEFAULT_CROC_ALPHA, 80.0):
        assert aucroc(labels, scores, alpha=alpha) == pytest.approx(
            random_aucroc(alpha), abs=1e-12
        )


def test_aucroc_of_a_tie_block_does_not_track_how_many_scores_are_untied():
    """The defect this integrator was written to fix: with a chance ranking and most
    scores tied at zero -- the shape of a sparse count feature -- the trapezoid returned
    a value set by the number of UNTIED scores and nothing else, reaching 5.4x chance at
    11 untied of 639. Prediction: exact integration sits at random_aucroc(14) at every
    untied count, and the trapezoid does not.
    """
    rng = np.random.default_rng(20261228)
    n, n_pos = 639, 289
    labels = np.zeros(n, dtype=int)
    labels[:n_pos] = 1
    rng.shuffle(labels)

    exact, trapezoided = [], []
    for n_untied in (11, 43, 100, 353):
        scores = np.zeros(n)
        idx = rng.choice(n, size=n_untied, replace=False)
        scores[idx] = rng.uniform(1.0, 2.0, size=n_untied)
        exact.append(aucroc(labels, scores))
        fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
        trapezoided.append(
            float(np.sum(np.diff(croc_transform(fpr)) * (tpr[:-1] + tpr[1:]) / 2))
        )

    chance = random_aucroc(DEFAULT_CROC_ALPHA)
    assert max(exact) - min(exact) < 0.03
    assert all(abs(a - chance) < 0.03 for a in exact)
    # The trapezoid inflates, monotonically in how much tie mass there is, and badly.
    assert trapezoided[0] > 5 * chance
    assert all(t >= e - 1e-12 for t, e in zip(trapezoided, exact))
    assert max(trapezoided) - min(trapezoided) > 0.3


def test_aucroc_tie_chord_never_understates():
    """The sign, pinned: f is concave, so a straight ROC segment is CONVEX once the
    x-axis is magnified, so the trapezoid's chord lies above it. Over random tie
    structures the trapezoid is therefore never below the exact area.
    """
    rng = np.random.default_rng(11)
    for _ in range(200):
        n = int(rng.integers(10, 60))
        labels = rng.integers(0, 2, n)
        labels[:2] = [0, 1]
        scores = rng.integers(0, 4, n).astype(float)  # heavily tied by construction
        fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
        trapezoided = float(
            np.sum(np.diff(croc_transform(fpr)) * (tpr[:-1] + tpr[1:]) / 2)
        )
        assert trapezoided >= aucroc(labels, scores) - 1e-12


def test_croc_curve_shape(predictions):
    roc = compute_roc(predictions, "score")
    croc_fpr, tpr = roc.croc_curve()
    assert len(croc_fpr) == len(tpr) == len(roc.fpr)
    assert croc_fpr[0] == 0.0
    assert croc_fpr[-1] == pytest.approx(1.0)
    assert tpr is roc.tpr
