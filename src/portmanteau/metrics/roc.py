"""ROC curves, AUROC, CROC curves, AUCROC, and sensitivity at fixed specificity.

The concentrated ROC (CROC) of Swamidass et al. 2010 (Bioinformatics 26:1348-1356,
doi:10.1093/bioinformatics/btq140) magnifies the early part of the ROC curve, where
only the top of a ranked list can be acted on. It plots TPR against f(FPR) for a
concave magnification f; the area under it, AUCROC, measures early retrieval.

AUCROC is integrated EXACTLY, segment by segment in closed form, not by trapezoiding
the magnified vertices. The two differ only where the ROC curve has a diagonal
segment -- that is, only over a run of tied scores -- and there the difference can be
large: trapezoiding over-states a tie run, by up to 5.6x of the whole metric on a
measurand that is ~90% ties. See _aucroc_from_curve().
"""

import logging
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

DEFAULT_SPECIFICITIES = (0.9, 0.95, 0.99)

# Global magnification factor for the CROC transform. 14 is the middle of the three
# values used by Swamidass et al. 2010; it sends FPR 0.05 to the middle of the x-axis,
# so it concentrates the curve on roughly the first 5% of false positives.
DEFAULT_CROC_ALPHA = 14.0

# An FPR within this of the target counts as meeting it, so that float error in
# 1 - specificity (1 - 0.9 == 0.09999999999999998) doesn't exclude a threshold that
# meets the target exactly (e.g. 1 false positive out of 10 negatives).
_FPR_TOLERANCE = 1e-12

logger = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class RocResult:
    """ROC curve and summary statistics for one score column.

    fpr, tpr and thresholds include every distinct threshold (roc_curve with
    drop_intermediate=False), so sensitivity_at() can find the best one.

    aucroc() does not need them: it integrates each segment exactly, and the exact
    integral of a straight ROC segment equals the sum over any subdivision of it, so
    AUCROC is unchanged by whether collinear intermediate points are kept. That was
    NOT true of the trapezoid this replaced, for which they mattered.
    """

    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray
    auroc: float
    n_pos: int
    n_neg: int

    def sensitivity_at(self, specificity: float) -> float:
        """Highest sensitivity at any threshold whose specificity is at least `specificity`."""
        return _sensitivity_at(self.fpr, self.tpr, specificity)

    def sensitivities_at(
        self, specificities: Iterable[float] = DEFAULT_SPECIFICITIES
    ) -> dict[float, float]:
        """sensitivity_at() for each specificity, keyed by specificity."""
        return {spec: self.sensitivity_at(spec) for spec in specificities}

    def croc_curve(self, alpha: float = DEFAULT_CROC_ALPHA) -> tuple[np.ndarray, np.ndarray]:
        """The CROC curve: (magnified FPR, TPR). See croc_transform() for alpha."""
        return croc_transform(self.fpr, alpha), self.tpr

    def aucroc(self, alpha: float = DEFAULT_CROC_ALPHA) -> float:
        """Area under the CROC curve. See aucroc() for alpha and interpretation."""
        if not alpha > 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        return _aucroc_from_curve(self.fpr, self.tpr, alpha)


def labeled_rows(
    pdf: pd.DataFrame, score_col: str, *, label_col: str = "label", pos_label: Any = 1
) -> pd.DataFrame:
    """Rows of pdf that have a label, after checking that they're usable for ROC analysis.

    Raises:
        ValueError: if any labeled row has a null score, or the labels aren't exactly two
            classes, one of them pos_label.
    """
    pdf = pdf[pdf[label_col].notnull()]
    if pdf[score_col].isnull().any():
        raise ValueError(
            f"'{score_col}' has null scores in labeled rows; drop or fill them first"
        )
    classes = set(pdf[label_col].unique())
    if len(classes) != 2 or pos_label not in classes:
        raise ValueError(
            f"'{label_col}' must have exactly two classes, one of them "
            f"pos_label={pos_label!r}; found {sorted(classes, key=str)}"
        )
    return pdf


def compute_roc(
    pdf: pd.DataFrame, score_col: str, *, label_col: str = "label", pos_label: Any = 1
) -> RocResult:
    """Compute the ROC curve and AUROC for a score column. Rows with null labels are dropped.

    Args:
        pdf: DataFrame with scores and true class labels.
        score_col: column of scores; higher means more likely positive.
        label_col: column of true binary class labels. Defaults to "label".
        pos_label: value of label_col for the positive class. Defaults to 1.

    Returns:
        RocResult
    """
    pdf = labeled_rows(pdf, score_col, label_col=label_col, pos_label=pos_label)
    y_true = (pdf[label_col] == pos_label).to_numpy()
    scores = pdf[score_col].to_numpy()
    fpr, tpr, thresholds = roc_curve(y_true, scores, drop_intermediate=False)
    result = RocResult(
        fpr=fpr,
        tpr=tpr,
        thresholds=thresholds,
        auroc=float(roc_auc_score(y_true, scores)),
        n_pos=int(y_true.sum()),
        n_neg=int((~y_true).sum()),
    )
    logger.debug(
        "ROC for %s: n_pos=%d, n_neg=%d, AUROC=%.4f",
        score_col, result.n_pos, result.n_neg, result.auroc,
    )
    return result


def calc_auroc(
    pdf: pd.DataFrame, score_col: str, *, label_col: str = "label", pos_label: Any = 1
) -> float:
    """AUROC for a score column. Rows with null labels are dropped."""
    return compute_roc(pdf, score_col, label_col=label_col, pos_label=pos_label).auroc


def croc_transform(
    x: Any, alpha: float = DEFAULT_CROC_ALPHA
) -> np.ndarray:
    """The exponential magnification f(x) = (1 - exp(-alpha*x)) / (1 - exp(-alpha)).

    This is equation 1 of Swamidass et al. 2010. f is concave and maps [0, 1] onto
    [0, 1], so it stretches small x and compresses large x: applied to FPR, it
    magnifies the early part of the ROC curve.

    Args:
        x: value(s) in [0, 1], typically false positive rates.
        alpha: global magnification factor, > 0. Larger magnifies a smaller early
            region: f sends FPR 0.1, 0.05 and 0.0086 to 0.5 at alpha 7, 14 and 80.
            Defaults to DEFAULT_CROC_ALPHA (14).

    Returns:
        f(x), as an array of the same shape.

    Raises:
        ValueError: if alpha <= 0, or any x is outside [0, 1].
    """
    if not alpha > 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    x = np.asarray(x, dtype=float)
    if np.any((x < 0) | (x > 1)) or np.any(np.isnan(x)):
        raise ValueError("croc_transform needs x in [0, 1]")
    return (1.0 - np.exp(-alpha * x)) / (1.0 - np.exp(-alpha))


def random_aucroc(alpha: float = DEFAULT_CROC_ALPHA) -> float:
    """AUCROC of a random classifier: the baseline AUCROC should be compared against.

    Unlike AUROC, this is not 0.5 and falls as alpha rises: it is 0.142 at alpha 7,
    0.071 at 14 and 0.013 at 80 (equation 6 of Swamidass et al. 2010). An AUCROC of
    0.5 at alpha=14 is therefore a strong result, not a worthless one.
    """
    if not alpha > 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    return float(1.0 / alpha - np.exp(-alpha) / (1.0 - np.exp(-alpha)))


def aucroc(
    labels: Iterable[Any],
    scores: Iterable[float],
    *,
    alpha: float = DEFAULT_CROC_ALPHA,
    pos_label: Any = 1,
) -> float:
    """Area under the concentrated ROC (CROC) curve: an early-retrieval metric.

    The CROC curve plots TPR against croc_transform(FPR, alpha), magnifying the
    low-FPR end of the ROC where a ranked list is actually acted on. Two rankings
    with the same AUROC can have very different AUCROC.

    AUCROC is only meaningful alongside its alpha, and against the right baseline:
    a random classifier scores random_aucroc(alpha), not 0.5. As alpha -> 0 the
    transform becomes the identity and AUCROC -> AUROC.

    The area is integrated exactly, segment by segment in closed form; see
    _aucroc_from_curve(). A run of tied scores is a single diagonal segment of the
    ROC curve, and its exact area is what you get.

    Args:
        labels: true binary class labels.
        scores: scores; higher means more likely positive.
        alpha: magnification factor. Defaults to DEFAULT_CROC_ALPHA (14).
        pos_label: label of the positive class. Defaults to 1.
    """
    if not alpha > 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=pos_label, drop_intermediate=False)
    return _aucroc_from_curve(fpr, tpr, alpha)


def calc_aucroc(
    pdf: pd.DataFrame,
    score_col: str,
    *,
    label_col: str = "label",
    pos_label: Any = 1,
    alpha: float = DEFAULT_CROC_ALPHA,
) -> float:
    """AUCROC for a score column. Rows with null labels are dropped. See aucroc()."""
    return compute_roc(pdf, score_col, label_col=label_col, pos_label=pos_label).aucroc(alpha)


def _aucroc_from_curve(fpr: np.ndarray, tpr: np.ndarray, alpha: float) -> float:
    """Exact area under the CROC curve of an ROC polyline given by its vertices.

    The ROC curve between consecutive vertices is a straight line, so under the
    magnification f(x) = (1 - exp(-a x)) / (1 - exp(-a)) each segment integrates in
    closed form. On (x1, y1) -> (x2, y2) with slope m = (y2 - y1) / (x2 - x1),

        int y df = 1/(1 - exp(-a)) * [exp(-a x1)(y1 + m/a) - exp(-a x2)(y2 + m/a)]

    Vertical segments span no area and are dropped, which also keeps m finite.

    Why not trapezoid the magnified vertices, as this package did before 20261228:
    f is concave, so its inverse is convex, so a straight ROC segment is a CONVEX
    curve once the x-axis is magnified. The trapezoid's chord therefore lies ABOVE
    it and over-states the area. The curve is only straight in magnified coordinates
    where it is horizontal or vertical in ROC space, which is to say wherever scores
    are untied -- so with distinct scores the two agree to float error, and they
    diverge exactly in proportion to how much tie mass there is, and how much of the
    magnified x-axis that tie mass is stretched across. On 639 donors with ~90% of
    scores tied at zero, a chance ranking trapezoided to 0.4203 where the exact area
    is 0.0775 and random_aucroc(14) is 0.0714: 5.4x, and a pure artefact of the
    number of untied scores.

    Args:
        fpr: ROC false positive rates, non-decreasing.
        tpr: ROC true positive rates, the same length.
        alpha: magnification factor, > 0. Validated by the callers.

    Returns:
        The area under the CROC curve, in [0, 1].
    """
    fpr, tpr = np.asarray(fpr, dtype=float), np.asarray(tpr, dtype=float)
    if fpr.shape != tpr.shape:
        raise ValueError(f"fpr {fpr.shape} and tpr {tpr.shape} differ in length")
    x1, x2, y1, y2 = fpr[:-1], fpr[1:], tpr[:-1], tpr[1:]
    dx = x2 - x1
    live = dx > 0
    m = np.zeros_like(dx)
    m[live] = (y2[live] - y1[live]) / dx[live]
    terms = np.exp(-alpha * x1) * (y1 + m / alpha) - np.exp(-alpha * x2) * (y2 + m / alpha)
    return float(terms[live].sum() / (1.0 - np.exp(-alpha)))


def sensitivity_at_specificity(
    labels: Iterable[Any], scores: Iterable[float], specificity: float, *, pos_label: Any = 1
) -> float:
    """Highest sensitivity at any threshold whose specificity is at least `specificity`.

    Args:
        labels: true binary class labels.
        scores: scores; higher means more likely positive.
        specificity: required specificity, in [0, 1].
        pos_label: label of the positive class. Defaults to 1.
    """
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=pos_label, drop_intermediate=False)
    return _sensitivity_at(fpr, tpr, specificity)


def _sensitivity_at(fpr: np.ndarray, tpr: np.ndarray, specificity: float) -> float:
    if not 0 <= specificity <= 1:
        raise ValueError(f"specificity must be in [0, 1], got {specificity}")
    # fpr and tpr are non-decreasing, so the last point with fpr <= target has the highest tpr.
    # fpr[0] is always 0, so there's always such a point.
    idx = bisect_right(fpr, 1.0 - specificity + _FPR_TOLERANCE) - 1
    return float(tpr[idx])
