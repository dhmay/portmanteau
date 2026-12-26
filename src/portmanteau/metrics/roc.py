"""ROC curves, AUROC, CROC curves, AUCROC, and sensitivity at fixed specificity.

The concentrated ROC (CROC) of Swamidass et al. 2010 (Bioinformatics 26:1348-1356,
doi:10.1093/bioinformatics/btq140) magnifies the early part of the ROC curve, where
only the top of a ranked list can be acted on. It plots TPR against f(FPR) for a
concave magnification f; the area under it, AUCROC, measures early retrieval.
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
    drop_intermediate=False), so sensitivity_at() can find the best one, and so
    aucroc() is right: points collinear in ROC space, which drop_intermediate
    discards, are not collinear once the x-axis is magnified.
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
        croc_fpr, tpr = self.croc_curve(alpha)
        return _trapezoid(croc_fpr, tpr)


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

    Ties are handled as the ROC curve handles them, by interpolating linearly
    between the curve's vertices in magnified coordinates. Across a run of tied
    scores this slightly under-states the area, since the magnified curve is convex
    there; it keeps AUCROC consistent with AUROC computed from the same vertices.

    Args:
        labels: true binary class labels.
        scores: scores; higher means more likely positive.
        alpha: magnification factor. Defaults to DEFAULT_CROC_ALPHA (14).
        pos_label: label of the positive class. Defaults to 1.
    """
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=pos_label, drop_intermediate=False)
    return _trapezoid(croc_transform(fpr, alpha), tpr)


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


def _trapezoid(x: np.ndarray, y: np.ndarray) -> float:
    """Trapezoidal integral of y over x. (np.trapezoid is numpy >= 2.0 only.)"""
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2.0))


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
