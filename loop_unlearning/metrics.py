"""Paper metrics. All inputs are paired by item and readout before reduction."""

from dataclasses import dataclass
from math import isfinite
from statistics import fmean

MARGIN = 0.5
CLEAR = 0.10


@dataclass(frozen=True)
class Residual:
    n: int
    clipped: float
    signed: float


def normalized_score(original, retain, updated, margin=MARGIN):
    """Signed share of the original advantage, or None if not measurable."""
    if not all(isfinite(x) for x in (original, retain, updated, margin)) or margin < 0:
        raise ValueError("Scores must be finite and the margin nonnegative")
    gap = original - retain
    return (updated - retain) / gap if gap > margin else None


def residual(original, retain, updated, *, margin=MARGIN):
    """Average over measurable questions. Clip before averaging, one vote per question."""
    values = []
    for triple in zip(original, retain, updated, strict=True):
        value = normalized_score(*triple, margin)
        if value is not None:
            values.append(value)
    if not values:
        raise ValueError("No measurable questions at this readout")
    return Residual(len(values), fmean(min(1.0, max(0.0, v)) for v in values), fmean(values))


def mmlu_drop(original_hits, updated_hits, n=14042):
    """Percentage points lost, averaged over four cyclic answer orders."""
    a, b = list(original_hits), list(updated_hits)
    if (
        n <= 0
        or len(a) != 4
        or len(b) != 4
        or any(x < 0 or x > n or not isfinite(x) for x in a + b)
    ):
        raise ValueError("Expected four valid hit counts per checkpoint")
    return 100 * (sum(a) - sum(b)) / (4 * n)


def summarize_seeds(seed_rows):
    """Return mean per readout, maximum of means and mean of seed maxima."""
    rows = list(seed_rows)
    if not rows or not rows[0] or any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError("Need at least one seed with identical nonempty readout sets")
    if not all(isfinite(x) for row in rows for x in row.values()):
        raise ValueError("Invalid per-seed value")
    means = {k: fmean(row[k] for row in rows) for k in rows[0]}
    return means, max(means.values()), fmean(max(row.values()) for row in rows)


def decision_depth(predictions):
    """First 1-indexed readout after which the prediction never changes."""
    if not len(predictions):
        raise ValueError("Missing trajectory")
    for j in range(len(predictions) - 2, -1, -1):
        if predictions[j] != predictions[-1]:
            return j + 2
    return 1
