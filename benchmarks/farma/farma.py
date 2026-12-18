"""FARMA point estimates. Standalone candidate for a CausalML contribution.

Implements Algorithms 1 and 2 of Yadav, Bo, Ghassami and Mukherjee (2026),
https://arxiv.org/abs/2611.03167. No external training data or weights.
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class MediationEffects:
    """Estimated counterfactual means and their three population contrasts."""

    theta00: float
    theta10: float
    theta11: float

    @property
    def nde(self):
        """Natural direct effect, mediator held at its control value."""
        return self.theta10 - self.theta00

    @property
    def nie(self):
        """Joint natural indirect effect, treatment held at one."""
        return self.theta11 - self.theta10

    @property
    def te(self):
        """Total effect."""
        return self.theta11 - self.theta00


def _array(value, name, ndim):
    arr = np.asarray(value)
    if arr.ndim != ndim or arr.size == 0 or arr.dtype.kind not in "buif":
        raise ValueError(f"{name} must be a nonempty {ndim}D real numeric array.")
    arr = arr.astype(np.float64, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _project(panel, train, evaluate, rank, name):
    # Right singular vectors give the covariance eigenvectors without
    # forming a potentially enormous feature-by-feature covariance matrix.
    data = panel[train]
    data -= data.mean(axis=0)
    _, s, vt = np.linalg.svd(data, full_matrices=False)
    tol = np.finfo(float).eps * max(data.shape) * s[0]
    if rank > np.count_nonzero(s > tol):
        raise ValueError(f"Requested {name} rank exceeds the training-fold rank.")
    # Algorithm 1 projects the original rows. Only the training covariance
    # calculation above is centered. Foldwise recentering changes intercepts.
    return (panel[evaluate] @ vt[:rank].T) / np.sqrt(panel.shape[1])


def _ols(design, response, arm):
    coef, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    if rank < design.shape[1]:
        raise ValueError(f"Rank-deficient regression design in treatment arm {arm}.")
    return coef


def _fold(fx, fm, a, y):
    baseline = np.column_stack((np.ones(len(a)), fx))
    full = np.column_stack((baseline, fm))
    coef = []
    for arm in (0, 1):
        rows = a == arm
        coef.append(_ols(full[rows], y[rows], arm))

    def mean(outcome_arm, mediator_arm):
        rows = a == mediator_arm
        gamma = coef[outcome_arm][baseline.shape[1] :]
        intercept = _ols(baseline[rows], fm[rows] @ gamma, mediator_arm)[0]
        return coef[outcome_arm][0] + intercept

    return np.array([mean(0, 0), mean(1, 0), mean(1, 1)])


def estimate_farma(X, y, *, treatment, mediator, rank_x, rank_m, random_state=None):
    """Estimate average natural effects through a joint latent mediator.

    Args:
        X: Numeric n by p matrix of baseline proxy measurements.
        y: Numeric length-n vector of continuous outcomes.
        treatment: Length-n vector with both 0 and 1.
        mediator: Numeric n by q matrix of post-treatment proxy measurements.
        rank_x: Positive working dimension for baseline factors.
        rank_m: Positive working dimension for mediator factors.
        random_state: Nonnegative integer or None for the two-fold split.

    Returns:
        MediationEffects with theta00, theta10, theta11, nde, nie and te.
        All outputs are point estimates. No confidence intervals are computed.

    Assumes independent units, mean-zero baseline factors, the paper's linear
    measurement and structural models, adequate factor recovery, consistency,
    overlap and sequential exchangeability including the cross-world condition.
    Random assignment alone does not justify a causal mediation interpretation.
    """
    x = _array(X, "X", 2)
    m = _array(mediator, "mediator", 2)
    a = _array(treatment, "treatment", 1)
    y = _array(y, "y", 1)
    if len({len(x), len(m), len(a), len(y)}) != 1:
        raise ValueError("All inputs must have the same number of rows.")
    if not np.array_equal(np.unique(a), [0, 1]):
        raise ValueError("treatment must contain exactly the two values 0 and 1.")
    for rank, panel, name in ((rank_x, x, "rank_x"), (rank_m, m, "rank_m")):
        if (
            isinstance(rank, bool)
            or not isinstance(rank, Integral)
            or not 1 <= rank <= min(panel.shape[1], len(a) // 2 - 1)
        ):
            raise ValueError(f"{name} must be a positive integer within fold limits.")
    if random_state is not None and (
        isinstance(random_state, bool)
        or not isinstance(random_state, Integral)
        or random_state < 0
    ):
        raise ValueError("random_state must be a nonnegative integer or None.")
    rank_x, rank_m = int(rank_x), int(rank_m)
    rng = np.random.default_rng(random_state)
    left, right = np.array_split(rng.permutation(len(a)), 2)
    for idx in (left, right):
        if min(np.sum(a[idx] == arm) for arm in (0, 1)) < 1 + rank_x + rank_m:
            raise ValueError("Too few observations per arm in a regression fold.")
    estimates = []
    for train, evaluate in ((left, right), (right, left)):
        fx = _project(x, train, evaluate, rank_x, "X")
        fm = _project(m, train, evaluate, rank_m, "mediator")
        estimates.append(_fold(fx, fm, a[evaluate], y[evaluate]))
    means = np.mean(estimates, axis=0)
    if not np.isfinite(means).all():
        raise FloatingPointError("Nonfinite estimated means. Check input scaling.")
    return MediationEffects(*map(float, means))
