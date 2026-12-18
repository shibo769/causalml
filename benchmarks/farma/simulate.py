"""Seeded finite-sample check with correlated noisy panels, p and q > n."""

import numpy as np

from farma import estimate_farma


def sample(seed):
    rng = np.random.default_rng(seed)
    n = 160
    x, u, e = rng.normal(size=(3, n))
    a = rng.integers(0, 2, n)
    m = 0.4 * x + 0.75 * a + u
    y = 0.5 * x + 0.25 * a + (0.4 + 0.4 * a) * m + e
    X = x[:, None] + rng.normal(size=(n, 240))
    M = m[:, None] + rng.normal(size=(n, 320))
    return X, y, a, M


def check(reps=100):
    estimates = []
    for seed in range(reps):
        X, y, a, M = sample(seed)
        result = estimate_farma(
            X, y, treatment=a, mediator=M, rank_x=1, rank_m=1,
            random_state=10_000 + seed,
        )
        estimates.append((result.nde, result.nie, result.te))
    estimates = np.array(estimates)
    targets = np.array([0.25, 0.60, 0.85])
    means = estimates.mean(axis=0)
    mcse = estimates.std(axis=0, ddof=1) / np.sqrt(reps)
    rmse = np.sqrt(np.mean((estimates - targets) ** 2, axis=0))
    print(f"Replications completed: {len(estimates)}/{reps}")
    print("effect   truth    mean     bias     MCSE     RMSE")
    for label, target, mean, se, err in zip(
        ("NDE", "NIE", "TE"), targets, means, mcse, rmse
    ):
        print(f"{label:6}  {target:.4f}   {mean:.4f}  {mean-target:+.4f}   {se:.4f}   {err:.4f}")


if __name__ == "__main__":
    check()
