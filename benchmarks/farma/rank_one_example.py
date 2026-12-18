import numpy as np

def project(panel, train, test):
    z = panel[train]
    v = np.linalg.svd(z - z.mean(axis=0), full_matrices=False)[2][0]
    return panel[test] @ v / np.sqrt(z.shape[1])

def run(seed):
    rng = np.random.default_rng(seed)
    x, u, e = rng.normal(size=(3, 160))
    a = rng.integers(0, 2, 160)
    m = 0.4*x + 0.75*a + u
    y = 0.5*x + 0.25*a + (0.4 + 0.4*a)*m + e
    X = x[:, None] + rng.normal(size=(160, 240))
    M = m[:, None] + rng.normal(size=(160, 320))
    folds = np.array_split(np.random.default_rng(10000 + seed).permutation(160), 2)
    estimates = []
    for train, test in (folds, folds[::-1]):
        f = project(X, train, test)
        g = project(M, train, test)
        R = np.column_stack([np.ones(len(f)), f])
        Z = np.column_stack([R, g])
        alpha, gamma, delta = [], [], []
        for arm in (0, 1):
            keep = a[test] == arm
            b = np.linalg.lstsq(Z[keep], y[test][keep], rcond=None)[0]
            alpha.append(b[0])
            gamma.append(b[-1])
            delta.append(np.linalg.lstsq(R[keep], g[keep], rcond=None)[0][0])
        nde = alpha[1] - alpha[0] + (gamma[1] - gamma[0])*delta[0]
        nie = gamma[1]*(delta[1] - delta[0])
        estimates.append([nde, nie, nde + nie])
    return np.mean(estimates, axis=0)

if __name__ == "__main__":
    results = np.array([run(i) for i in range(100)])
    print(results.mean(axis=0), results.std(axis=0, ddof=1) / 10)
