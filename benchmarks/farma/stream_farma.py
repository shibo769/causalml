"""Two-pass FARMA for tall panels, keeping only small factor scores in memory."""
import numpy as np
from farma import MediationEffects, _fold


def blocks(path, n, width, chunk):
    with open(path, 'rb') as handle:
        for lo in range(0, n, chunk):
            count = min(chunk, n-lo)
            data = np.fromfile(handle, dtype='<f8', count=count*width)
            if data.size != count*width:
                raise ValueError('Truncated row file')
            yield slice(lo, lo+count), data.reshape(count, width)


class Moments:
    """Centered sum of squares using the parallel covariance update."""

    def __init__(self, d):
        self.count = 0
        self.mean = np.zeros(d)
        self.scatter = np.zeros((d,d))

    def add(self, x):
        if not len(x):
            return
        center = x.mean(axis=0)
        delta = center - self.mean
        size = self.count + len(x)
        self.scatter += np.outer(delta, delta) * (self.count*len(x)/size)
        self.mean += delta * (len(x)/size)
        self.count = size
        centered = x - center
        self.scatter += centered.T @ centered

    def basis(self, rank):
        w, v = np.linalg.eigh(self.scatter)
        if rank < 1 or rank > len(w) or w[-rank] <= w[-1]*np.finfo(float).eps*max(self.count,len(w)):
            raise ValueError('Insufficient numerical rank in projection fold.')
        return np.ascontiguousarray(v[:, -rank:][:, ::-1] / np.sqrt(len(w)))


def estimate_stream(path, n, p, q, rank_x, rank_m, random_state, chunk=4096):
    """Rows must contain A, Y, then p baseline and q mediator proxies in float64.

    A row uses directions estimated solely on the other fold. Regression is
    performed with the original least squares routine, never on generated truth.
    """
    if min(p,q,n,chunk,rank_x,rank_m) < 1 or rank_x>p or rank_m>q:
        raise ValueError("Invalid dimensions")
    width = p + q + 2
    folds = np.array_split(np.random.default_rng(random_state).permutation(n), 2)
    group = np.empty(n, np.uint8)
    group[folds[0]], group[folds[1]] = 0, 1
    sums = [(Moments(p),Moments(q)) for _ in range(2)]
    a, y = np.empty(n), np.empty(n)
    for sl, data in blocks(path,n,width,chunk):
        if not np.isfinite(data).all():
            raise ValueError('Non-finite value')
        a[sl], y[sl] = data[:,0], data[:,1]
        for g,(sx,sm) in enumerate(sums):
            rows = group[sl] == g
            sx.add(data[rows,2:2+p])
            sm.add(data[rows,2+p:])
    if not np.array_equal(np.unique(a),[0,1]):
        raise ValueError('Treatment must be binary')
    for ix in folds:
        if min(np.sum(a[ix]==arm) for arm in (0,1)) < 1+rank_x+rank_m:
            raise ValueError('Too few observations per arm.')
    basis = [(sx.basis(rank_x),sm.basis(rank_m)) for sx,sm in sums]
    fx, fm = np.empty((n,rank_x)), np.empty((n,rank_m))
    for sl, data in blocks(path,n,width,chunk):
        for g in range(2):
            rows = group[sl] == g
            vx,vm = basis[1-g]
            fx[sl][rows] = data[rows,2:2+p] @ vx
            fm[sl][rows] = data[rows,2+p:] @ vm
    out = [_fold(fx[ix],fm[ix],a[ix],y[ix]) for ix in folds]
    means = np.mean(out,axis=0)
    if not np.isfinite(means).all():
        raise FloatingPointError('Non-finite estimate')
    return MediationEffects(*map(float,means))
