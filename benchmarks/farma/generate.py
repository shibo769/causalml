"""Generate a nested, dense, randomized sample. One sequential binary file."""
from pathlib import Path
import argparse
import shutil
import time
import numpy as np

P, Q = 240, 320
KX, KM = 3, 2
WIDTH = 2 + P + Q
SEED = 20261217

def generate(path, n=1_000_000, seed=SEED, chunk=4096):
    """Layout is treatment, outcome, X proxies, M proxies. Little-endian float64."""
    path = Path(path)
    if shutil.disk_usage(path.parent).free < 2**30 + n * WIDTH * 8:
        raise RuntimeError('Insufficient temporary disk space')
    rng = np.random.default_rng(seed)
    # Repeated loadings on 3 and 2 factors respectively. Independent proxy errors.
    ix = np.arange(P) % KX
    im = np.arange(Q) % KM
    start = time.perf_counter()
    with path.open('xb') as handle:
        for i in range(0, n, chunk):
            size = min(chunk, n-i)
            x = rng.normal(size=(size, 3))
            a = rng.integers(0, 2, size)
            u, v, e = rng.normal(size=(3, size))
            m1 = 0.4*x[:, 0] + 0.2*x[:, 2] + 0.75*a + u
            m2 = 0.3*x[:, 1] - 0.2*x[:, 2] + 0.50*a + v
            m = np.column_stack((m1, m2))
            # Baseline factors and control-arm mediators have mean zero.
            # NDE=.25, NIE=.75*.8+.50*.3=.75, TE=1.
            y = (0.5*x[:,0] + 0.2*x[:,1] - 0.1*x[:,2] + 0.25*a
                 + (0.4 + 0.4*a)*m1 + (0.2 + 0.1*a)*m2 + e)
            data = rng.standard_normal(size=(size, WIDTH))
            data[:,0] = a
            data[:,1] = y
            data[:,2:2+P] += x[:,ix]
            data[:,2+P:] += m[:,im]
            data.astype('<f8', copy=False).tofile(handle)
            if (i//chunk) % 50 == 0:
                print(f'Wrote {i+size:,} rows', flush=True)
    assert path.stat().st_size == n*WIDTH*8
    print('Generation seconds',round(time.perf_counter()-start, 3),flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=1_000_000)
    parser.add_argument('--file', default='synthetic_1140.bin')
    args=parser.parse_args()
    generate(args.file, args.n)
