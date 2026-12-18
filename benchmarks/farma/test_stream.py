"""Extra equivalence tests for the two-pass implementation."""
import tempfile
import unittest
from pathlib import Path
import numpy as np

from generate import P,Q,WIDTH,KX,KM,generate
from farma import estimate_farma
from stream_farma import estimate_stream


class TestStream(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"fixture.bin"

    def test_chunk_and_fold_independence(self):
        generate(self.path, 683)
        data = np.fromfile(self.path, dtype="<f8").reshape(-1,WIDTH)
        for seed in (17, 1140):
            ref = estimate_farma(data[:,2:2+P],data[:,1],treatment=data[:,0],
                                 mediator=data[:,2+P:],rank_x=KX,rank_m=KM,random_state=seed)
            for blocksize in (73,512,4096):
                fit = estimate_stream(self.path,683,P,Q,KX,KM,seed,blocksize)
                np.testing.assert_allclose(
                    [fit.nde,fit.nie,fit.te,fit.theta10],
                    [ref.nde,ref.nie,ref.te,ref.theta10],rtol=0,atol=1e-10)

    def test_truncated(self):
        generate(self.path,80)
        with self.assertRaisesRegex(ValueError,'Truncated'):
            estimate_stream(self.path,81,P,Q,KX,KM,1140)

    def test_nonfinite(self):
        z = np.ones((80,10))
        z[40,5] = np.nan
        z.astype("<f8").tofile(self.path)
        with self.assertRaisesRegex(ValueError,'Non-finite'):
            estimate_stream(self.path,80,4,4,1,1,1140)
            
    def test_constant_panels(self):
        z = np.ones((80,10))
        z[::2,0]=0.
        z.astype("<f8").tofile(self.path)
        with self.assertRaisesRegex(ValueError, 'rank'):
            estimate_stream(self.path,80,4,4,1,1,1140)
