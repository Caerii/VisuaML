import unittest
import numpy as np
from bench_protected_hybrid_stream import clipped_protected_matrix

class ProtectedCandidateTests(unittest.TestCase):
    def test_norm_cap_and_protected_reads(self):
        q=np.array([1.,1.]);guards=np.array([[1.,0.]])
        m,edit=clipped_protected_matrix(q,np.array([2.,-1.]),guards,.25)
        self.assertIsNotNone(m)
        self.assertLessEqual(np.linalg.norm(m),.25+1e-12)
        np.testing.assert_allclose(guards@m,0.,atol=1e-12)
        self.assertGreater(float(np.linalg.norm(q@m)),0.)
    def test_conflicting_target_is_infeasible(self):
        m,edit=clipped_protected_matrix(np.array([1.,0.]),np.array([1.]),np.array([[1.,0.]]),1.)
        self.assertIsNone(m)

if __name__=='__main__':unittest.main()
