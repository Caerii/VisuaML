import unittest

import torch

from visuaml.fast_weights.branch_adjoint import independent_query_rows


class PackedBranchAdjointTests(unittest.TestCase):
    def test_unequal_depth_recovers_every_row(self):
        parameters = torch.arange(6,dtype=torch.float64).reshape(3,2).requires_grad_(True)
        x,y,z = parameters.unbind()
        branches = [[(x*x).sum(), (x[0]+x[1]).sin()], [y.prod()], [z.abs().sum(),z[1].square(),z.sum()]]
        expected = torch.stack([torch.autograd.grad(output,parameters,retain_graph=True)[0][i]
                                for i,branch in enumerate(branches) for output in branch])
        actual = independent_query_rows(branches,parameters)
        torch.testing.assert_close(actual,expected,rtol=0.,atol=0.)

    def test_empty_parameter_branch_is_rejected(self):
        parameters = torch.zeros(2,3,requires_grad=True)
        with self.assertRaises(ValueError):
            independent_query_rows([[parameters[0].sum()],[]],parameters)


if __name__ == "__main__":
    unittest.main()
