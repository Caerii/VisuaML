import unittest
import torch
from bench_qwen2_label_residual_transfer import patch_hidden

class ResidualPatchTests(unittest.TestCase):
    def test_label_and_suffix_do_not_mutate_inputs(self):
        x=torch.zeros(1,4,2);y=torch.ones_like(x)
        label=patch_hidden(x,y,2,'label');suffix=patch_hidden(x,y,2,'suffix')
        self.assertEqual(float(label.sum()),2.)
        self.assertEqual(float(suffix.sum()),4.)
        self.assertEqual(float(x.sum()),0.)
        with self.assertRaises(ValueError):patch_hidden(x,y,2,'wrong')

if __name__=='__main__':unittest.main()
