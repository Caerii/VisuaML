import unittest
import torch
from bench_protected_stream_diagnosis import classify

class FailureClassificationTests(unittest.TestCase):
    def test_target_and_guards_are_distinguished_per_chart(self):
        flags=classify(torch.tensor([[True,False,True],[False,True,True]]),1)
        self.assertEqual(flags,{'source_target':False,'calibration_target':True,
                                'source_guards':True,'calibration_guards':False})

if __name__=='__main__':unittest.main()
