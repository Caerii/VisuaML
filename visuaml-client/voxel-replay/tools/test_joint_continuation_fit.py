from types import SimpleNamespace
import unittest

import numpy as np
import torch

from bench_joint_continuation_fit import path_scores


class TokenOnly:
    device = torch.device("cpu")

    def step(self, tokens, cache):
        logits = (tokens+1)*torch.arange(6).unsqueeze(0)
        return SimpleNamespace(logits=logits.unsqueeze(1),past_key_values=cache)


class JointPathTests(unittest.TestCase):
    def test_training_and_candidate_batch_score_the_same_token_positions(self):
        paths = [([1], [2,3], True), ([2,4], [1], False)]
        model, cache = TokenOnly(), SimpleNamespace(layers=[])
        trained = path_scores(model,cache,paths,1,True)
        trial = path_scores(model,cache,paths,3,False)
        observed = np.array([float(v) for branch in trained for v in branch])
        candidates = torch.stack([v for branch in trial for v in branch],dim=-1).numpy()
        np.testing.assert_array_equal(observed,[-6,-6,-20])
        np.testing.assert_array_equal(candidates,np.repeat(observed[None],3,axis=0))


if __name__ == "__main__":
    unittest.main()
