"""Regression checks for native typed patch admission and publication."""

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch

from qwen_attention_code_edit import Site
from qwen_typed_attention_transfer import CacheSession, as_patch


class TypedCacheTests(TestCase):
    def setUp(self):
        original = torch.zeros((1, 1, 1, 2), dtype=torch.bfloat16)
        self.cache = SimpleNamespace(layers=[SimpleNamespace(keys=original)])
        sites = (Site(0, 0, "first", ("keys",)),)
        case = (None, ([11], [13]), None, None, None, {"first": slice(0, 1)})
        self.session = CacheSession(SimpleNamespace(device="cpu"), self.cache, sites, case, "test")
        self.candidate = as_patch(self.session.target, np.ones((1, 2), np.float32))

    def test_typed_rejections_skip_execution(self):
        wrong = replace(self.session.target, revision=1)
        for candidate in (replace(self.candidate, target=wrong), replace(self.candidate, values=b""),
                          as_patch(self.session.target, np.full((1, 2), np.inf, np.float32)),
                          as_patch(self.session.target, np.full((1, 2), 45, np.float32))):
            with self.subTest(candidate=candidate), patch("qwen_typed_attention_transfer.synthesis_cache") as apply:
                self.assertFalse(self.session.apply(candidate)["committed"])
                apply.assert_not_called()
                self.assertIs(self.session.cache, self.cache)
                self.assertEqual(self.session.target.revision, 0)

    def test_only_successful_behavior_publishes(self):
        proposed = object()
        fail = {key: {"exact": key != "country"} for key in ("notebook", "archive", "country")}
        success = {key: {"exact": True} for key in fail}
        with (
            patch("qwen_typed_attention_transfer.synthesis_cache", return_value=proposed),
            patch("qwen_typed_attention_transfer.readouts", side_effect=[fail, success]),
        ):
            self.assertFalse(self.session.apply(self.candidate)["committed"])
            self.assertIs(self.session.cache, self.cache)
            self.assertTrue(self.session.apply(self.candidate)["committed"])
            self.assertIs(self.session.cache, proposed)
            self.assertEqual(self.session.target.revision, 1)
            self.assertEqual(self.session.apply(self.candidate)["reason"], "target_or_revision")


if __name__ == "__main__":
    main()
