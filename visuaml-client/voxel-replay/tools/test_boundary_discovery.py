import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from recall_discovery import compile_observations
from motif_index import MotifIndex


class BoundaryDiscoveryTest(TestCase):
    def test_native_guards_are_required_even_if_batched_baseline_missed(self):
        def arm(attention, bands, target, archive):
            return {"attention": attention, "identity": "new", "bands": bands,
                    "reads": {"target": {"exact": target, "first_margin": 0.},
                              "archive": {"exact": archive, "first_margin": 0.}}}

        receipt = {"checkpoint": "synthetic", "results": [
            {"entity": "A", "audit_qualified": False,
             "conditions": [arm(False, [], False, False), arm(True, [], True, False),
                            arm(True, ["late"], True, True)]},
            {"entity": "B", "excluded": "token alignment"},
        ]}
        name = "boundary.json"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / name).write_text(json.dumps(receipt), encoding="utf8")
            with patch("recall_discovery.SOURCES", {}), patch("recall_discovery.BOUNDARY_SOURCES",
                                                            {"boundary": name}), patch("recall_discovery.BOUNDARY_DOSE_SOURCES", {}):
                rows, digests, exclusions = compile_observations(root, boundary_bands=True)
        self.assertEqual([row.joint for row in rows], [False, True])
        self.assertEqual([row.guard_denominator for row in rows], [0, 0])
        self.assertEqual(list(digests), [name])
        self.assertEqual(exclusions, [{"source": "boundary.json#/results/1", "reason": "token alignment"}])
        index = MotifIndex(row.record for row in rows)
        self.assertEqual(index.find(tags=("bands:late", "guard-mode:exact")), (rows[1].record,))

    def test_dose_record_uses_no_band_baseline_at_same_dose(self):
        def arm(dose, restored, margin):
            return {"dose": dose, "restored": restored,
                    "reads": {"target": {"exact": margin > 0, "first_margin": margin},
                              "archive": {"exact": True, "first_margin": 1.}}}

        receipt = {"checkpoint": "synthetic", "band": "late", "results": [
            {"entity": "A", "audit_qualified": False,
             "observations": [arm(.5, False, -1.), arm(.75, False, 1.), arm(.75, True, 2.)]},
        ]}
        name = "dose.json"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / name).write_text(json.dumps(receipt), encoding="utf8")
            with patch("recall_discovery.SOURCES", {}), patch("recall_discovery.BOUNDARY_SOURCES", {}), patch(
                    "recall_discovery.BOUNDARY_DOSE_SOURCES", {"dose": name}):
                rows, _, _ = compile_observations(root, boundary_bands=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].margin_gain, 1.)
        self.assertEqual(rows[0].baseline, "dose.json#/results/0/observations/1/reads")
