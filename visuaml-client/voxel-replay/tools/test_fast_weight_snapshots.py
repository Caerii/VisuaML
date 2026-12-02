"""CPU regression tests for the public fast-weight snapshot codec."""
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest

import _visuaml_source
import numpy as np

from visuaml.fast_weights import snapshots, snapshot_compatibility as compatibility, version_index


class SnapshotTests(unittest.TestCase):
    IDENTITY = {"checkpoint_id": "cp:xyz", "tokenizer_id": "tok:abc", "request_version": 2}

    def setUp(self):
        self.state = {"first": np.arange(6, dtype=np.float32).reshape(2, 3),
                      "second": np.arange(128, dtype=">i2")}
        self.expected = {"first": (np.float32, (2, 3)), "second": (np.int16, (128,))}
        self.blob = snapshots.encode_snapshot(self.state, **self.IDENTITY, created_ns=1)

    def test_canonical_roundtrip(self):
        repeat = snapshots.encode_snapshot(dict(reversed(list(self.state.items()))), **self.IDENTITY, created_ns=1)
        self.assertEqual(self.blob, repeat)
        for compress in (False, True):
            payload = snapshots.encode_snapshot(self.state, **self.IDENTITY, created_ns=1, compress=compress)
            restored, metadata = snapshots.decode_snapshot(payload, **self.IDENTITY, expect=self.expected,
                                                           now_ns=2, strict_abi=True)
            self.assertEqual(metadata["request_version"], 2)
            for name, expected in self.state.items():
                self.assertTrue(restored[name].dtype.isnative)
                self.assertFalse(restored[name].flags.writeable)
                np.testing.assert_array_equal(restored[name], expected)

    def test_atomic_disk_roundtrip(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.vmsnap"
            size = snapshots.write_snapshot(path, self.state, **self.IDENTITY, created_ns=1)
            self.assertEqual(size, path.stat().st_size)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            result, _ = snapshots.read_snapshot(path, **self.IDENTITY, now_ns=2)
            np.testing.assert_array_equal(result["first"], self.state["first"])
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_strict_freshness_validation(self):
        for age in (float("nan"), float("inf"), -1., True, "1", 10**400):
            with self.assertRaises(snapshots.ValidationError):
                snapshots.decode_snapshot(self.blob, **self.IDENTITY, now_ns=2, max_age_s=age)
        for now in (True, -1, float("nan"), 1 << 100):
            with self.assertRaises(snapshots.ValidationError):
                snapshots.decode_snapshot(self.blob, **self.IDENTITY, now_ns=now)
        with self.assertRaises(snapshots.StaleSnapshotError):
            snapshots.decode_snapshot(self.blob, **self.IDENTITY, now_ns=2_000_000_000, max_age_s=1)
        with self.assertRaises(snapshots.StaleSnapshotError):
            snapshots.decode_snapshot(self.blob, **(self.IDENTITY | {"request_version": 3}), now_ns=2)

    def test_exact_expected_shape_and_dtype(self):
        for shape in ((2.5, 3), (True, 3), (3, 2), "2,3"):
            expect = self.expected | {"first": (np.float32, shape)}
            with self.assertRaises(snapshots.ValidationError):
                snapshots.decode_snapshot(self.blob, **self.IDENTITY, expect=expect, now_ns=2)
        for dtype in (np.float64, object, None, "not-a-dtype"):
            expect = self.expected | {"first": (dtype, (2, 3))}
            with self.assertRaises(snapshots.ValidationError):
                snapshots.decode_snapshot(self.blob, **self.IDENTITY, expect=expect, now_ns=2)

    def test_decode_failure_keeps_target_unchanged(self):
        target = {"old": np.array([7])}
        with self.assertRaises(snapshots.SnapshotError):
            snapshots.restore_into(target, self.blob[:-1], **self.IDENTITY, now_ns=2)
        self.assertEqual(list(target), ["old"])
        self.assertEqual(target["old"].item(), 7)
        snapshots.restore_into(target, self.blob, **self.IDENTITY, now_ns=2)
        self.assertEqual(set(target), {"old", "first", "second"})

    def test_invalid_state_values(self):
        for bad in (np.array([object()]), np.array([np.inf]), "raw", 42):
            with self.assertRaises(snapshots.ValidationError):
                snapshots.encode_snapshot({"a": bad}, **self.IDENTITY, created_ns=1)
        with self.assertRaises(snapshots.ValidationError):
            snapshots.encode_snapshot({"a": np.array([42]), 1: np.array([42])},
                                      **self.IDENTITY, created_ns=1)


class VersionTests(unittest.TestCase):
    def test_scoped_rollback_tombstone_and_validity_windows(self):
        store = version_index.SnapshotStore()
        source = {"checkpoint": {"path": "alpha"}}
        first = store.commit("left", source)
        other = store.commit("right", {"checkpoint": "beta"})
        self.assertEqual(first.revision, other.revision)
        self.assertNotEqual(first.key, other.key)
        second = store.commit("left", {"checkpoint": "gamma"})
        rolled = store.rollback("left", first.revision)
        self.assertEqual(rolled.source_revision, 1)
        self.assertEqual(rolled.payload, first.payload)
        retired = store.tombstone("left")
        self.assertIsNone(store.boundary("left"))
        self.assertTrue(store.at("left", retired.valid_from).tombstone)
        self.assertEqual(store.at("left", second.valid_from-1).key, first.key)
        self.assertEqual(store.at("left", second.valid_from).key, second.key)
        self.assertEqual(store.at("left", rolled.valid_from).key, rolled.key)
        self.assertEqual(store.boundary("right"), other.key)
        copy = version_index.SnapshotStore.replay(store.to_json())
        self.assertTrue(copy.verify())
        self.assertEqual(copy.to_json(), store.to_json())

    def test_public_payloads_cannot_mutate_history(self):
        store = version_index.SnapshotStore()
        payload = {"nested": [1]}
        version = store.commit("left", payload)
        for public in (version, store.current("left"), store.get(version.key), store.history("left")[0],
                       store.at("left", version.valid_from), store.entries()[0]):
            public.payload["nested"].append(2)
        payload["nested"].append(2)
        record = store.records()[0]
        record["payload"]["nested"].append(2)
        self.assertEqual(store.current("left").payload["nested"], [1])
        self.assertTrue(store.verify())

    def test_replay_refuses_inconsistent_claimed_windows_and_types(self):
        store = version_index.SnapshotStore()
        store.commit("left", {"answer": 1})
        store.commit("left", {"answer": 2})
        for field, observed in (("valid_to", 3), ("revision", 1.7), ("tombstone", "")):
            broken = json.loads(store.to_json())
            broken["entries"][0][field] = observed
            with self.assertRaises(version_index.SnapshotError):
                version_index.SnapshotStore.replay(json.dumps(broken))
        with self.assertRaises(version_index.UnknownRevision):
            store.revision("left", True)
        with self.assertRaises(ValueError):
            store.commit("left", {"answer": float("nan")})
        self.assertEqual(len(store), 2)

    def test_replay_checks_exact_rollback_provenance(self):
        store = version_index.SnapshotStore()
        store.commit("left", {"value": 1})
        store.commit("left", {"value": 2})
        store.rollback("left", 1)
        document = json.loads(store.to_json())
        # The bookkeeping claim is inconsistent even with a matching checksum.
        document["entries"][-1]["source_revision"] = 2
        row = version_index.SnapshotVersion.from_record(document["entries"][-1])
        document["entries"][-1]["digest"] = document["head_digest"] = row.compute_digest()
        with self.assertRaisesRegex(version_index.ChainError, "origin"):
            version_index.SnapshotStore.replay(json.dumps(document))


class CompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = {"checkpoint_id": "ckpt", "tokenizer_id": "tok", "tokenizer_hash": "a"*64,
                         "context_hash": "b"*64, "token_position": 8, "context_length": 12,
                         "dtype": "float32", "shape": [2, 3], "axes": ["key", "value"],
                         "backend_revision": "abi-v1", "device": "cpu", "buffer_kind": "native_recurrent"}
        self.expected = self.snapshot | {"token_boundary": 2, "allowed_backend_revisions": ["abi-v1"]}

    def test_complete_cpu_contract_matches(self):
        result = compatibility.check_snapshot_compatibility(self.snapshot, self.expected,
                                                            buffer=np.ones((2, 3), dtype=np.float32))
        self.assertTrue(result.compatible, result)

    def test_distinct_hard_failures_and_unresolved(self):
        missing = self.expected.copy()
        missing.pop("token_boundary")
        result = compatibility.check_snapshot_compatibility(self.snapshot | {"device": "cuda"}, missing)
        self.assertTrue(any("device" in reason for reason in result.hard_failures))
        self.assertTrue(any("token_boundary" in reason for reason in result.unresolved))
        self.assertFalse(result.compatible)

    def test_malformed_values_do_not_compare_equal(self):
        for field, invalid in (("dtype", "object"), ("shape", [True, 3]), ("shape", [2.0, 3]),
                               ("context_length", "12"), ("context_hash", "unverified")):
            result = compatibility.check_snapshot_compatibility(self.snapshot | {field: invalid},
                                                                self.expected | {field: invalid})
            self.assertTrue(result.hard_failures, result)
            self.assertFalse(result.compatible)
        invalid = self.expected | {"token_boundary": 0}
        self.assertFalse(compatibility.check_snapshot_compatibility(self.snapshot, invalid).compatible)

    def test_context_alignment_and_real_array(self):
        for snapshot in (self.snapshot | {"token_position": 6}, self.snapshot | {"context_hash": "c"*64}):
            self.assertFalse(compatibility.check_snapshot_compatibility(snapshot, self.expected).compatible)
        for bad in (np.ones((2, 3), dtype=np.float64), np.ones((3, 2), dtype=np.float32)):
            self.assertFalse(compatibility.check_snapshot_compatibility(self.snapshot, self.expected, buffer=bad).compatible)


if __name__ == "__main__":
    unittest.main()
