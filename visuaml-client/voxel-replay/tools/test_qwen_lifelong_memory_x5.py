"""Version conflicts, tombstones, and independent historical reads for X5."""

from unittest import TestCase, main

from qwen_lifelong_memory_x5 import Mutation, Query, STREAMS, mutate, resolve, stream_events
from visuaml.fast_weights.version_index import SnapshotStore


class LifelongMemoryTimelineTests(TestCase):
    def test_both_authored_timelines_and_replay(self):
        for spec in STREAMS:
            with self.subTest(stream=spec.label):
                store = SnapshotStore()
                observed = []
                for operation in stream_events(spec):
                    if isinstance(operation, Mutation):
                        before = store.head_digest, store.tick
                        result = mutate(store, operation)
                        self.assertEqual(operation.should_commit, result["committed"])
                        if not operation.should_commit:
                            self.assertEqual((store.head_digest, store.tick), before)
                    else:
                        version, found = resolve(store, operation)
                        observed.append(operation.role)
                        self.assertEqual(version.revision, operation.version)
                        self.assertEqual(found, operation.expected)
                        if operation.historical:
                            self.assertTrue(store.at(operation.entity, store.tick).tombstone)
                self.assertEqual(len(observed), 7)
                replay = SnapshotStore.replay(store.to_json())
                self.assertEqual(replay.head_digest, store.head_digest)
                self.assertEqual(replay.current(spec.right).payload["notebook_code"], spec.retained)

    def test_tombstone_cannot_be_revived_by_an_older_writer(self):
        store = SnapshotStore()
        mutate(store, Mutation("key", 0, "first code", True))
        mutate(store, Mutation("key", 1, None, True))
        self.assertFalse(mutate(store, Mutation("key", 1, "stale code", False))["committed"])
        version, value = resolve(store, Query("deleted", "key", 2, None))
        self.assertTrue(version.tombstone)
        self.assertIsNone(value)
        self.assertEqual(mutate(store, Mutation("key", 2, "new code", True))["revision"], 3)
        _, old_value = resolve(store, Query("history", "key", 1, "first code", True))
        self.assertEqual(old_value, "first code")


if __name__ == "__main__":
    main()
