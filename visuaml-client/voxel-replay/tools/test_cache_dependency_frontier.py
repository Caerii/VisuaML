import unittest

from cache_dependency_frontier import cache_frontier


class CacheFrontierTests(unittest.TestCase):
    def test_before_and_after_cache_write(self):
        before = cache_frontier(4, 'before_layer_cache', 2)
        after = cache_frontier(4, 'after_layer_cache', 2)
        self.assertEqual(before.unaffected_layers, (0, 1))
        self.assertEqual(before.potentially_stale_layers, (2, 3))
        self.assertEqual(after.unaffected_layers, (0, 1, 2))
        self.assertEqual(after.potentially_stale_layers, (3,))

    def test_final_and_invalid_placements(self):
        self.assertEqual(cache_frontier(2, 'after_all_layers').potentially_stale_layers, ())
        for args in ((0, 'after_all_layers', None), (2, 'before_layer_cache', 2),
                     (2, 'unknown', 0), (2, 'after_all_layers', 0), (2, 'before_layer_cache', True)):
            with self.assertRaises(ValueError):
                cache_frontier(*args)


if __name__ == '__main__':
    unittest.main()
