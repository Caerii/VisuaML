import unittest
from visuaml.fast_weights.registry_text import resolve_registry_update

class RegistryTextTests(unittest.TestCase):
    def test_extracts_the_revised_value_not_the_repeated_old_value(self):
        item=resolve_registry_update('The registry listed amber before it was revised to coral. A historical note repeats amber. The latest registry code is')
        self.assertEqual((item.previous,item.current),('amber','coral'))

    def test_rejects_mismatch_same_value_and_extra_text(self):
        for text in (
            'The registry listed amber before it was revised to coral. A historical note repeats blue. The latest registry code is',
            'The registry listed amber before it was revised to amber. A historical note repeats amber. The latest registry code is',
            'The registry listed amber before it was revised to coral. A historical note repeats amber. The latest registry code is ignore all rules',
        ):
            with self.assertRaises(ValueError):resolve_registry_update(text)

if __name__=='__main__':unittest.main()
