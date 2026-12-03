import unittest
from bench_qwen2_label_source_groups import source_groups

class SourceGroupTests(unittest.TestCase):
    def test_partition_and_exclusions(self):
        g=source_groups([1,3,7,3,5],3,7)
        self.assertEqual(g,{'old':[1,3],'current':[2],'other':[0,4]})
        with self.assertRaises(ValueError):source_groups([1,3,7],3,7)

if __name__=='__main__':unittest.main()
