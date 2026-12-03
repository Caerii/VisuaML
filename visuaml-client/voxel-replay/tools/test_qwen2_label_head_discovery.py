import unittest
from bench_qwen2_label_head_discovery import select_top_distinct_layers

class SelectTests(unittest.TestCase):
    def test_ranking_uses_at_most_one_head_per_layer(self):
        scores=[{'layer':1,'head':0,'mean_fraction':.9},{'layer':1,'head':1,'mean_fraction':.8},
                {'layer':2,'head':0,'mean_fraction':.7},{'layer':3,'head':0,'mean_fraction':.6}]
        selected=select_top_distinct_layers(scores)
        self.assertEqual([(x['layer'],x['head']) for x in selected],[(1,0),(2,0),(3,0)])

if __name__=='__main__':unittest.main()
