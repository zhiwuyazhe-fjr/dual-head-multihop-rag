import unittest
from src.evidence import cases, encode


class Synthetic:
    cls_token_id, sep_token_id = 1, 2

    def encode(self, part, add_special_tokens=False):
        return list(map(ord, part))


class TestPilot(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="synthetic", question="Where was the architect born?",
                        answer="PRIVATE_LABEL", supporting_facts={"title": ["Annex", "Venn"]},
                        context={"title": ["Reed", "Venn", "Annex", "Pavilion"],
                                 "sentences": [["Was a poet."], ["Born in Ghent."],
                                               ["Designed by Venn."], ["Designed by Reed."]]})

    def test_positive_and_negative_share_candidate(self):
        items = cases(self.row)
        self.assertEqual(items[2].candidate, items[4].candidate)
        self.assertEqual((items[2].sufficient, items[4].sufficient), (1, 0))
        self.assertEqual(items[4].gain, 1)
        self.assertEqual(items[5].sufficient, 1)
        self.assertNotIn(self.row["answer"], repr(items))
        self.assertEqual(cases(dict(self.row, supporting_facts=[{"title": "missing"}])), [])

    def test_both_segments_keep_space(self):
        self.row["context"]["sentences"] = [["z" * 500]] * 4
        item = cases(self.row)[2]
        ids, removed = encode(item, Synthetic(), 128)
        self.assertEqual(len(ids), 128)
        self.assertTrue(all(x > 0 for x in removed))
        cuts = [n for n, t in enumerate(ids) if t == 2]
        self.assertGreater(cuts[1] - cuts[0], 30)
        self.assertGreater(cuts[2] - cuts[1], 30)
