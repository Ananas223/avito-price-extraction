import unittest
from unittest.mock import Mock

import torch

from src.predict import combine, decode


class TestHybrid(unittest.TestCase):
    def test_select_by_vertical(self):
        rows = [dict(chat_id=k, vertical=v) for k, v in
                zip(["007", "008", "009", "010"], ["Services", "Goods", "Realty", "Transport"])]
        base = {"007": "12,5к", "008": "20", "009": "200"}
        ensemble = {"007": "100", "008": "1 000 ₽", "010": "25"}
        self.assertEqual(combine(rows, base, ensemble),
                         {"007": "12,5к", "008": "1 000 ₽", "009": "NONE", "010": "25"})

    def test_logits_compared_to_cls(self):
        w = Mock(ids=[101, 2, 102], buyer=[0, 1, 0], chat_id="007")
        w.extract.return_value = "12,5к"
        def replay(score):
            x = torch.zeros(1, 8)
            x[0, 0], x[0, 1] = 2., score
            return decode([(x, x)], [w])
        self.assertEqual(replay(2.), {})
        self.assertEqual(replay(3.), {"007": "12,5к"})
