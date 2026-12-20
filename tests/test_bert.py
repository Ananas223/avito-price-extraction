import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock

import torch
from transformers import AutoTokenizer

from src.dataset import BASE, CATEGORIES, clean_train, encode, align
from src.model import predict, evaluate, save


def dialog(*messages):
    return dict(chat_id="007", vertical="Goods", payload=json.dumps(
        [dict(side=side, text=text) for side, text in messages]))


class TestPrice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)

    def test_extract(self):
        for price in ["12,5к", "1 500 000 ₽", "13 тысяч", "шесть сотен", "8.5К"]:
            row = dialog((False, f"За {price} заберу?"), (True, f"За {price} не отдам."))
            w, = encode(row, self.tokenizer)
            align(w, price)
            self.assertEqual(w.extract(*w.label), price)
            self.assertEqual(w.buyer[w.label[0]], 1)

    def test_no_substring(self):
        w, = encode(dialog((False, "За 1234567"), (True, "За 123")), self.tokenizer)
        align(w, "123")
        self.assertEqual(w.label, (0, 0))

    def test_long(self):
        row = dialog((True, "Привет " * 480), (False, "Максимум 12,5к"))
        windows = list(encode(row, self.tokenizer))
        for w in windows:
            align(w, "12,5к")
        self.assertTrue(any(w.extract(*w.label) == "12,5к" for w in windows))

    @patch("src.model.forward")
    def test_decode(self, forward):
        w, = encode(dialog((True, "950"), (False, "За 850к заберу")), self.tokenizer)
        align(w, "850к")
        i, j = w.label
        s = torch.zeros(1, len(w.ids))
        e = torch.zeros_like(s)
        s[0, i] = e[0, j] = 5
        seller = next(k for k, (a, b) in enumerate(w.offsets) if a == w.text.index("950"))
        s[0, seller] = e[0, seller] = 10
        forward.return_value = (s, e)
        self.assertEqual(predict(Mock(), [w]), {"007": "850к"})
        s[0, 0] = e[0, 0] = 5.25
        self.assertEqual(predict(Mock(), [w]), {})
        self.assertEqual(predict(Mock(), [w], threshold=-1., return_scores=True),
                         {"007": (-0.5, "850к")})
        s[0, 0] = e[0, 0] = 6
        self.assertEqual(predict(Mock(), [w]), {})

    def test_deduplicate(self):
        a = dict(dialog((False, "За 850к")), target="850к")
        b = dict(a, target="NONE")
        self.assertEqual(clean_train([a, a], []), [a])
        self.assertEqual(clean_train([a, b], []), [])
        self.assertEqual(clean_train([a], [b]), [])

    def test_csv(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "example.csv"
            save([{"chat_id": "007"}, {"chat_id": "008"}], {"007": "12,5к"}, path)
            with path.open(encoding="utf-8") as file:
                self.assertEqual(list(csv.reader(file)), [
                    ["chat_id", "target_price"], ["007", "12,5к"], ["008", "NONE"]])

    def test_metric(self):
        rows, preds = [], {}
        for category in CATEGORIES:
            for idx, (target, guess) in enumerate([
                ("13 тысяч", "13 тысяч"), ("NONE", "1 лям"), ("8.5к", "8к"),
                ("шесть сотен", "NONE"), ("NONE", "NONE")]):
                key = category + str(idx)
                rows.append(dict(vertical=category, chat_id=key, target=target))
                preds[key] = guess
        self.assertAlmostEqual(evaluate(rows, preds), 1/3)


if __name__ == "__main__":
    unittest.main()
