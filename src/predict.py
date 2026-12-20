"""Инференс трёх RuBERT по очереди, усреднение логитов и выбор модели по категории."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from src.dataset import prepare, read
from src.model import DEVICE, OUT, batches, evaluate, forward, predict, save

BASE = OUT / "conversational-7" / "best"
MEMBERS = OUT / "conversational-ensemble"


class Replay(torch.nn.Module):
    """Передаёт сохранённые на CPU логиты общему декодеру в порядке окон."""

    def __init__(self, outputs):
        super().__init__()
        self.pending = iter(outputs)

    def forward(self, input_ids, attention_mask):
        start, end = next(self.pending)
        assert input_ids.shape == start.shape == end.shape
        return SimpleNamespace(start_logits=start, end_logits=end)


def decode(logits, windows):
    model = Replay(logits)
    result = predict(model, windows, threshold=0.)
    assert next(model.pending, None) is None
    return result


@torch.inference_mode()
def infer(folder, windows, tok):
    assert (folder / "epoch.txt").read_text().strip() == "5"
    other = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    assert other.get_vocab() == tok.get_vocab()
    model = AutoModelForQuestionAnswering.from_pretrained(
        folder, local_files_only=True).to(DEVICE).eval()
    return [(s.cpu(), e.cpu()) for s, e in (forward(model, b) for b in batches(windows))]


def combine(rows, base, ensemble):
    result = {}
    for row in rows:
        predictions = base if row["vertical"] == "Services" else ensemble
        key = row["chat_id"]
        result[key] = predictions.get(key, "NONE")
    return result


def hybrid(rows, validation=False):
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    windows = prepare(rows, tok)
    total = None
    for folder in (BASE, MEMBERS / "123", MEMBERS / "2026"):
        logits = infer(folder, windows, tok)
        if total is None:
            base = decode(logits, windows)
            total = logits
        else:
            total = [(s + a, e + b) for (s, e), (a, b) in zip(total, logits, strict=True)]
        torch.cuda.empty_cache()
    ensemble = decode([(s / 3, e / 3) for s, e in total], windows)
    result = combine(rows, base, ensemble)
    if validation:
        save(rows, ensemble, MEMBERS / "val_ensemble.csv")
        save(rows, result, MEMBERS / "val_hybrid.csv")
        evaluate(rows, result)
    return result


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    hybrid(read("val"), validation=True)
    rows = read("test")
    guesses = hybrid(rows)
    path = args.output
    path.parent.mkdir(exist_ok=True, parents=True)
    save(rows, guesses, path)
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == ["chat_id", "target_price"]
        records = list(reader)
    assert len(records) == len(rows) == len({x["chat_id"] for x in records}) == 3349
    for r, x in zip(rows, records, strict=True):
        assert len(x) == 2 and r["chat_id"] == x["chat_id"]
        price = x["target_price"]
        assert price.strip() and (price == "NONE" or any(
            not m["side"] and price in m["text"] for m in json.loads(r["payload"])))
    print(path, len(records), "prices", sum(x != "NONE" for x in guesses.values()))


if __name__ == "__main__":
    main()
