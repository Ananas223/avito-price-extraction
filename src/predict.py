"""Оценка лучшего чекпойнта Conversational RuBERT и запись ответа для Stepik."""
import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from src.model import DEVICE, OUT, evaluate, predict, save
from src.dataset import prepare, read


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=OUT / "conversational-7" / "best")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    model_dir = args.model_dir
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_dir, local_files_only=True).to(DEVICE)
    val = read("val")
    print("Epoch", (model_dir / "epoch.txt").read_text(), DEVICE)
    evaluate(val, predict(model, prepare(val, tokenizer)))
    rows = read("test")
    guesses = predict(model, prepare(rows, tokenizer))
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
    print(path, len(records), "prices", len(guesses))


if __name__ == "__main__":
    main()
