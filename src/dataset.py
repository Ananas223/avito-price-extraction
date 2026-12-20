"""Подготовка диалогов для извлечения фрагмента с помощью BERT."""
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile
from dataclasses import dataclass

import os
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("AVITO_DATA", ROOT / "data"))
MODELS = Path(os.getenv("AVITO_MODELS", ROOT / "models"))
BASE = MODELS / "rubert-tiny2"
CATEGORIES = {"Goods": "Товары", "Transport": "Транспорт",
              "Realty": "Недвижимость", "Services": "Услуги"}
MAX_TOKENS = 256
MAX_PRICE = 16


def read(split):
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    name = split + ".csv"
    if DATA.is_dir():
        with (DATA / name).open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))
    with ZipFile(DATA) as archive:
        with io.TextIOWrapper(archive.open(name), encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))


def clean_train(train, val):
    # Исключаем совпадения с валидацией и неоднозначную разметку.
    def key(row):
        return tuple((m["side"], m["text"]) for m in json.loads(row["payload"]))

    excluded = {key(r) for r in val}
    ids = {r["chat_id"] for r in val}
    unique = {}
    for r in train:
        k = key(r)
        if k in unique and r["target"] != unique[k]["target"]:
            excluded.add(k)
        if r["chat_id"] in ids:
            excluded.add(k)
        unique[k] = r
    return [r for k, r in unique.items() if k not in excluded]


@dataclass
class Window:
    chat_id: str
    text: str
    ids: list
    offsets: list
    buyer: list  # номер реплики покупателя, 0 для всех прочих токенов
    label: tuple = (0, 0)  # позиция [CLS] означает NONE

    def extract(self, i, j):
        return self.text[self.offsets[i][0]:self.offsets[j][1]]


def encode(row, tokenizer):
    text = CATEGORIES[row["vertical"]] + "\n"
    owners = [0] * len(text)
    for number, m in enumerate(json.loads(row["payload"]), 1):
        role = "Продавец: " if m["side"] else "Покупатель: "
        text += role + m["text"] + "\n"
        owners.extend([0] * len(role))
        owners.extend([0 if m["side"] else number] * len(m["text"]))
        owners.append(0)
    tokens = tokenizer(text, truncation=True, max_length=MAX_TOKENS, stride=64,
                       return_overflowing_tokens=True, return_offsets_mapping=True)
    for ids, offsets in zip(tokens["input_ids"], tokens["offset_mapping"]):
        buyer = [owners[a] if b > a else 0 for a, b in offsets]
        if any(buyer):
            yield Window(row["chat_id"], text, ids, offsets, buyer)


def align(window, target):
    # Берём последнее точное вхождение в пределах одной реплики покупателя.
    ends = {b: j for j, (a, b) in enumerate(window.offsets) if b > a}
    for i, (a, _) in enumerate(window.offsets):
        if not window.buyer[i] or not window.text.startswith(target, a):
            continue
        b = a + len(target)
        j = ends.get(b)
        if j is None or j - i >= MAX_PRICE or window.buyer[j] != window.buyer[i]:
            continue
        if target[0].isdigit() and a and window.text[a-1].isdigit():
            continue
        if target[-1].isdigit() and window.text[b:b+1].isdigit():
            continue
        window.label = (i, j)


def prepare(rows, tokenizer, training=False):
    windows = []
    skipped = 0
    for row in rows:
        parts = list(encode(row, tokenizer))
        if training and row["target"] != "NONE":
            for w in parts:
                align(w, row["target"])
            if not any(w.label != (0, 0) for w in parts):
                skipped += 1
                continue  # не учим модель ошибочному NONE
        windows.extend(parts)
    print(f"{len(rows)} chats, {len(windows)} windows, skipped positives: {skipped}")
    return sorted(windows, key=lambda w: len(w.ids))
