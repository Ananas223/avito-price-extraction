"""Извлечение цены и оценка на val.csv по метрике Stepik."""
import csv

import numpy as np
import torch

from src.dataset import CATEGORIES, MAX_PRICE, ROOT

import os
from pathlib import Path
OUT = Path(os.getenv("AVITO_RUNS", ROOT / "runs"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
BATCH = 32


def batches(windows):
    return [windows[i:i+BATCH] for i in range(0, len(windows), BATCH)]


def forward(model, batch):
    # Близкие длины в одной группе сокращают количество пустых токенов.
    length = (max(len(w.ids) for w in batch) + 7) // 8 * 8
    ids = torch.tensor([w.ids + [0] * (length-len(w.ids)) for w in batch], device=DEVICE)
    with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
        out = model(input_ids=ids, attention_mask=ids.ne(0).long())
    return out.start_logits.float(), out.end_logits.float()


@torch.inference_mode()
def predict(model, windows, threshold=0., *, return_scores=False):
    model.eval()
    best = {}
    for batch in batches(windows):
        start, end = (x.cpu().numpy() for x in forward(model, batch))
        for w, s, e in zip(batch, start, end):
            # Сравниваем балл фрагмента с [CLS] того же окна.
            i = np.flatnonzero(w.buyer)
            j = i[:, None] + np.arange(MAX_PRICE)
            j = np.minimum(j, len(w.ids)-1)
            owners = np.asarray(w.buyer)
            valid = owners[i, None] == owners[j]
            scores = np.where(valid, s[i, None] + e[j] - s[0] - e[0], -np.inf)
            a, b = np.unravel_index(scores.argmax(), scores.shape)
            score = scores[a, b]
            if score > best.get(w.chat_id, (threshold, "NONE"))[0]:
                best[w.chat_id] = (score, w.extract(i[a], j[a, b]))
    if return_scores:
        return best
    return {key: value for key, (_, value) in best.items()}


def category_scores(rows, predictions, verbose=False):
    scores = {}
    for category in CATEGORIES:
        pairs = [(r["target"], predictions.get(r["chat_id"], "NONE"))
                 for r in rows if r["vertical"] == category]
        t = sum(y != "NONE" for y, _ in pairs)
        p = sum(x != "NONE" for _, x in pairs)
        c = sum(y == x != "NONE" for y, x in pairs)
        f1 = 2*c/(p+t) if p+t else 0.
        scores[category] = f1
        if verbose:
            print(f"{category}: C={c} P={p} T={t} F1={f1:.5f}")
    return scores


def evaluate(rows, predictions):
    scores = list(category_scores(rows, predictions, verbose=True).values())
    print(f"Macro-F1: {np.mean(scores):.5f}")
    return float(np.mean(scores))


def save(rows, predictions, path):
    assert len({r["chat_id"] for r in rows}) == len(rows)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        for r in rows:
            writer.writerow([r["chat_id"], predictions.get(r["chat_id"], "NONE")])
