"""Обучение трёх RuBERT Conversational с разными seed для гибридного решения."""
import argparse
import csv
import random
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup

from src.model import BATCH, DEVICE, OUT, SEED, batches, category_scores, forward, predict, save
from src.dataset import MODELS, clean_train, prepare, read

SOURCE = MODELS / "rubert-conversational"
DEST = OUT / "conversational-7"
EPOCHS = 7
LR = 2e-5


def update(model, batch, optimizer, scaler, token_budget):
    optimizer.zero_grad(set_to_none=True)
    # При длинных репликах делим группу, сохраняя один шаг оптимизатора на 32 окна.
    length = (max(len(w.ids) for w in batch) + 7) // 8 * 8
    chunk = max(1, token_budget // length)
    total = 0.
    for pos in range(0, len(batch), chunk):
        part = batch[pos:pos + chunk]
        start, end = forward(model, part)
        labels = torch.tensor([w.label for w in part], device=DEVICE)
        ce = torch.nn.functional.cross_entropy
        loss = (ce(start, labels[:, 0], reduction="sum") +
                ce(end, labels[:, 1], reduction="sum")) / (2 * len(batch))
        scaler.scale(loss).backward()
        total += loss.detach()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    scaler.step(optimizer)
    scaler.update()
    return total


def train_seed(seed, tokens, epochs, probe=False):
    dest = DEST if seed == 42 else OUT / "conversational-ensemble" / str(seed)
    torch.set_num_threads(4)
    random.seed(seed)
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
    assert tokenizer.is_fast and tokenizer.pad_token_id == 0
    model, info = AutoModelForQuestionAnswering.from_pretrained(
        SOURCE, local_files_only=True, weights_only=True, output_loading_info=True)
    assert not [k for k in info["missing_keys"] if not k.startswith("qa_outputs.")], info
    model.bert.embeddings.word_embeddings.requires_grad_(False)
    model.to(DEVICE)
    print(DEVICE, "parameters", sum(p.numel() for p in model.parameters()),
          "trainable", sum(p.numel() for p in model.parameters() if p.requires_grad))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=LR, fused=DEVICE == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda", init_scale=1024)
    if probe:
        model.train()
        for n in (64, 256, 96, 128, 256):
            batch = [SimpleNamespace(ids=[101]+[134]*(n-2)+[102], label=(3, 5))] * BATCH
            start = perf_counter()
            loss = update(model, batch, optimizer, scaler, tokens)
            print(n, float(loss), round(perf_counter()-start, 3), "s, MiB",
                  torch.cuda.max_memory_allocated()//2**20, torch.cuda.max_memory_reserved()//2**20)
        return
    val = read("val")
    rows = clean_train(read("train"), val)
    services = {r["chat_id"] for r in rows if r["vertical"] == "Services"}
    windows = prepare(rows, tokenizer, training=True)
    validation = prepare(val, tokenizer)
    extra = [w for w in windows if w.chat_id in services and w.label != (0, 0)]
    groups = batches(sorted(windows + extra * 2, key=lambda w: len(w.ids)))
    print("extra x2", len(extra), "steps per epoch", len(groups))
    steps = len(groups)*EPOCHS
    schedule = get_linear_schedule_with_warmup(optimizer, steps//10, steps)
    dest.mkdir(exist_ok=True, parents=True)
    best = -1.
    for epoch in range(1, epochs+1):
        model.train()
        random.shuffle(groups)
        total = 0.
        started = perf_counter()
        for step, batch in enumerate(groups, 1):
            total += update(model, batch, optimizer, scaler, tokens)
            schedule.step()
            if step % 100 == 0 or step == len(groups):
                print(f"epoch {epoch}, {step}/{len(groups)}, loss {total.item()/step:.4f}, "
                      f"{perf_counter()-started:.1f}s", flush=True)
        elapsed = perf_counter()-started
        optimizer.zero_grad(set_to_none=True)
        preds = predict(model, validation, threshold=0.)
        regular = category_scores(val, preds, verbose=True)
        macro = mean(regular.values())
        save(val, preds, dest / f"val_epoch_{epoch}.csv")
        record = dict(epoch=epoch, train_loss=total.item()/len(groups), seconds=elapsed,
                      next_lr=schedule.get_last_lr()[0], **regular, macro=macro)
        with (dest / "metrics.csv").open("w" if epoch == 1 else "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=record)
            if epoch == 1:
                writer.writeheader()
            writer.writerow(record)
        best = max(best, macro)
        if epoch == 5:
            folder = dest / "best" if seed == 42 else dest
            model.save_pretrained(folder)
            tokenizer.save_pretrained(folder)
            (folder / "epoch.txt").write_text(str(epoch), encoding="utf-8")
        print(f"Seed {seed}, epoch {epoch}, macro={macro:.5f}, best={best:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=2560)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--research", action="store_true", help="Оценить также эпохи 6 и 7 у seed 42")
    args = parser.parse_args()
    for seed in (SEED, 123, 2026):
        # Во всех случаях расписание рассчитано на семь эпох. Для ансамбля берём пятую.
        train_seed(seed, args.tokens, EPOCHS if args.research and seed == SEED else 5, args.probe)
        if args.probe:
            break
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
