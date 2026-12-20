"""Загрузка и проверка исходных весов."""
import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import hf_hub_download
from src.dataset import MODELS


def download(all_models=False):
    hashes = json.loads(Path(__file__).with_name("weights.json").read_text())
    repos = {"rubert-conversational": "DeepPavlov/rubert-base-cased-conversational"}
    if all_models:
        repos["rubert-tiny2"] = "cointegrated/rubert-tiny2"
    for name, repo in repos.items():
        folder = MODELS / name
        for filename, expected in hashes[name].items():
            path = folder / filename
            if not path.exists():
                hf_hub_download(repo, filename, local_dir=folder)
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Контрольная сумма не совпадает для {path}")
        print(name, "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    download(parser.parse_args().all)
