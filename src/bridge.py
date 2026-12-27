"""Cầu nối TẠM: mượn data / prompt / scorer của repo gốc để train được trước khi bạn viết xong.

Khi một module của bạn đã khớp bản gốc, đổi import tương ứng ở đây sang module đó
(ví dụ `from .data import make_folds`). writer.py và main.py không phải sửa gì.
"""
import importlib
import importlib.util
import os
import random
import sys
from pathlib import Path

ORIGINAL = Path(os.environ.get("VLSP_ORIGINAL", "D:/Misc/sample-project/vlsp"))


def _load_original():
    # nạp dưới tên "original" vì cả hai repo đều đặt tên package là "src"
    init = ORIGINAL / "src/__init__.py"
    if not init.exists():
        sys.exit(f"Không thấy repo gốc ở {ORIGINAL}. Hãy đặt biến môi trường VLSP_ORIGINAL.")
    spec = importlib.util.spec_from_file_location("original", init, submodule_search_locations=[str(init.parent)])
    package = importlib.util.module_from_spec(spec)
    sys.modules["original"] = package
    spec.loader.exec_module(package)


_load_original()
_data = importlib.import_module("original.data")
_prompts = importlib.import_module("original.reasoning.prompts")
_program = importlib.import_module("original.reasoning.program")

chat, encode, parse_response = _prompts.chat, _prompts.encode, _prompts.parse_response
score = _program.score


def fold_rows(fold):
    """(rows để train, rows held-out). fold=None: train trên toàn bộ, held-out rỗng."""
    records = _data.load_json(ORIGINAL / "VLSP/train.json")
    folds = _data.make_folds(records)
    cards = _data.load_chart_cards(ORIGINAL / "cards/train_cards.jsonl")
    train = [r for r in records if folds[r["qid"]] != fold]
    heldout = [r for r in records if folds[r["qid"]] == fold]
    return _prompts.build_rows(train, train, cards), _prompts.build_rows(heldout, train, cards)


def training_rows(rows, repeats):
    """Lặp dữ liệu `repeats` lần rồi xáo với seed cố định, giống main.py gốc."""
    out = rows * repeats
    random.Random(0).shuffle(out)
    return out
