"""Train một seed, rồi chấm trên fold held-out.

python -m src.main FOLD SEED [REPEATS]    FOLD = 0..4 hoặc all; REPEATS = số epoch, mặc định 3
python -m src.main smoke                  chạy thử vài phút: train 4 bước trên các mẫu dài nhất, nạp lại, sinh 2 câu
"""
import json
import shutil
import sys
import time
from pathlib import Path

import unsloth  # noqa: F401  # phải nạp trước transformers

from .bridge import fold_rows, score, training_rows
from .writer import load, predict, train

RUNS = Path("runs")


def smoke():
    run_dir = Path("/tmp/vlsp_smoke")  # không ghi lên Drive
    shutil.rmtree(run_dir, ignore_errors=True)
    rows, heldout = fold_rows(0)
    # mẫu dài nhất: nếu các mẫu này không tràn VRAM thì cả tập cũng không
    longest = sorted(rows, key=lambda r: -len(r["prompt"]))[:32]
    manifest = train(longest, run_dir, seed=0, save_every=1000, max_steps=4)
    model, tokenizer = load(run_dir / "final_adapter")
    start = time.time()
    preds = predict(model, tokenizer, heldout[:2], run_dir / "predictions.jsonl")
    per_question = (time.time() - start) / 2
    print(score(preds, heldout[:2]))

    chars = sum(len(r["prompt"]) for r in rows) * 3
    speed = sum(len(r["prompt"]) for r in longest) / manifest["train_metrics"]["train_runtime"]
    print(f"\nVRAM cao nhất: {manifest['peak_vram_gb']} GB trên {manifest['gpu']}")
    print(f"Ước lượng fold 0, 3 epoch: train ~{chars / speed / 3600:.1f} giờ, chấm ~{per_question * len(heldout) / 3600:.1f} giờ")
    print("SMOKE OK", flush=True)


def main():
    fold_name, seed = sys.argv[1], int(sys.argv[2])
    repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    fold = None if fold_name == "all" else int(fold_name)
    run_dir = RUNS / f"sft_x{repeats}nf4_r32/seed{seed}/fold_{fold_name}"

    rows, heldout = fold_rows(fold)
    train_rows = training_rows(rows, repeats)
    print(f"train {len(train_rows)} ({len(rows)} x{repeats}) / held-out {len(heldout)}", flush=True)

    if (run_dir / "manifest.json").exists():
        print("đã train xong từ trước, bỏ qua bước train", flush=True)
    else:
        train(train_rows, run_dir, seed, save_every=60)
    if heldout:
        model, tokenizer = load(run_dir / "final_adapter")
        preds = predict(model, tokenizer, heldout, run_dir / "predictions.jsonl")
        metrics = {"seed": seed, "fold": fold, **score(preds, heldout)}
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(metrics, flush=True)
    print("RUN OK", flush=True)


if __name__ == "__main__":
    smoke() if sys.argv[1] == "smoke" else main()
