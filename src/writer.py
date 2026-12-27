"""QLoRA cho Qwen3.5-4B: train, nạp lại, sinh program. Siêu tham số giữ đúng bản gốc."""
import gc
import json

import peft
import torch
import transformers

from .bridge import chat, encode, parse_response

NAME, REVISION = "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
STOP_IDS = [248046, 248044]  # <|im_end|>, <|endoftext|>
MAX_LENGTH = 8192


def last_complete_checkpoint(run_dir):
    """Checkpoint mới nhất đã ghi xong. trainer_state.json được ghi sau cùng, nên thiếu nó là ghi dở."""
    done = [p.parent for p in run_dir.glob("checkpoint-*/trainer_state.json") if p.stat().st_size > 0]
    return str(max(done, key=lambda p: int(p.name.split("-")[1]))) if done else None


def train(rows, run_dir, seed, save_every, max_steps=-1):
    import datasets
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel

    run_dir.mkdir(parents=True, exist_ok=True)

    # QLoRA: base 4-bit (NF4) đóng băng, chỉ học hai ma trận LoRA nhỏ ở phần ngôn ngữ
    model, processor = FastVisionModel.from_pretrained(
        model_name=NAME, revision=REVISION, max_seq_length=MAX_LENGTH,
        load_in_4bit=True, use_gradient_checkpointing="unsloth")
    tokenizer = getattr(processor, "tokenizer", processor)
    model = FastVisionModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        r=32, lora_alpha=64, lora_dropout=0.0, bias="none", random_state=0)

    # label -100 (prompt) -> mask 0: loss chỉ tính trên token của program
    dataset = []
    for row in rows:
        x = encode(row, tokenizer)
        if len(x["input_ids"]) <= MAX_LENGTH:
            dataset.append({"input_ids": x["input_ids"], "completion_mask": [int(t != -100) for t in x["labels"]]})
    tokens = sum(len(d["input_ids"]) for d in dataset)
    print(f"train rows {len(dataset)}, bỏ {len(rows) - len(dataset)} dòng dài hơn {MAX_LENGTH} token, tổng {tokens} token", flush=True)

    FastVisionModel.for_training(model)
    args = SFTConfig(
        output_dir=str(run_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=1,  # dữ liệu đã được lặp sẵn `repeats` lần
        max_steps=max_steps,
        learning_rate=2e-4,
        warmup_steps=5,
        lr_scheduler_type="cosine",
        weight_decay=0.001,
        optim="adamw_8bit",
        logging_steps=5,
        save_steps=save_every,
        save_total_limit=2,
        bf16=True,
        max_length=MAX_LENGTH,
        completion_only_loss=True,
        report_to="none",
        seed=seed,
    )
    trainer = SFTTrainer(model=model, processing_class=tokenizer,
                         train_dataset=datasets.Dataset.from_list(dataset), args=args)
    resume = last_complete_checkpoint(run_dir)
    print("train tiếp từ", resume or "đầu", flush=True)
    result = trainer.train(resume_from_checkpoint=resume)

    model.save_pretrained(str(run_dir / "final_adapter"))
    tokenizer.save_pretrained(run_dir / "final_adapter")
    manifest = {"seed": seed, "init_seed": 0, "nf4": True, "rank": 32, "learning_rate": 2e-4,
                "train_rows": len(dataset), "train_tokens": tokens, "optimizer_steps": trainer.state.global_step,
                "resumed_from": resume, "train_metrics": result.metrics, "gpu": torch.cuda.get_device_name(0),
                "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1e9, 1),
                "transformers": transformers.__version__, "peft": peft.__version__}
    (run_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1) + "\n")
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")  # ghi cuối: có file này = train xong
    print(manifest, flush=True)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return manifest


def load(adapter):
    quant = transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        NAME, revision=REVISION, quantization_config=quant, dtype=torch.bfloat16,
        device_map={"": torch.cuda.current_device()}, attn_implementation="sdpa")
    model.generation_config.eos_token_id = STOP_IDS
    tokenizer = transformers.AutoTokenizer.from_pretrained(NAME, revision=REVISION)
    return peft.PeftModel.from_pretrained(model, adapter), tokenizer


def predict(model, tokenizer, rows, out_path):
    """Sinh greedy từng câu, ghi ngay từng dòng để bị ngắt thì chạy tiếp được."""
    preds = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:  # dòng cuối ghi dở khi bị ngắt
                continue
            preds[item["qid"]] = item
        out_path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds.values()), encoding="utf-8")
    model.eval()
    for i, row in enumerate(rows, start=1):
        if row["qid"] in preds:
            continue
        inputs = tokenizer(chat(tokenizer, row["prompt"]), return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        response = tokenizer.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        preds[row["qid"]] = {"qid": row["qid"], "response": response, "program": parse_response(response)}
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(preds[row["qid"]], ensure_ascii=False) + "\n")
        if i % 20 == 0 or i == len(rows):
            print(f"[{i}/{len(rows)}]", flush=True)
    return preds
