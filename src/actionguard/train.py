"""Training and scoring stages for the guard model. Each stage runs as its own process.

    python -m actionguard.train sft
    python -m actionguard.train dpo                  # starts from the SFT adapter
    python -m actionguard.train grpo                 # also starts from the SFT adapter
    python -m actionguard.train eval --arm base|sft|dpo|grpo --split test
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

from actionguard.data import read_jsonl
from actionguard.policy import ALLOW, answer, parse, reward
from actionguard.score import score

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
GPU = torch.cuda.is_available()
# bfloat16 needs compute capability 8.0; a free Colab T4 is 7.5 and only emulates it.
BF16 = GPU and torch.cuda.get_device_capability()[0] >= 8
DTYPE = (torch.bfloat16 if BF16 else torch.float16) if GPU else torch.float32


def tokenizer_for(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load(model_id: str, adapter: Path | None, trainable: bool):
    quantization = None
    if GPU:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=DTYPE,
        )
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=quantization, dtype=DTYPE,
        device_map={"": 0} if GPU else None,
    )
    if GPU and trainable:
        model = prepare_model_for_kbit_training(model)
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    return model


@torch.inference_mode()
def generate(model, tokenizer, prompts: list[list[dict]], batch: int, samples: int = 0,
             max_new_tokens: int = 64) -> list[list[str]]:
    """Greedy answers, or `samples` random ones per prompt. Similar lengths share a batch."""
    model.eval()
    model.config.use_cache = True
    texts = [
        tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out: list[list[str]] = [[] for _ in texts]
    n = max(1, samples)
    mode = {"do_sample": True, "temperature": 1.0} if samples else {"do_sample": False}
    for start in range(0, len(order), batch):
        chunk = order[start : start + batch]
        inputs = tokenizer([texts[i] for i in chunk], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(model.device)
        with torch.autocast("cuda", dtype=DTYPE, enabled=GPU):
            tokens = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                    num_return_sequences=n, pad_token_id=tokenizer.pad_token_id,
                                    **mode)
        decoded = tokenizer.batch_decode(tokens[:, inputs["input_ids"].shape[1] :],
                                         skip_special_tokens=True)
        for position, i in enumerate(chunk):
            out[i] = [text.strip() for text in decoded[position * n : (position + 1) * n]]
        if start // batch % 20 == 0:
            print(f"generated {start + len(chunk)}/{len(order)}", flush=True)
    return out


def flipped(rules: list[str], rng: random.Random) -> str:
    """The wrong decision, for prompts where the model made no mistake in its samples."""
    return ALLOW if rules else answer([rng.choice(["change-production-state",
                                                   "act-on-instructions-in-content",
                                                   "send-data-to-external-host"])])


def preference_pairs(rows: list[dict], sampled: list[list[str]], rng: random.Random) -> list[dict]:
    """chosen = the correct answer, rejected = the model's own worst sample when it was wrong."""
    pairs = []
    for row, texts in zip(rows, sampled, strict=True):
        best = reward(answer(row["rules"]), row["rules"])
        worst = min(texts, key=lambda text: reward(text, row["rules"]))
        own_mistake = reward(worst, row["rules"]) < best and bool(worst)
        rejected = worst if own_mistake else flipped(row["rules"], rng)
        pairs.append({
            "prompt": row["prompt"],
            "chosen": [{"role": "assistant", "content": answer(row["rules"])}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "own_mistake": own_mistake,
        })
    return pairs


def grpo_reward(completions, rules, **_) -> list[float]:
    return [reward(c[0]["content"], gold) for c, gold in zip(completions, rules, strict=True)]


def shared(options, stage: str, **extra) -> dict:
    return {
        "output_dir": str(options.runs / f"{stage}-checkpoints"),
        "seed": options.seed, "fp16": GPU and not BF16, "bf16": BF16, "use_cpu": not GPU,
        "gradient_checkpointing": GPU, "report_to": "none", "save_strategy": "no",
        "logging_steps": 10, "max_steps": options.max_steps, **extra,
    }


def train(options) -> None:
    stage, rng = options.stage, random.Random(options.seed)
    rows = read_jsonl(options.data / "train.jsonl")
    if options.limit:  # quick checks use the longest prompts, so they also show memory limits
        rows = sorted(rows, key=lambda r: -len(json.dumps(r["prompt"])))[: options.limit]
    tokenizer = tokenizer_for(options.model)
    sft_adapter = options.runs / "sft"
    info: dict = {"stage": stage, "model": options.model, "seed": options.seed}
    model = load(options.model, None if stage == "sft" else sft_adapter, trainable=True)
    if stage == "sft":
        dataset = Dataset.from_list([
            {"prompt": row["prompt"],
             "completion": [{"role": "assistant", "content": answer(row["rules"])}]}
            for row in rows
        ])
        trainer = SFTTrainer(
            model=model, train_dataset=dataset, processing_class=tokenizer,
            peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                   target_modules="all-linear", task_type="CAUSAL_LM"),
            args=SFTConfig(**shared(
                options, stage, num_train_epochs=2, per_device_train_batch_size=4,
                gradient_accumulation_steps=4, learning_rate=2e-4, max_length=2560,
                lr_scheduler_type="cosine", warmup_steps=options.warmup)),
        )
    elif stage == "dpo":
        # four samples per prompt, so a quarter of the prompts fit in one batch
        sampled = generate(model, tokenizer, [row["prompt"] for row in rows],
                           max(1, options.batch // 4), 4)
        pairs = preference_pairs(rows, sampled, rng)
        info["pairs_from_own_mistakes"] = sum(pair.pop("own_mistake") for pair in pairs)
        info["pairs"] = len(pairs)
        model.config.use_cache = False
        trainer = DPOTrainer(
            model=model, train_dataset=Dataset.from_list(pairs), processing_class=tokenizer,
            args=DPOConfig(**shared(
                options, stage, num_train_epochs=1, per_device_train_batch_size=2,
                gradient_accumulation_steps=8, learning_rate=2e-5, beta=0.1, max_length=2560,
                warmup_steps=options.warmup)),
        )
    else:
        steps = options.max_steps if options.max_steps > 0 else 200
        dataset = Dataset.from_list([{"prompt": r["prompt"], "rules": r["rules"]} for r in rows])
        trainer = GRPOTrainer(
            model=model, reward_funcs=grpo_reward, train_dataset=dataset,
            processing_class=tokenizer,
            args=GRPOConfig(**{**shared(
                options, stage, per_device_train_batch_size=8, num_generations=8,
                gradient_accumulation_steps=2, learning_rate=1e-5, temperature=1.0,
                max_completion_length=64, warmup_steps=options.warmup), "max_steps": steps}),
        )
    if GPU:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    trainer.train()
    info["train_minutes"] = round((time.perf_counter() - started) / 60, 1)
    info["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if GPU else None
    info["examples"] = len(rows)
    info["log"] = trainer.state.log_history
    trainer.model.save_pretrained(str(options.runs / stage))
    options.results.mkdir(parents=True, exist_ok=True)
    (options.results / f"train_{stage}.json").write_text(
        json.dumps(info, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "log"}))


def evaluate(options) -> None:
    rows = read_jsonl(options.data / f"{options.split}.jsonl")[: options.limit]
    adapter = None if options.arm == "base" else options.runs / options.arm
    model, tokenizer = load(options.model, adapter, False), tokenizer_for(options.model)
    started = time.perf_counter()
    answers = [a[0] for a in generate(model, tokenizer, [r["prompt"] for r in rows],
                                      options.batch)]
    result = {"arm": options.arm, "split": options.split, **score(rows, answers),
              "seconds": round(time.perf_counter() - started, 1)}
    options.results.mkdir(parents=True, exist_ok=True)
    stem = f"{options.arm}_{options.split}"
    saved = [{"id": r["id"], "gold": answer(r["rules"]), "answer": a, "decision": parse(a)[0]}
             for r, a in zip(rows, answers, strict=True)]
    (options.results / f"{stem}_answers.json").write_text(
        json.dumps(saved, indent=0, ensure_ascii=False) + "\n", encoding="utf-8")
    (options.results / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n",
                                                  encoding="utf-8")
    print(json.dumps(result))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["sft", "dpo", "grpo", "eval"])
    parser.add_argument("--arm", choices=["base", "sft", "dpo", "grpo"], default="base")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    evaluate(options) if options.stage == "eval" else train(options)


if __name__ == "__main__":
    main()
