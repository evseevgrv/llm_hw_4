import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, set_seed
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer

from common import GROUP, LIMIT, MODEL, REVISION, RUNS, SEED, TASKS, TEMPERATURE
from common import prompt, tokenizer, training_rows, write_json
from score import is_correct


def accuracy_reward(completions, answer, **kwargs):
    return [float(is_correct(text, gold)) for text, gold in zip(completions, answer, strict=True)]


def train(name):
    set_seed(SEED)
    tok = tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    lora = LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules="all-linear",
        lora_dropout=0.0, bias="none", revision=REVISION,
    )
    settings = dict(
        output_dir=str(RUNS / name), num_train_epochs=1, seed=SEED, data_seed=SEED,
        fp16=True, bf16=False, gradient_checkpointing=False, optim="adamw_torch",
        lr_scheduler_type="constant", weight_decay=0.0, max_grad_norm=1.0,
        logging_steps=1, save_strategy="no", report_to="none", disable_tqdm=True,
    )
    if name == "grpo":
        data = Dataset.from_list([{"prompt": prompt(tok, row["question"]), "answer": row["answer"]}
                                  for row in training_rows()])
        config = GRPOConfig(
            **settings, learning_rate=5e-6, per_device_train_batch_size=4,
            gradient_accumulation_steps=4, num_generations=GROUP, max_completion_length=LIMIT,
            temperature=TEMPERATURE, top_p=1.0, top_k=0, beta=0.0, loss_type="grpo",
            scale_rewards="group", remove_unused_columns=False, shuffle_dataset=False,
        )
        trainer = GRPOTrainer(
            model=model, args=config, train_dataset=data, processing_class=tok,
            peft_config=lora, reward_funcs=accuracy_reward,
        )
    else:
        data = Dataset.from_list(json.loads((RUNS / "pairs.json").read_text(encoding="utf-8")))
        config = DPOConfig(
            **settings, learning_rate=1e-5, per_device_train_batch_size=2,
            gradient_accumulation_steps=2, beta=0.1 if name == "dpo" else 0.3,
            loss_type="sigmoid", max_length=None,
        )
        trainer = DPOTrainer(
            model=model, args=config, train_dataset=data, processing_class=tok, peft_config=lora,
        )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    minutes = (perf_counter() - start) / 60
    history = trainer.state.log_history
    if name == "grpo":
        steps = [r for r in history if "reward" in r]
        generations = len(steps) * config.generation_batch_size
        assert generations == TASKS * GROUP
    else:
        generations = json.loads((RUNS / "sampling.json").read_text())["generations"]
    trainer.model.save_pretrained(Path("adapters") / name)
    write_json(RUNS / f"{name}_log.json", history)
    write_json(RUNS / f"{name}.json", {
        "generations": generations, "train_minutes": minutes, "steps": trainer.state.global_step,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "gpu": torch.cuda.get_device_name(), "beta": config.beta,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["dpo", "dpo_beta", "grpo"])
    train(parser.parse_args().name)
