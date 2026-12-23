"""Stage 1: Supervised Fine-Tuning (SFT) on expert HVAC trajectories (Paper §3.1)."""

import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

from src.utils.data import build_chat_messages, filter_expert_trajectories, load_jsonl
from src.utils.tracker import ExperimentTracker


class LossLoggerCallback(TrainerCallback):
    """Records train & eval loss at every logging step for loss-curve plotting."""

    def __init__(self, tracker: ExperimentTracker):
        self.tracker = tracker

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        if "loss" in logs or "eval_loss" in logs:
            self.tracker.log_loss(
                step=state.global_step,
                train_loss=logs.get("loss"),
                eval_loss=logs.get("eval_loss"),
                learning_rate=logs.get("learning_rate"),
                epoch=logs.get("epoch"),
            )


def _format_sft_dataset(records: List[Dict[str, Any]], tokenizer) -> Dataset:
    texts = []
    for rec in records:
        msgs = build_chat_messages(rec["conversations"])
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        texts.append({"text": text})
    return Dataset.from_list(texts)


def run_sft(cfg: Dict[str, Any], model_name: str | None = None) -> str:
    """Train the base SFT agent on positive expert HVAC trajectories.

    Returns the path to the saved LoRA adapter / checkpoint directory.
    """
    chosen_name = model_name or cfg["models"]["selected_base_model"]
    model_path = cfg["models"]["local"][chosen_name]
    sft_cfg = cfg["sft"]

    out_dir = Path(cfg["project"]["output_dir"]) / "sft" / chosen_name
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_records = filter_expert_trajectories(load_jsonl(cfg["data"]["train_path"]))
    eval_records = filter_expert_trajectories(load_jsonl(cfg["data"]["eval_path"]))

    train_ds = _format_sft_dataset(train_records, tokenizer)
    eval_ds = _format_sft_dataset(eval_records, tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16 if sft_cfg.get("bf16", True) else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    peft_config = None
    if sft_cfg.get("use_lora", True):
        peft_config = LoraConfig(
            r=sft_cfg["lora_r"],
            lora_alpha=sft_cfg["lora_alpha"],
            lora_dropout=sft_cfg["lora_dropout"],
            target_modules=sft_cfg["lora_target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )

    training_args = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=sft_cfg["epochs"],
        learning_rate=float(sft_cfg["learning_rate"]),
        per_device_train_batch_size=sft_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=sft_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=sft_cfg["gradient_accumulation_steps"],
        warmup_ratio=sft_cfg["warmup_ratio"],
        lr_scheduler_type=sft_cfg["lr_scheduler_type"],
        bf16=sft_cfg.get("bf16", True),
        logging_steps=sft_cfg["logging_steps"],
        eval_strategy="steps",
        eval_steps=sft_cfg["eval_steps"],
        save_steps=sft_cfg["save_steps"],
        save_total_limit=2,
        max_length=sft_cfg["max_seq_length"],
        dataset_text_field="text",
        report_to="none",
        seed=cfg["project"]["seed"],
    )

    with ExperimentTracker(
        run_name=f"sft_{chosen_name}",
        model_name=chosen_name,
        stage="sft",
        output_dir=str(out_dir),
        gpu_hourly_rate_usd=cfg["cost"]["gpu_hourly_rate_usd"],
    ) as tracker:
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tokenizer,
            peft_config=peft_config,
            callbacks=[LossLoggerCallback(tracker)],
        )
        trainer.train()
        final_dir = out_dir / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

        # Save raw trainer log history for plotting
        with open(out_dir / "trainer_log_history.json", "w", encoding="utf-8") as f:
            json.dump(trainer.state.log_history, f, indent=2)

    return str(out_dir / "final")
