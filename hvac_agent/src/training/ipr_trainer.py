"""Stage 3: IPR Mixture Trajectory Optimization (Paper §3.3, Eq. 7-10).

Implements the exact combined loss from "Watch Every Step!":
    L = L_o-DPO + L_s-DPO + alpha_sft * L_SFT
using TRL 1.5's DPOTrainer with `rpo_alpha` (which adds the SFT NLL loss on
chosen trajectories directly to the DPO objective, matching Eq. 10 & fastchat's
`dpo_with_sft_loss`).
"""

import json
from pathlib import Path
from typing import Any, Dict

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from src.training.sft_trainer import LossLoggerCallback
from src.utils.data import load_jsonl
from src.utils.tracker import ExperimentTracker


def run_ipr_iteration(
    cfg: Dict[str, Any],
    base_model_name: str,
    prev_adapter_path: str,
    pairs_jsonl_path: str,
    iteration: int = 1,
) -> str:
    """Run one iteration of IPR Mixture Trajectory Optimization."""
    ipr_cfg = cfg["ipr"]
    model_path = cfg["models"]["local"][base_model_name]

    out_dir = Path(cfg["project"]["output_dir"]) / "ipr" / base_model_name / f"iter_{iteration}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_pairs = load_jsonl(pairs_jsonl_path)
    ds = Dataset.from_list([
        {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
        for r in raw_pairs
    ])
    split_ds = ds.train_test_split(test_size=0.1, seed=cfg["project"]["seed"])

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, prev_adapter_path, is_trainable=True)

    # TRL's rpo_alpha adds alpha * NLL(chosen) to the DPO loss -> Eq. (10) in IPR paper
    dpo_args = DPOConfig(
        output_dir=str(out_dir),
        beta=float(ipr_cfg["beta"]),
        rpo_alpha=float(ipr_cfg.get("sft_loss_weight", 1.0)),
        num_train_epochs=ipr_cfg["epochs_per_iter"],
        learning_rate=float(ipr_cfg["learning_rate"]),
        per_device_train_batch_size=ipr_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=ipr_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=ipr_cfg["gradient_accumulation_steps"],
        max_length=ipr_cfg["max_length"],
        max_prompt_length=ipr_cfg["max_prompt_length"],
        bf16=True,
        logging_steps=ipr_cfg["logging_steps"],
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        seed=cfg["project"]["seed"],
    )

    with ExperimentTracker(
        run_name=f"ipr_iter{iteration}_{base_model_name}",
        model_name=base_model_name,
        stage=f"ipr_iter_{iteration}",
        output_dir=str(out_dir),
        gpu_hourly_rate_usd=cfg["cost"]["gpu_hourly_rate_usd"],
    ) as tracker:
        trainer = DPOTrainer(
            model=model,
            ref_model=None,  # PEFT adapter automatically uses base weights as pi_ref
            args=dpo_args,
            train_dataset=split_ds["train"],
            eval_dataset=split_ds["test"],
            processing_class=tokenizer,
            callbacks=[LossLoggerCallback(tracker)],
        )
        trainer.train()
        final_dir = out_dir / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

        with open(out_dir / "trainer_log_history.json", "w", encoding="utf-8") as f:
            json.dump(trainer.state.log_history, f, indent=2)

    return str(out_dir / "final")
