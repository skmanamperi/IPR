"""Experiment tracker for GPU hours, wall-clock time, API tokens, and cost."""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch


@dataclass
class RunStats:
    run_name: str
    model_name: str
    stage: str  # "icl", "sft", "ipr_iter_1", etc.
    wall_time_sec: float = 0.0
    gpu_hours: float = 0.0
    gpu_cost_usd: float = 0.0
    peak_vram_gb: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    api_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)


class ExperimentTracker:
    """Context manager that measures GPU hours, VRAM, API token usage, and USD cost."""

    def __init__(
        self,
        run_name: str,
        model_name: str,
        stage: str,
        output_dir: str,
        gpu_hourly_rate_usd: float = 1.50,
        api_pricing: Optional[Dict[str, Dict[str, float]]] = None,
    ):
        self.stats = RunStats(run_name=run_name, model_name=model_name, stage=stage)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.gpu_hourly_rate_usd = gpu_hourly_rate_usd
        self.api_pricing = api_pricing or {}
        self._start_time: float = 0.0
        self._loss_log: List[Dict[str, Any]] = []

    def __enter__(self) -> "ExperimentTracker":
        self._start_time = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return self

    def add_tokens(self, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        self.stats.prompt_tokens += int(prompt_tokens)
        self.stats.completion_tokens += int(completion_tokens)

    def log_loss(self, step: int, train_loss: Optional[float] = None, eval_loss: Optional[float] = None, **kwargs: Any) -> None:
        entry = {"step": step, "train_loss": train_loss, "eval_loss": eval_loss, **kwargs}
        self._loss_log.append(entry)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        elapsed = time.perf_counter() - self._start_time
        self.stats.wall_time_sec = round(elapsed, 2)

        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        is_api_model = self.stats.model_name in self.api_pricing
        if num_gpus > 0 and not is_api_model:
            self.stats.gpu_hours = round((elapsed / 3600.0) * num_gpus, 6)
            self.stats.gpu_cost_usd = round(self.stats.gpu_hours * self.gpu_hourly_rate_usd, 4)
            self.stats.peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

        if is_api_model:
            rates = self.api_pricing[self.stats.model_name]
            in_cost = (self.stats.prompt_tokens / 1_000_000.0) * rates.get("input", 0.0)
            out_cost = (self.stats.completion_tokens / 1_000_000.0) * rates.get("output", 0.0)
            self.stats.api_cost_usd = round(in_cost + out_cost, 6)

        self.stats.total_cost_usd = round(self.stats.gpu_cost_usd + self.stats.api_cost_usd, 6)
        self.save()

    def save(self) -> None:
        stats_path = self.output_dir / f"{self.stats.run_name}_compute.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(asdict(self.stats), f, indent=2)

        if self._loss_log:
            loss_path = self.output_dir / f"{self.stats.run_name}_loss.jsonl"
            with open(loss_path, "w", encoding="utf-8") as f:
                for row in self._loss_log:
                    f.write(json.dumps(row) + "\n")
