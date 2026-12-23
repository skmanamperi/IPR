"""Unified inference backends for local HuggingFace LLMs and OpenAI GPT-5.x models."""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from dotenv import load_dotenv


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class BaseBackend:
    """Common interface so local and API models use identical evaluation settings."""

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_new_tokens: int = 256,
    ) -> GenerationResult:
        raise NotImplementedError

    def close(self) -> None:
        pass


class LocalHFBackend(BaseBackend):
    """Loads local instruction-tuned models (Qwen2.5, Llama-3.2, Mistral) or LoRA adapters."""

    def __init__(
        self,
        model_path: str,
        adapter_path: Optional[str] = None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )

        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)

        self.model.eval()

    @torch.inference_mode()
    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_new_tokens: int = 256,
    ) -> GenerationResult:
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        prompt_len = inputs["input_ids"].shape[1]

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temperature <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        output_ids = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = output_ids[0][prompt_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return GenerationResult(
            text=text,
            prompt_tokens=int(prompt_len),
            completion_tokens=int(new_tokens.shape[0]),
        )

    def close(self) -> None:
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class OpenAIBackend(BaseBackend):
    """OpenAI API backend restricted to GPT-5.x models (e.g., gpt-5.4, gpt-5.5)."""

    def __init__(self, model_name: str):
        if "gpt-4" in model_name.lower():
            raise ValueError(f"GPT-4 models are disabled by project policy; got {model_name}")
        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY not found. Copy hvac_agent/.env.example to hvac_agent/.env "
                "and set OPENAI_API_KEY=sk-..."
            )
        from openai import OpenAI

        self.model_name = model_name
        self.client = OpenAI(api_key=api_key)

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_new_tokens: int = 256,
    ) -> GenerationResult:
        from openai import BadRequestError

        # GPT-5.x reasoning tokens count toward max_completion_tokens; give headroom
        token_budget = max(max_new_tokens, 1024)
        for attempt in range(2):
            kwargs = {
                "model": self.model_name,
                "messages": messages,
                "max_completion_tokens": token_budget,
            }
            if temperature > 0.0:
                kwargs["temperature"] = temperature
            try:
                resp = self.client.chat.completions.create(**kwargs)
                text = (resp.choices[0].message.content or "").strip()
                usage = resp.usage
                return GenerationResult(
                    text=text,
                    prompt_tokens=int(usage.prompt_tokens) if usage else 0,
                    completion_tokens=int(usage.completion_tokens) if usage else 0,
                )
            except BadRequestError as e:
                err_str = str(e)
                if "max_tokens" in err_str and attempt == 0:
                    token_budget = max(token_budget * 2, 2048)
                    continue
                if "invalid_prompt" in err_str or "usage policy" in err_str:
                    print(f"[Warn] OpenAI safety filter flagged prompt on {self.model_name}; skipping step.")
                    return GenerationResult(text="", prompt_tokens=0, completion_tokens=0)
                raise


def create_backend(
    model_name: str,
    cfg: Dict,
    adapter_path: Optional[str] = None,
) -> BaseBackend:
    """Factory that resolves a model name from config.yaml to a local or OpenAI backend."""
    local_models = cfg.get("models", {}).get("local", {})
    if model_name in local_models:
        return LocalHFBackend(local_models[model_name], adapter_path=adapter_path)
    if model_name in cfg.get("models", {}).get("openai", []):
        return OpenAIBackend(model_name)
    # Also allow passing a direct local path
    if os.path.exists(model_name):
        return LocalHFBackend(model_name, adapter_path=adapter_path)
    raise ValueError(f"Unknown model '{model_name}'. Check configs/config.yaml.")
