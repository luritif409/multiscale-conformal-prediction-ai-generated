"""Single-text scoring using the same formulas as scoring.py, with models reused.

These are additive inference wrappers. The existing experiment/scoring code is
untouched; log-rank and likelihood share one causal LM forward pass.
"""
from __future__ import annotations

import threading
import time


class LiveLM:
    def __init__(self, model_id: str, device: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id).to(device).eval()
        self.lock = threading.Lock()

    def score(self, text: str, max_tokens: int) -> dict[str, tuple[float, int, float]]:
        start = time.perf_counter()
        torch = self.torch
        with self.lock, torch.inference_mode():
            ids = self.tokenizer(text, truncation=True, max_length=max_tokens,
                                 return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            if ids.shape[1] < 2:
                raise ValueError("Teks harus memiliki sedikitnya dua token pada model bahasa")
            logits = self.model(ids).logits[:, :-1, :]
            targets = ids[:, 1:]
            logp = torch.log_softmax(logits, dim=-1)
            selected = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            likelihood = float(selected.mean().item())
            target_logits = logits.gather(-1, targets.unsqueeze(-1))
            rank = (logits > target_logits).sum(-1).float() + 1
            logrank = float(-torch.log(rank).mean().item())
            length = int(ids.shape[1])
        elapsed = (time.perf_counter() - start) * 1000
        return {"likelihood": (likelihood, length, elapsed),
                "logrank": (logrank, length, elapsed)}


class LiveBinoculars:
    def __init__(self, observer: str, performer: str, max_tokens: int,
                 use_bfloat16: bool):
        from binoculars import Binoculars
        self.detector = Binoculars(observer_name_or_path=observer,
                                   performer_name_or_path=performer,
                                   max_token_observed=max_tokens,
                                   use_bfloat16=use_bfloat16)
        self.lock = threading.Lock()

    def score(self, text: str, max_tokens: int) -> tuple[float, int, float]:
        start = time.perf_counter()
        with self.lock:
            length = len(self.detector.tokenizer(text, truncation=True,
                                                max_length=max_tokens,
                                                add_special_tokens=True).input_ids)
            if length < 2:
                raise ValueError("Teks harus memiliki sedikitnya dua token pada Binoculars")
            raw = float(self.detector.compute_score(text))
        return -raw, length, (time.perf_counter() - start) * 1000
