"""Score question and passage pairs with the official BGE cross-encoder."""

from collections.abc import Sequence
from pathlib import Path
import math

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_ID = "BAAI/bge-reranker-v2-m3"
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
WEIGHTS_SHA256 = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"
TOKENIZER_SHA256 = "69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15"


class CrossEncoder:
    def __init__(self, model_dir: Path, device: torch.device, *, max_length=1024, batch_size=8):
        if max_length < 1 or batch_size < 1:
            raise ValueError("Use a positive max_length and batch_size.")
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, use_fast=True, local_files_only=True, trust_remote_code=False,
        )
        if max_length > self.tokenizer.model_max_length:
            raise ValueError("max_length exceeds the tokenizer's supported input length.")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, dtype=self.dtype, use_safetensors=True,
            local_files_only=True, trust_remote_code=False,
        ).to(device).eval()
        if self.model.config.num_labels != 1:
            raise ValueError("Expected one relevance logit per query–passage pair.")

    @torch.inference_mode()
    def score(self, question: str, passages: Sequence[str]):
        scored = []
        for start in range(0, len(passages), self.batch_size):
            batch = passages[start:start + self.batch_size]
            queries = [question] * len(batch)
            inputs = self.tokenizer(
                queries, list(batch), padding=False, truncation=False,
                return_attention_mask=False, verbose=False,
            )
            original_lengths = [len(ids) for ids in inputs["input_ids"]]
            if max(original_lengths) > self.max_length:
                inputs = self.tokenizer(
                    queries, list(batch), padding=False, truncation="longest_first",
                    max_length=self.max_length, return_attention_mask=False,
                )
            used_lengths = [len(ids) for ids in inputs["input_ids"]]
            encoded = self.tokenizer.pad(inputs, padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**encoded, return_dict=True).logits.flatten().float().cpu().tolist()
            for logit, original, used in zip(logits, original_lengths, used_lengths, strict=True):
                if not math.isfinite(logit) or used > self.max_length:
                    raise ValueError("Invalid reranker logit or input length.")
                scored.append({
                    "score": logit, "input_tokens": original, "used_tokens": used,
                    "truncated": used < original,
                })
        return scored

    def rerank(self, question, hits, top_k=5):
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        scoring = self.score(question, [hit["chunk"]["text"] for hit in hits])
        rescored = [
            {**hit, **item, "rrf_rank": rank, "rrf_score": hit["score"]}
            for rank, (hit, item) in enumerate(zip(hits, scoring, strict=True), 1)
        ]
        # Stable sorting preserves upstream order when scores tie.
        return sorted(rescored, key=lambda hit: -hit["score"])[:top_k]
