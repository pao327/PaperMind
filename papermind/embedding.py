"""The official BGE-M3 encoder's dense CLS path."""

from pathlib import Path

import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


MODEL_ID = "BAAI/bge-m3"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
WEIGHT_SHA256 = "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
TOKENIZER_SHA256 = "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08"
MAX_TOKENS = 8192
DIMENSION = 1024


class DenseEncoder:
    def __init__(self, model_dir: Path, device: torch.device):
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, use_fast=True, local_files_only=True, trust_remote_code=False
        )
        self.tokenizer.padding_side = "right"
        self.model = AutoModel.from_pretrained(
            model_dir, dtype=self.dtype, local_files_only=True, trust_remote_code=False
        ).to(device).eval()
        if self.model.config.hidden_size != DIMENSION:
            raise ValueError(f"Unexpected BGE-M3 dimension: {self.model.config.hidden_size}")

    def tokenize(self, texts):
        return self.tokenizer(
            texts, add_special_tokens=True, padding=False, truncation=False,
            return_attention_mask=False, return_token_type_ids=False,
            verbose=False,
        )["input_ids"]

    @torch.inference_mode()
    def encode(self, token_rows, batch_size):
        if batch_size < 1 or not token_rows:
            raise ValueError("A positive batch size and at least one input are required.")
        if any(not 0 < len(row) <= MAX_TOKENS for row in token_rows):
            raise ValueError(f"An input is empty or exceeds {MAX_TOKENS} BGE-M3 tokens.")

        # Pad only inside each batch. Reuse the counted IDs without truncation.
        batches = []
        for start in range(0, len(token_rows), batch_size):
            inputs = self.tokenizer.pad(
                {"input_ids": token_rows[start:start + batch_size]},
                padding=True, return_attention_mask=True, return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**inputs, return_dict=True).last_hidden_state
            batches.append(hidden[:, 0].float().cpu().numpy())

        vectors = np.ascontiguousarray(np.concatenate(batches), dtype=np.float32)
        if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Encoder produced a non-finite or zero vector.")
        faiss.normalize_L2(vectors)
        return vectors
