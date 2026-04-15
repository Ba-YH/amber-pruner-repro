"""
Evaluation utilities for benchmarking Amber Pruner on downstream tasks.
"""

import torch
import json
from typing import Dict, Optional
from pathlib import Path


def load_model_and_tokenizer(model_name_or_path: str, device: str = "cuda"):
    """Load HuggingFace model and tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def get_calibration_dataloader(
    tokenizer,
    dataset_name: str = "boolq",
    num_samples: int = 50,
    max_length: int = 512,
    batch_size: int = 1,
):
    """Create a calibration dataloader (BoolQ by default, as in the paper)."""
    from datasets import load_dataset
    from torch.utils.data import DataLoader

    if dataset_name == "boolq":
        dataset = load_dataset("google/boolq", split="train")
        texts = [
            f"Question: {item['question']}\nPassage: {item['passage']}\nAnswer:"
            for item in dataset.select(range(min(num_samples, len(dataset))))
        ]
    else:
        raise ValueError(f"Unsupported calibration dataset: {dataset_name}")

    encodings = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, encodings):
            self.encodings = encodings

        def __len__(self):
            return self.encodings["input_ids"].shape[0]

        def __getitem__(self, idx):
            return {k: v[idx] for k, v in self.encodings.items()}

    dataset = SimpleDataset(encodings)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def save_results(results: Dict, output_path: str):
    """Save evaluation results to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Results saved to {path}")
