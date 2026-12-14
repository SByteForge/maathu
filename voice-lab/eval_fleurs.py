"""Run Gemma 4 on the FLEURS clips and show its translation next to the reference.

Usage:  uv run python eval_fleurs.py
"""
import csv
import time

import torch
from transformers import pipeline

MODEL_ID = "google/gemma-4-E2B-it"
PROMPT = "Translate this Kannada speech into English. Output only the English translation."


def clean(text: str) -> str:
    """Drop Gemma's end-of-turn marker and extra spaces."""
    return text.split("<turn|>")[0].strip()


def main() -> None:
    pipe = pipeline(task="any-to-any", model=MODEL_ID, device_map="mps", dtype=torch.bfloat16)
    with open("samples/fleurs/manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for i, row in enumerate(rows, 1):
        messages = [{"role": "user", "content": [
            {"type": "audio", "audio": row["file"]},
            {"type": "text", "text": PROMPT},
        ]}]
        t = time.time()
        out = pipe(messages, return_full_text=False, generate_kwargs={"max_new_tokens": 128})
        print(f"\n[{i}] {row['file']}  ({time.time() - t:.1f}s)")
        print(f"  Kannada said : {row['kannada']}")
        print(f"  Reference    : {row['english_reference']}")
        print(f"  Gemma        : {clean(out[0]['generated_text'])}")


if __name__ == "__main__":
    main()
