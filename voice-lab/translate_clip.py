"""Maathu voice-lab: give Gemma 4 an audio clip, get an English translation.

Usage:  uv run python translate_clip.py samples/*.wav   (one or more files)
"""
import sys
import time

import torch

from transformers import pipeline

MODEL_ID = "google/gemma-4-E2B-it"  # smallest Gemma 4; fits an 18 GB Mac
PROMPT = (
    "Translate this speech into English. "
    "The speaker may mix Kannada, Hindi and English. "
    "Output only the English translation."
)


def main() -> None:
    audio_paths = sys.argv[1:]

    t0 = time.time()
    # Load the whole model onto the Mac GPU ("mps"). device_map="auto" was
    # offloading part of it to disk, which makes every step painfully slow.
    pipe = pipeline(task="any-to-any", model=MODEL_ID, device_map="mps", dtype=torch.bfloat16)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    for audio_path in audio_paths:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": audio_path},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        t1 = time.time()
        out = pipe(messages, return_full_text=False, generate_kwargs={"max_new_tokens": 128})
        print(f"\n{audio_path}")
        print(f"  Translation: {out[0]['generated_text'].split('<turn|>')[0].strip()}")
        print(f"  Took {time.time() - t1:.1f}s")

if __name__ == "__main__":
    main()
