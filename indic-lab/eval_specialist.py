"""Specialist pipeline: IndicConformer (Kannada speech -> Kannada text)
then IndicTrans2 (Kannada text -> English). Same FLEURS clips as eval_fleurs.py,
so the results can be compared side by side with Gemma.

Usage:  uv run python eval_specialist.py
"""
import csv
import time

import librosa
import torch
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from IndicTransToolkit.processor import IndicProcessor
except ImportError:
    from IndicTransToolkit import IndicProcessor

ASR_ID = "ai4bharat/indic-conformer-600m-multilingual"  # speech -> text, 22 Indian languages
MT_ID = "ai4bharat/indictrans2-indic-en-dist-200M"       # Indian language text -> English
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def main() -> None:
    t0 = time.time()
    asr = AutoModel.from_pretrained(ASR_ID, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(MT_ID, trust_remote_code=True)
    mt = AutoModelForSeq2SeqLM.from_pretrained(MT_ID, trust_remote_code=True).to(DEVICE).eval()
    ip = IndicProcessor(inference=True)
    print(f"Models loaded in {time.time() - t0:.1f}s (translation on {DEVICE})")

    with open("samples/fleurs/manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for i, row in enumerate(rows, 1):
        audio, _ = librosa.load(row["file"], sr=16000, mono=True)
        wav = torch.from_numpy(audio).unsqueeze(0)  # shape [1, samples]

        t1 = time.time()
        kannada_text = asr(wav, "kn", "ctc")  # step 1: hear
        t2 = time.time()

        batch = ip.preprocess_batch([kannada_text], src_lang="kan_Knda", tgt_lang="eng_Latn")
        inputs = tokenizer(batch, padding="longest", truncation=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            # use_cache=False: the model's old code can't read the newer cache format
            generated = mt.generate(**inputs, max_length=256, num_beams=5, use_cache=False)
        english = tokenizer.batch_decode(generated, skip_special_tokens=True)
        english = ip.postprocess_batch(english, lang="eng_Latn")[0]  # step 2: translate
        t3 = time.time()

        print(f"\n[{i}] {row['file']}  (hear {t2 - t1:.1f}s + translate {t3 - t2:.1f}s)")
        print(f"  Kannada said  : {row['kannada']}")
        print(f"  Model heard   : {kannada_text}")
        print(f"  Reference     : {row['english_reference']}")
        print(f"  Specialist    : {english}")


if __name__ == "__main__":
    main()
