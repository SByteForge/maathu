"""Maathu API: Kannada speech in, Kannada text + English translation out.

Run:   uv run uvicorn server:app --port 8000
Docs:  http://localhost:8000/docs
"""
import io
import time
from contextlib import asynccontextmanager

import librosa
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from IndicTransToolkit.processor import IndicProcessor
except ImportError:
    from IndicTransToolkit import IndicProcessor

ASR_ID = "ai4bharat/indic-conformer-600m-multilingual"
MT_ID = "ai4bharat/indictrans2-indic-en-dist-200M"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
SAMPLE_RATE = 16000
MAX_SECONDS = 30

models: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once when the server starts, not on every request."""
    t0 = time.time()
    models["asr"] = AutoModel.from_pretrained(ASR_ID, trust_remote_code=True)
    models["tokenizer"] = AutoTokenizer.from_pretrained(MT_ID, trust_remote_code=True)
    models["mt"] = AutoModelForSeq2SeqLM.from_pretrained(MT_ID, trust_remote_code=True).to(DEVICE).eval()
    models["ip"] = IndicProcessor(inference=True)
    print(f"Models loaded in {time.time() - t0:.1f}s on {DEVICE}")
    yield
    models.clear()


app = FastAPI(title="Maathu API", version="0.1.0", lifespan=lifespan)


def transcribe(wav: torch.Tensor) -> str:
    """Step 1: Kannada speech -> Kannada text."""
    return models["asr"](wav, "kn", "ctc")


def translate(kannada_text: str) -> str:
    """Step 2: Kannada text -> English text."""
    ip, tokenizer = models["ip"], models["tokenizer"]
    batch = ip.preprocess_batch([kannada_text], src_lang="kan_Knda", tgt_lang="eng_Latn")
    inputs = tokenizer(batch, padding="longest", truncation=True, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        # use_cache=False: the model's old code can't read the newer KV-cache format
        out = models["mt"].generate(**inputs, max_length=256, num_beams=5, use_cache=False)
    english = tokenizer.batch_decode(out, skip_special_tokens=True)
    return ip.postprocess_batch(english, lang="eng_Latn")[0]


@app.get("/health")
def health() -> dict:
    """Is the server up, and are the models ready?"""
    return {"status": "ok", "models_loaded": len(models) == 4, "device": DEVICE}


@app.post("/v1/translate-speech")
def translate_speech(audio: UploadFile = File(...)) -> dict:
    """Upload a WAV file of Kannada speech; get the transcript and English translation."""
    data = audio.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Audio file is empty.")
    try:
        samples, _ = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)
    except Exception:
        raise HTTPException(status_code=415, detail="Could not read audio. Send a WAV file.")
    if len(samples) > MAX_SECONDS * SAMPLE_RATE:
        raise HTTPException(status_code=413, detail=f"Audio longer than {MAX_SECONDS} seconds.")

    wav = torch.from_numpy(samples).unsqueeze(0)
    t0 = time.time()
    kannada = transcribe(wav)
    t1 = time.time()
    english = translate(kannada)
    t2 = time.time()

    return {
        "kannada": kannada,
        "english": english,
        "timings_ms": {"transcribe": round((t1 - t0) * 1000), "translate": round((t2 - t1) * 1000)},
    }
