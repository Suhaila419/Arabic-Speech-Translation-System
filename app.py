
import io
import uuid
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    VitsModel,
)
from peft import PeftModel


app = FastAPI(title="Arabic Speech Translation API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
# -------------------------
# Device
# -------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"


# -------------------------
# Audio storage
# -------------------------
AUDIO_DIR = Path("generated_audio")
AUDIO_DIR.mkdir(exist_ok=True)


# -------------------------
# 1) Whisper + LoRA
# -------------------------
WHISPER_BASE = "openai/whisper-small"
LORA_PATH = "Sohaila-Elsayed/whisper-small-lora-arabic"

whisper_processor = WhisperProcessor.from_pretrained(
    WHISPER_BASE,
    language="arabic",
    task="transcribe"
)

whisper_base_model = WhisperForConditionalGeneration.from_pretrained(
    WHISPER_BASE
)

whisper_model = PeftModel.from_pretrained(
    whisper_base_model,
    LORA_PATH
)

whisper_model = whisper_model.to(device)
whisper_model.eval()


# -------------------------
# 2) NLLB Arabic -> English
# -------------------------
NLLB_NAME = "facebook/nllb-200-distilled-600M"

translator_tokenizer = AutoTokenizer.from_pretrained(NLLB_NAME)
translator_model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_NAME)

translator_model = translator_model.to(device)
translator_model.eval()

translator_tokenizer.src_lang = "arb_Arab"

ENGLISH_TOKEN_ID = translator_tokenizer.convert_tokens_to_ids(
    "eng_Latn"
)


# -------------------------
# 3) English Text -> Speech
# -------------------------
TTS_NAME = "facebook/mms-tts-eng"

tts_tokenizer = AutoTokenizer.from_pretrained(TTS_NAME)
tts_model = VitsModel.from_pretrained(TTS_NAME)

tts_model = tts_model.to(device)
tts_model.eval()


# -------------------------
# Arabic audio -> Arabic text
# -------------------------
def transcribe_arabic(audio_array: np.ndarray) -> str:

    inputs = whisper_processor(
        audio_array,
        sampling_rate=16000,
        return_tensors="pt"
    )

    input_features = inputs.input_features.to(device)

    with torch.no_grad():
        predicted_ids = whisper_model.generate(
            input_features,
            language="arabic",
            task="transcribe"
        )

    text = whisper_processor.batch_decode(
        predicted_ids,
        skip_special_tokens=True
    )[0]

    return text.strip()


# -------------------------
# Arabic text -> English text
# -------------------------
def translate_to_english(arabic_text: str) -> str:

    translator_tokenizer.src_lang = "arb_Arab"

    inputs = translator_tokenizer(
        arabic_text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)

    with torch.no_grad():
        generated_tokens = translator_model.generate(
            **inputs,
            forced_bos_token_id=ENGLISH_TOKEN_ID,
            max_length=512
        )

    english_text = translator_tokenizer.batch_decode(
        generated_tokens,
        skip_special_tokens=True
    )[0]

    return english_text.strip()


# -------------------------
# English text -> WAV file
# -------------------------
def english_to_audio_file(english_text: str) -> str:

    inputs = tts_tokenizer(
        english_text,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        output = tts_model(**inputs)

    waveform = output.waveform.squeeze().cpu().numpy()

    sample_rate = tts_model.config.sampling_rate

    audio_id = f"{uuid.uuid4().hex}.wav"

    audio_path = AUDIO_DIR / audio_id

    sf.write(
        str(audio_path),
        waveform,
        sample_rate,
        format="WAV"
    )

    return audio_id


# -------------------------
# Main API endpoint
# -------------------------
@app.post("/translate-audio")
async def translate_audio(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("audio/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an audio file."
        )

    try:
        audio_bytes = await file.read()

        if not audio_bytes:
            raise HTTPException(
                status_code=400,
                detail="Audio file is empty."
            )

        # Decode and resample audio
        audio_array, _ = librosa.load(
            io.BytesIO(audio_bytes),
            sr=16000,
            mono=True
        )

        audio_array = np.asarray(
            audio_array,
            dtype=np.float32
        )

        # Stage 1: Arabic audio -> Arabic text
        arabic_text = transcribe_arabic(audio_array)

        if not arabic_text:
            raise HTTPException(
                status_code=422,
                detail="Whisper could not recognize speech."
            )

        # Stage 2: Arabic text -> English translation
        english_text = translate_to_english(arabic_text)

        if not english_text:
            raise HTTPException(
                status_code=422,
                detail="Translation failed."
            )

        # Stage 3: English text -> WAV file
        audio_id = english_to_audio_file(english_text)

        # Build audio URL
        audio_url = f"/audio/{audio_id}"

        return {
            "arabic_text": arabic_text,
            "english_translation": english_text,
            "audio_url": audio_url
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# -------------------------
# Audio download endpoint
# -------------------------
@app.get("/audio/{audio_id}")
async def get_audio(audio_id: str):

    # Prevent path traversal
    if Path(audio_id).name != audio_id or not audio_id.endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Invalid audio ID."
        )

    audio_path = AUDIO_DIR / audio_id

    if not audio_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Audio file not found."
        )

    return FileResponse(
        path=str(audio_path),
        media_type="audio/wav",
        filename="english_translation.wav"
    )
