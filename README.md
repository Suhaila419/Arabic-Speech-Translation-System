# Arabic Speech Translation System 

##  Project Overview

The **Arabic Speech Translation System** is an AI-powered application that converts Arabic speech into English text and generates English audio from the translated text.

The system provides a complete Speech-to-Text, Machine Translation, and Text-to-Speech pipeline, allowing users to upload an Arabic audio file and receive its transcription, English translation, and corresponding spoken English audio.

The main goal of this project is to make Arabic speech more accessible to English-speaking audiences through an integrated AI solution.

## ⚙️ How It Works

The system consists of three main stages:

1. **Arabic Speech Recognition (Speech-to-Text)**
   - Uses a fine-tuned Whisper Small model with LoRA (Low-Rank Adaptation).
   - Converts uploaded Arabic audio into Arabic text.
   - Fine-tuned using the Common Voice 18 Arabic dataset.

2. **Machine Translation (Arabic-to-English)**
   - Uses `facebook/nllb-200-distilled-600M`.
   - Translates the recognized Arabic text into English.

3. **English Speech Generation (Text-to-Speech)**
   - Uses `facebook/mms-tts-eng`.
   - Converts the English translation into natural-sounding English audio.

##  System Workflow

```text
Arabic Audio Upload
        |
        ▼
  Whisper Small + LoRA
        |
        ▼
  Arabic Transcription
        |
        ▼
  NLLB-200 Translation
        |
        ▼
  English Translation
        |
        ▼
  MMS Text-to-Speech
        |
        ▼
  Generated English Audio
```

##  Technologies Used

### Artificial Intelligence & Deep Learning
- Python
- PyTorch
- Hugging Face Transformers
- Whisper Small
- LoRA / PEFT
- NLLB-200
- MMS Text-to-Speech

### Backend
- FastAPI
- Uvicorn
- Librosa
- SoundFile
- NumPy

### Frontend
- React
- TypeScript
- Vite

##  Main Features

- Upload Arabic audio files.
- Automatically transcribe Arabic speech into text.
- Translate Arabic transcription into English.
- Generate English speech from the translated text.
- Listen to the generated audio directly through the application.
- REST API integration between the frontend and backend.

##  API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/translate-audio` | Upload Arabic audio and receive transcription, translation, and generated audio ID. |
| GET | `/audio/{audio_id}` | Retrieve the generated English audio file. |

### Example API Response

```json
{
  "arabic_text": "الألمانية ليست لغة سهلة",
  "english_translation": "German is not an easy language.",
  "audio_url": "/audio/generated_audio_id.wav"
}
```

## 🎯 Project Goal

This project demonstrates the integration of multiple AI models into a practical end-to-end application, combining speech recognition, neural machine translation, and speech synthesis to build an Arabic-to-English speech translation solution.
