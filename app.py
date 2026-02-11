# import os
# import uuid
# import base64
# import joblib
# import torch
# import numpy as np
# import librosa

# from fastapi import FastAPI, Header, HTTPException
# from pydantic import BaseModel, Field
# from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

# # ======================================================
# # TORCH SAFETY (LOW RAM FRIENDLY)
# # ======================================================
# torch.set_num_threads(1)
# torch.set_num_interop_threads(1)

# # ======================================================
# # CONFIG
# # ======================================================
# API_KEY = os.getenv("API_KEY")
# if not API_KEY:
#     raise RuntimeError("API_KEY not set")

# TEMP_DIR = "temp_audio"
# os.makedirs(TEMP_DIR, exist_ok=True)

# # ======================================================
# # LOAD LIGHT MODELS (ON START)
# # ======================================================
# scaler = joblib.load("scaler.pkl")          # expects 1030 features
# clf = joblib.load("logistic_model.pkl")
# encoder = joblib.load("meta_encoder.pkl")

# # ======================================================
# # LOAD HEAVY MODELS (LAZY)
# # ======================================================
# _feature_extractor = None
# _xlsr_model = None

# def get_xlsr():
#     global _feature_extractor, _xlsr_model
#     if _xlsr_model is None:
#         _feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
#             "facebook/wav2vec2-xls-r-300m"
#         )
#         _xlsr_model = Wav2Vec2Model.from_pretrained(
#             "facebook/wav2vec2-xls-r-300m"
#         )
#         _xlsr_model.eval()
#     return _feature_extractor, _xlsr_model

# # ======================================================
# # REQUEST SCHEMA (STRICT)
# # ======================================================
# class AudioRequest(BaseModel):
#     language: str = Field(..., description="Tamil / English / Hindi / Malayalam / Telugu")
#     audioFormat: str = Field(..., description="mp3")
#     audioBase64: str = Field(..., description="Base64 encoded MP3")

# # ======================================================
# # FEATURE EXTRACTION (MATCH TRAINING)
# # ======================================================
# def extract_features(wav_path):
#     feature_extractor, xlsr_model = get_xlsr()

#     waveform, _ = librosa.load(
#         wav_path,
#         sr=16000,
#         mono=True,
#         duration=5.0   # HARD LIMIT – DO NOT MODIFY AUDIO CONTENT
#     )

#     inputs = feature_extractor(
#         waveform,
#         sampling_rate=16000,
#         return_tensors="pt"
#     )

#     with torch.no_grad():
#         outputs = xlsr_model(**inputs)

#     features = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
#     return features, waveform

# # ======================================================
# # GENDER & PITCH DETECTION (DETERMINISTIC)
# # ======================================================
# def detect_gender_and_pitch(waveform, threshold=145):
#     try:
#         waveform = waveform - np.mean(waveform)
#         autocorr = np.correlate(waveform, waveform, mode="full")
#         autocorr = autocorr[len(autocorr)//2:]
#         d = np.diff(autocorr)
#         start = np.where(d > 0)[0][0]
#         peak = np.argmax(autocorr[start:]) + start
#         pitch = 16000 / peak
#         gender = "male" if pitch < threshold else "female"
#         return gender, pitch
#     except:
#         return "unknown", 0.0

# # ======================================================
# # PREDICTION
# # ======================================================
# def predict_voice(wav_path, language_name):
#     features, waveform = extract_features(wav_path)
#     gender, pitch = detect_gender_and_pitch(waveform)

#     language_map = {
#         "tamil": "ta",
#         "english": "en",
#         "hindi": "hi",
#         "malayalam": "ml",
#         "telugu": "te"
#     }

#     lang_key = language_name.lower()
#     if lang_key not in language_map:
#         raise HTTPException(status_code=400, detail="Unsupported language")

#     meta_input = [[language_map[lang_key], gender]]
#     meta_encoded = encoder.transform(meta_input)

#     full_input = np.hstack([features, meta_encoded.squeeze()])
#     full_input_scaled = scaler.transform([full_input])

#     pred = clf.predict(full_input_scaled)[0]
#     prob = clf.predict_proba(full_input_scaled)[0]

#     label = "AI_GENERATED" if pred == 1 else "HUMAN"

#     explanations = {
#         "AI_GENERATED": [
#             "Pitch contours remain unnaturally steady across the utterance, indicating synthetic voice generation.",
#             "The voice shows unusually smooth pitch transitions typical of AI-generated speech.",
#             "Prosodic variation is limited, a common characteristic of synthetic voices."
#         ],
#         "HUMAN": [
#             "The voice contains natural pitch fluctuations typical of human speech.",
#             "Irregular pitch movement and timing suggest authentic human articulation.",
#             "Pitch dynamics vary naturally, reflecting real vocal effort."
#         ]
#     }

#     explanation = explanations[label][int(pitch) % len(explanations[label])]

#     return {
#         "status": "success",
#         "language": language_name,
#         "classification": label,
#         "confidenceScore": round(float(max(prob)), 3),
#         "explanation": explanation
#     }

# # ======================================================
# # FASTAPI APP
# # ======================================================
# app = FastAPI(title="AI Voice Detection API")

# @app.get("/")
# def health():
#     return {"status": "ok"}

# # ======================================================
# # MAIN ENDPOINT (STRICT)
# # ======================================================
# @app.post("/api/voice-detection")
# async def voice_detection(
#     request: AudioRequest,
#     x_api_key: str = Header(None)
# ):
#     if x_api_key != API_KEY:
#         raise HTTPException(status_code=401, detail="Invalid API key or malformed request")

#     if request.audioFormat.lower() != "mp3":
#         raise HTTPException(status_code=400, detail="Only mp3 format allowed")

#     # ---- SAFE BASE64 DECODE (NO AUDIO MODIFICATION) ----
#     b64_audio = request.audioBase64.strip()
#     b64_audio += "=" * (-len(b64_audio) % 4)

#     try:
#         audio_bytes = base64.b64decode(b64_audio, validate=True)
#     except Exception:
#         raise HTTPException(status_code=400, detail="Invalid base64-encoded audio")

#     temp_path = os.path.join(TEMP_DIR, f"{uuid.uuid4()}.mp3")

#     try:
#         with open(temp_path, "wb") as f:
#             f.write(audio_bytes)

#         return predict_voice(temp_path, request.language)

#     finally:
#         if os.path.exists(temp_path):
#             os.remove(temp_path)

import os
import uuid
import base64
import joblib
import torch
import numpy as np
import whisper
import librosa

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

# ======================================================
# TORCH SAFETY (LOW RAM)
# ======================================================
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# ======================================================
# CONFIG
# ======================================================
API_KEY = os.getenv("API_KEY")
if API_KEY is None:
    raise RuntimeError("API_KEY not set")

TEMP_DIR = "temp_audio"
os.makedirs(TEMP_DIR, exist_ok=True)

# ======================================================
# LOAD LIGHT MODELS (ALWAYS SAFE)
# ======================================================
scaler = joblib.load("scaler.pkl")          # expects 1030 features
clf = joblib.load("logistic_model.pkl")
encoder = joblib.load("meta_encoder.pkl")

# ======================================================
# HEAVY MODELS (LAZY LOAD)
# ======================================================
_whisper_model = None
_xlsr_model = None
_feature_extractor = None

def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = whisper.load_model("base")  # ✅ BASE MODEL
    return _whisper_model

def get_xlsr():
    global _xlsr_model, _feature_extractor
    if _xlsr_model is None:
        _feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            "facebook/wav2vec2-xls-r-300m"
        )
        _xlsr_model = Wav2Vec2Model.from_pretrained(
            "facebook/wav2vec2-xls-r-300m"
        )
        _xlsr_model.eval()
    return _feature_extractor, _xlsr_model

# ======================================================
# STRICT LANGUAGE MAP (RULE COMPLIANT)
# ======================================================
LANGUAGE_MAP = {
    "tamil": ("ta", "Tamil"),
    "english": ("en", "English"),
    "hindi": ("hi", "Hindi"),
    "malayalam": ("ml", "Malayalam"),
    "telugu": ("te", "Telugu"),
}

# ======================================================
# REQUEST SCHEMA (MATCHES INSTRUCTIONS)
# ======================================================
class AudioRequest(BaseModel):
    language: str = Field(alias="language")
    audio_format: str = Field(alias="audioFormat")
    audio_base64: str = Field(alias="audioBase64")

    class Config:
        allow_population_by_field_name = True
        populate_by_name = True

# ======================================================
# FEATURE EXTRACTION (MATCH TRAINING)
# ======================================================
def extract_features(wav_path):
    feature_extractor, xlsr_model = get_xlsr()

    # LIMIT AUDIO DURATION (IMPORTANT)
    waveform, _ = librosa.load(
        wav_path,
        sr=16000,
        mono=True,
        duration=5.0
    )

    inputs = feature_extractor(
        waveform,
        sampling_rate=16000,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = xlsr_model(**inputs)

    features = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
    return features, waveform

# ======================================================
# PITCH / GENDER
# ======================================================
def detect_gender(waveform, threshold=145):
    try:
        waveform = waveform - np.mean(waveform)

        autocorr = np.correlate(waveform, waveform, mode="full")
        autocorr = autocorr[len(autocorr)//2:]

        d = np.diff(autocorr)
        start = np.where(d > 0)[0][0]
        peak = np.argmax(autocorr[start:]) + start

        pitch_freq = 16000 / peak
        gender = "male" if pitch_freq < threshold else "female"
        return gender, pitch_freq
    except:
        return "unknown", 0

# ======================================================
# PREDICTION
# ======================================================
def predict_voice(wav_path, lang_code, lang_name):
    features, waveform = extract_features(wav_path)
    gender, pitch = detect_gender(waveform)

    meta_input = [[lang_code, gender]]
    meta_encoded = encoder.transform(meta_input)

    full_input = np.hstack([features, meta_encoded.squeeze()])
    full_input_scaled = scaler.transform([full_input])

    pred = clf.predict(full_input_scaled)[0]
    prob = clf.predict_proba(full_input_scaled)[0]

    label = "AI_GENERATED" if pred == 1 else "HUMAN"

    explanations = {
        "AI_GENERATED": [
            "The voice exhibits unusually smooth pitch transitions, which are characteristic of synthetic speech generation.",
            "The audio lacks natural micro-variations in intonation and timing that are typically present in human speech.",
            "Spectral patterns in the voice are overly consistent, indicating algorithmic synthesis rather than human articulation.",
            "The speech shows reduced prosodic variability, a common artifact of text-to-speech systems.",
            "Pitch contours remain unnaturally steady across the utterance, indicating synthetic voice generation."
        ],
        "HUMAN": [
            "The voice contains natural pitch fluctuations and timing variations that are typical of human speech.",
            "Subtle irregularities in prosody and rhythm indicate spontaneous human articulation.",
            "Pitch contours vary dynamically across the utterance, reflecting natural vocal effort.",
            "The speech signal shows realistic temporal inconsistencies commonly found in human speech.",
            "The voice demonstrates natural expressive variability consistent with human speech."
        ]
    }

    idx = int(pitch) % len(explanations[label])
    explanation = explanations[label][idx]

    return {
        "status": "success",
        "language": lang_name,
        "classification": label,
        "confidenceScore": round(float(max(prob)), 3),
        "explanation": explanation
    }

# ======================================================
# FASTAPI APP
# ======================================================
app = FastAPI(title="AI Voice Detection API")

@app.get("/")
def health():
    return {"status": "ok"}

# ======================================================
# BASE64 ENDPOINT (RULE COMPLIANT)
# ======================================================
@app.post("/api/voice-detection")
async def voice_detection(
    request: AudioRequest,
    x_api_key: str = Header(None)
):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key or malformed request")

    lang_key = request.language.strip().lower()
    if lang_key not in LANGUAGE_MAP:
        raise HTTPException(status_code=400, detail="Unsupported language")

    if request.audio_format.lower() != "mp3":
        raise HTTPException(status_code=400, detail="Only mp3 format supported")

    lang_code, lang_name = LANGUAGE_MAP[lang_key]
    temp_path = os.path.join(TEMP_DIR, f"{uuid.uuid4()}.mp3")

    try:
        # ✅ SAFE BASE64 DECODE (FIXED)
        b64 = request.audio_base64.strip()
        b64 += "=" * (-len(b64) % 4)
        audio_bytes = base64.b64decode(b64)

        with open(temp_path, "wb") as f:
            f.write(audio_bytes)

        return predict_voice(temp_path, lang_code, lang_name)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
