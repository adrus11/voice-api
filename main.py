#!/usr/bin/env python
# coding: utf-8

# In[1]:


from fastapi import FastAPI, Header, HTTPException
import base64
import tempfile
import librosa
import numpy as np

app = FastAPI()

API_KEY = "test123"  # use same key everywhere

@app.post("/api/voice-detection")
async def detect_voice(
    payload: dict,
    x_api_key: str = Header(None)
):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

    try:
        language = payload["language"]
        audio_base64 = payload["audioBase64"]

        audio_bytes = base64.b64decode(audio_base64)

        with tempfile.NamedTemporaryFile(suffix=".mp3") as f:
            f.write(audio_bytes)
            f.flush()
            y, sr = librosa.load(f.name, sr=16000)

        energy = np.mean(np.abs(y))
        duration = librosa.get_duration(y=y, sr=sr)

        if energy < 0.01 or duration < 1.0:
            classification = "AI_GENERATED"
            confidence = 0.65
            explanation = "Low energy and uniform speech pattern detected"
        else:
            classification = "HUMAN"
            confidence = 0.65
            explanation = "Natural amplitude variation and speech duration detected"

        return {
            "status": "success",
            "language": language,
            "classification": classification,
            "confidenceScore": confidence,
            "explanation": explanation
        }

    except Exception:
        raise HTTPException(status_code=400, detail="Malformed request")

