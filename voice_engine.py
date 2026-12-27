"""ARHA - Thread-Safe Voice-to-Voice Engine."""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
from io import BytesIO


def transcribe_audio(audio_bytes: bytes, filename: str = "query.wav") -> str:
    """Convert recorded user audio into text using Groq Whisper API."""
    import chat_engine

    if not audio_bytes:
        raise ValueError("Audio input is empty.")

    client = chat_engine.get_groq_client()

    transcription = client.audio.transcriptions.create(
        file=(filename, audio_bytes),
        model="whisper-large-v3-turbo",
        response_format="text",
    )

    text = str(transcription).strip()
    if not text:
        raise ValueError("Could not detect speech in the audio.")
    return text


async def _edge_tts_bytes(text: str, voice: str) -> bytes:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice)
    audio_data = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_data.extend(chunk["data"])
    return bytes(audio_data)


def text_to_speech(text: str, lang: str = "hi") -> tuple[bytes, str]:
    """
    Convert AI text response into playable audio bytes.
    Returns (audio_bytes, mime_format).
    """
    cleaned = re.sub(r"[*#`>\[\]()_]", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        cleaned = "Slide explanation ready."

    spoken_text = cleaned[:1000]

    # Layer 1: Google TTS (Synchronous & reliable inside Streamlit threads)
    try:
        from gtts import gTTS

        tts = gTTS(text=spoken_text, lang=lang, slow=False)
        mp3_buffer = BytesIO()
        tts.write_to_fp(mp3_buffer)
        mp3_buffer.seek(0)
        data = mp3_buffer.read()
        if data and len(data) > 200:
            return data, "audio/mp3"
    except Exception as e1:
        print("gTTS failed:", e1)

    # Layer 2: Microsoft Edge Neural TTS
    try:
        voice = "hi-IN-SwaraNeural" if lang == "hi" else "en-IN-NeerjaNeural"
        loop = asyncio.new_event_loop()
        try:
            audio = loop.run_until_complete(_edge_tts_bytes(spoken_text, voice))
        finally:
            loop.close()
        if audio and len(audio) > 200:
            return audio, "audio/mp3"
    except Exception as e2:
        print("Edge-TTS failed:", e2)

    # Layer 3: Offline Windows SAPI5 TTS with COM thread initialization
    try:
        import pyttsx3
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            pass

        engine = pyttsx3.init()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        engine.save_to_file(spoken_text, tmp_path)
        engine.runAndWait()
        with open(tmp_path, "rb") as f:
            wav_data = f.read()
        os.remove(tmp_path)
        if wav_data and len(wav_data) > 200:
            return wav_data, "audio/wav"
    except Exception as e3:
        print("Offline TTS failed:", e3)

    raise RuntimeError("Could not generate audio from any TTS engine.")
