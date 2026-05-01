"""Geração de áudio TTS via ElevenLabs para subliminals."""
import os
import json
import numpy as np
import requests
import soundfile as sf
import io
from config import SAMPLE_RATE

ELEVENLABS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")  # Rachel (padrão)


def carregar_affirmations(categoria_id):
    path = f"affirmations/{categoria_id}.json"
    if not os.path.exists(path):
        print(f"  ⚠ Affirmações não encontradas: {path}")
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return " ... ".join(data["affirmations"])


def gerar_tts(texto):
    """Chama ElevenLabs e retorna numpy array mono float32."""
    api_key = os.getenv("ELEVENLABS_API_KEY")
    if not api_key:
        raise ValueError("ELEVENLABS_API_KEY não definida no .env")

    url = ELEVENLABS_URL.format(voice_id=VOICE_ID)
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": texto,
        "model_id": "eleven_multilingual_v2",
        "voice_settings": {"stability": 0.75, "similarity_boost": 0.75},
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()

    # Converte MP3 → numpy mono float32 usando soundfile + pydub
    try:
        from pydub import AudioSegment
        audio = AudioSegment.from_mp3(io.BytesIO(resp.content))
        audio = audio.set_frame_rate(SAMPLE_RATE).set_channels(1)
        samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
        samples /= 32768.0
        return samples
    except Exception as e:
        raise RuntimeError(f"Erro ao converter TTS: {e}")


def obter_subliminal(categoria_id):
    """Carrega cache se existir, senão gera via API."""
    cache_path = f"affirmations/{categoria_id}_tts.npy"
    if os.path.exists(cache_path):
        print(f"  ↩ TTS em cache: {cache_path}")
        return np.load(cache_path)

    texto = carregar_affirmations(categoria_id)
    if texto is None:
        return None

    print(f"  🎙 Gerando TTS via ElevenLabs: {categoria_id}...")
    samples = gerar_tts(texto)
    np.save(cache_path, samples)
    print(f"  ✓ TTS salvo em cache")
    return samples
