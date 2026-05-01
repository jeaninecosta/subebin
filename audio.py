"""Geração de áudio binaural + ambient em chunks (baixo uso de RAM)."""
import numpy as np
from scipy.signal import butter, lfilter
import soundfile as sf
import tempfile, os
from pydub import AudioSegment
from config import SAMPLE_RATE

CHUNK = SAMPLE_RATE * 15  # processa 15s por vez


def _butter_filter(data, cutoff, btype, order=4):
    nyq = 0.5 * SAMPLE_RATE
    if btype == 'band':
        normal = [c / nyq for c in cutoff]
    else:
        normal = cutoff / nyq
    b, a = butter(order, normal, btype=btype, analog=False)
    return lfilter(b, a, data)


def _white_noise(n):
    return np.random.randn(n).astype(np.float32)


def _brown_noise(n):
    white = np.random.randn(n).astype(np.float32)
    brown = np.cumsum(white)
    brown -= brown.mean()
    peak = np.max(np.abs(brown))
    return (brown / peak) if peak > 0 else brown


def _ambient_chunk(tipo, n):
    """Gera n amostras de som ambiente."""
    if tipo == "rumble":
        noise = _brown_noise(n)
        low = _butter_filter(noise, np.array(300.0), 'low')
        mid = _butter_filter(noise, np.array([200.0, 500.0]), 'band') * 0.4
        return (low * 0.6 + mid) * 0.55

    elif tipo == "chuva":
        white = _white_noise(n)
        high = _butter_filter(white, np.array([1200.0, 4000.0]), 'band') * 0.45
        low = _brown_noise(n)
        rumble = _butter_filter(low, np.array(200.0), 'low') * 0.2
        return (high + rumble) * 0.42

    elif tipo == "vento":
        white = _white_noise(n)
        wind = _butter_filter(white, np.array(1800.0), 'high') * 0.35
        whistle = _butter_filter(_white_noise(n), np.array([700.0, 1100.0]), 'band') * 0.12
        return (wind + whistle) * 0.38

    return _white_noise(n) * 0.1


def _binaural_chunk(base_freq, beat_freq, offset, n):
    """Gera n amostras de binaural. offset = sample inicial (para fase contínua)."""
    t = (np.arange(n) + offset) / SAMPLE_RATE
    left = np.sin(2 * np.pi * base_freq * t).astype(np.float32)
    right = np.sin(2 * np.pi * (base_freq + beat_freq) * t).astype(np.float32)
    return left, right


def _loop_subliminal(sub_mono, total_samples):
    """Repete o áudio subliminal até preencher total_samples."""
    reps = (total_samples // len(sub_mono)) + 1
    return np.tile(sub_mono, reps)[:total_samples]


def gerar_audio(categoria, duracao_min, modo, output_path, sub_mono=None):
    """
    Gera arquivo MP3 com binaural + ambient + subliminal opcional.
    Gera em WAV temporário (chunks) e converte para MP3 320kbps.
    """
    total_samples = SAMPLE_RATE * duracao_min * 60
    bin_gain = 0.16 if base_freq_ok(categoria["base_freq"]) else 0.08
    amb_gain = 1.0

    sub_loop = None
    if modo == "subliminal" and sub_mono is not None:
        sub_loop = _loop_subliminal(sub_mono, total_samples)

    # Gera em WAV temporário para depois converter
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = tmp.name
    tmp.close()

    try:
        with sf.SoundFile(tmp_path, 'w', SAMPLE_RATE, 2, 'PCM_16') as f:
            offset = 0
            while offset < total_samples:
                n = min(CHUNK, total_samples - offset)

                bl, br = _binaural_chunk(
                    categoria["base_freq"], categoria["beat_freq"], offset, n
                )
                amb = _ambient_chunk(categoria["ambient"], n)

                left = bl * bin_gain + amb * amb_gain
                right = br * bin_gain + amb * amb_gain

                if sub_loop is not None:
                    seg = sub_loop[offset:offset + n]
                    from config import VOLUME_SUBLIMINAL
                    left += seg * VOLUME_SUBLIMINAL
                    right += seg * VOLUME_SUBLIMINAL

                peak = max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6)
                if peak > 0.95:
                    left /= peak / 0.95
                    right /= peak / 0.95

                f.write(np.column_stack([left, right]))
                offset += n

        # Converte WAV → MP3 320kbps
        AudioSegment.from_wav(tmp_path).export(
            output_path, format="mp3", bitrate="320k"
        )
        print(f"  ✓ {output_path}")

    finally:
        os.unlink(tmp_path)


def base_freq_ok(freq):
    """Frequências > 600 Hz precisam de binaural mais suave."""
    return freq <= 600
