"""Alert beep as an in-memory WAV (played in the browser; no audio files needed)."""
import io
import wave

import numpy as np


def beep_wav(freq=880, ms=350, repeats=2, sr=22050) -> bytes:
    t = np.linspace(0, ms / 1000, int(sr * ms / 1000), endpoint=False)
    tone = (np.sin(2 * np.pi * freq * t) * np.hanning(t.size) * 0.6)
    gap = np.zeros(int(sr * 0.08))
    sig = np.concatenate([np.concatenate([tone, gap]) for _ in range(repeats)])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((sig * 32767).astype(np.int16).tobytes())
    return buf.getvalue()
