"""
Audio extraction/loading (ffmpeg + wav I/O).

The only I/O adapter needed before running VAD: pull a mono 16kHz PCM
track out of the source video file, then load it as a numpy float array.
"""

import subprocess
import wave


def extract_mono_audio(source_path, out_wav_path, sample_rate=16000):
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-i", source_path,
        "-vn", "-ac", "1", "-ar", str(sample_rate), "-acodec", "pcm_s16le",
        out_wav_path,
    ]
    subprocess.run(
        cmd, check=True, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def read_wave_mono16(path, sample_rate=16000):
    import numpy as np

    with wave.open(path, "rb") as wf:
        assert wf.getframerate() == sample_rate
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="int16").astype("float32") / 32768.0
