"""
Audio extraction/loading (ffmpeg + wav I/O).

The only I/O adapter needed before running VAD: pull a mono 16kHz PCM
track out of the source video file, then load it as a numpy float array.
"""

import subprocess
import wave


def extract_mono_audio(source_path, out_wav_path, sample_rate=16000, start_s=None, duration_s=None):
    """Extract (optionally trimmed) mono audio from `source_path` to a wav
    file. If start_s/duration_s are given, only that range is extracted."""
    cmd = ["ffmpeg", "-y", "-nostdin"]
    if start_s is not None:
        cmd += ["-ss", str(start_s)]
    cmd += ["-i", source_path]
    if duration_s is not None:
        cmd += ["-t", str(duration_s)]
    cmd += ["-vn", "-ac", "1", "-ar", str(sample_rate), "-acodec", "pcm_s16le", out_wav_path]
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
