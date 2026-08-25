"""
Speech detection: Silero VAD, re-implemented on top of onnxruntime only
(no torch dependency in this code - see dependencies.py for how the model
file itself is obtained).
"""


class OnnxSileroVAD:
    """Minimal re-implementation of silero_vad's OnnxWrapper, without torch.

    The Silero model is a small streaming neural network: you feed it one
    512-sample audio chunk (32ms @ 16kHz) at a time, together with the
    hidden "state" from the previous chunk, and it returns a speech
    probability plus the updated state. A little bit of the previous
    chunk ("context") is also carried over so the model has continuity
    between chunks.
    """

    def __init__(self, model_path, sample_rate=16000):
        import onnxruntime as ort

        self.sr = sample_rate
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"], sess_options=opts)
        self.reset_states()

    def reset_states(self):
        """Clear the recurrent state (call before processing a new audio file)."""
        import numpy as np
        self._state = np.zeros((2, 1, 128), dtype="float32")
        self._context = np.zeros((1, 0), dtype="float32")

    def __call__(self, chunk):
        """Run one 512-sample chunk through the model, return speech probability (0-1)."""
        import numpy as np
        x = chunk.reshape(1, -1).astype("float32")
        context_size = 64
        if self._context.shape[1] == 0:
            self._context = np.zeros((1, context_size), dtype="float32")
        x = np.concatenate([self._context, x], axis=1)  # prepend context from previous chunk
        ort_inputs = {"input": x, "state": self._state, "sr": np.array(self.sr, dtype="int64")}
        out, state = self.session.run(None, ort_inputs)
        self._state = state
        self._context = x[:, -context_size:]  # keep tail of this chunk as context for the next one
        return float(out[0][0])


def get_speech_timestamps(audio, model, sample_rate=16000, threshold=0.5,
                           min_speech_duration_ms=400, min_silence_duration_ms=700,
                           speech_pad_ms=200, window_size_samples=512,
                           min_silence_at_max_speech=98):
    """Ported from silero_vad.utils_vad.get_speech_timestamps, torch-free.

    High level idea:
      1. Run the model over the whole audio, chunk by chunk, to get a
         speech probability per chunk.
      2. Walk through those probabilities: start a "speech" segment when
         probability rises above `threshold`, end it once it stays below
         a (lower) `neg_threshold` for at least `min_silence_duration_ms`.
      3. Drop segments shorter than `min_speech_duration_ms` (likely noise).
      4. Pad each kept segment by `speech_pad_ms` on both sides so words
         aren't clipped, without overlapping the next segment.
    """
    model.reset_states()
    min_speech_samples = sample_rate * min_speech_duration_ms / 1000
    speech_pad_samples = sample_rate * speech_pad_ms / 1000
    min_silence_samples = sample_rate * min_silence_duration_ms / 1000
    min_silence_samples_at_max_speech = sample_rate * min_silence_at_max_speech / 1000
    neg_threshold = max(threshold - 0.15, 0.01)

    # Step 1: get a speech probability for every audio chunk.
    audio_length_samples = len(audio)
    speech_probs = []
    for start in range(0, audio_length_samples, window_size_samples):
        chunk = audio[start:start + window_size_samples]
        if len(chunk) < window_size_samples:
            import numpy as np
            chunk = np.pad(chunk, (0, window_size_samples - len(chunk)))  # pad last, shorter chunk
        speech_probs.append(model(chunk))

    # Step 2: turn the per-chunk probabilities into a list of (start, end)
    # speech segments, in samples.
    triggered = False  # are we currently inside a speech segment?
    speeches = []
    current_speech = {}
    temp_end = 0
    prev_end = next_start = 0
    possible_ends = []

    for i, speech_prob in enumerate(speech_probs):
        cur_sample = window_size_samples * i

        if (speech_prob >= threshold) and temp_end:
            sil_dur = cur_sample - temp_end
            if sil_dur > min_silence_samples_at_max_speech:
                possible_ends.append((temp_end, sil_dur))
            temp_end = 0
            if next_start < prev_end:
                next_start = cur_sample

        if (speech_prob >= threshold) and not triggered:
            # Speech just started.
            triggered = True
            current_speech["start"] = cur_sample
            continue

        if (speech_prob < neg_threshold) and triggered:
            # Possible end of speech: track how long the silence lasts.
            if not temp_end:
                temp_end = cur_sample
            sil_dur_now = cur_sample - temp_end
            if sil_dur_now < min_silence_samples:
                continue  # silence too short so far, keep waiting
            else:
                # Silence lasted long enough: close the speech segment.
                current_speech["end"] = temp_end
                if (current_speech["end"] - current_speech["start"]) > min_speech_samples:
                    speeches.append(current_speech)
                current_speech = {}
                prev_end = next_start = temp_end = 0
                triggered = False
                possible_ends = []
                continue

    # Audio ended while still inside a speech segment: close it out.
    if current_speech and (audio_length_samples - current_speech["start"]) > min_speech_samples:
        current_speech["end"] = audio_length_samples
        speeches.append(current_speech)

    # Step 3: pad each segment, without overlapping its neighbours.
    for i, speech in enumerate(speeches):
        if i == 0:
            speech["start"] = int(max(0, speech["start"] - speech_pad_samples))
        if i != len(speeches) - 1:
            silence_duration = speeches[i + 1]["start"] - speech["end"]
            if silence_duration < 2 * speech_pad_samples:
                # Not enough silence for full padding on both sides: split it evenly.
                speech["end"] += int(silence_duration // 2)
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - silence_duration // 2))
            else:
                speech["end"] = int(min(audio_length_samples, speech["end"] + speech_pad_samples))
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - speech_pad_samples))
        else:
            speech["end"] = int(min(audio_length_samples, speech["end"] + speech_pad_samples))

    return [{"start": s["start"] / sample_rate, "end": s["end"] / sample_rate} for s in speeches]
