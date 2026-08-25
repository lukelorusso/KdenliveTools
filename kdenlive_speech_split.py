#!/usr/bin/env python3
"""
kdenlive_speech_split.py

Split the main video/audio clip of a Kdenlive project into many smaller
clips, keeping only the parts where someone is talking (voice activity
detection), placed back-to-back on the timeline (silence removed, ripple
style).

Usage:
    python3 kdenlive_speech_split.py /path/to/project.kdenlive

This file is a thin, backward-compatible entry point: it just calls into
the `kdenlivespeechsplit` package (in this same directory), which contains
the actual implementation split into small, single-purpose modules:
  - dependencies.py    : checks required tools/libraries are installed
  - timecode.py         : frame/timecode conversions
  - kdenlive_project.py : Kdenlive/MLT XML domain model + editing
  - audio.py             : ffmpeg/wav I/O
  - vad.py               : Silero VAD inference (onnxruntime, torch-free)
  - pipeline.py          : orchestrates the steps above
  - cli.py                : argument parsing + entry point (see main() below)

Running this script (`python3 kdenlive_speech_split.py ...`) behaves
exactly the same as before the code was split up - only the internal
organization changed. See README.md for requirements and usage details.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kdenlivespeechsplit.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
