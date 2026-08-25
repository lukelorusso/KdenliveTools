"""
kdenlivespeechsplit - implementation package for kdenlive_speech_split.py

Layout (clean-architecture-ish, kept to a handful of modules):
  - dependencies.py   : checks required tools/libs are installed
  - timecode.py        : pure frame/timecode math (no I/O)
  - kdenlive_project.py: Kdenlive/MLT XML domain model + editing
  - audio.py            : ffmpeg/wav I/O (extracting audio from video)
  - vad.py              : Silero VAD inference (onnxruntime, torch-free)
  - pipeline.py         : orchestrates the steps above into one workflow
  - cli.py              : argument parsing + program entry point

Nothing outside this package should need to reach into more than one of
these modules at a time; `pipeline.py` is the only place that wires them
all together.
"""
