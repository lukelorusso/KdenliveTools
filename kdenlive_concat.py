#!/usr/bin/env python3
"""
kdenlive_concat.py

Concatenate every clip on every track of a Kdenlive project back-to-back
(blanks removed), keeping clips in their original order and on their
original track, with the sole goal of leaving a never-empty timeline.

Usage:
    python3 kdenlive_concat.py /path/to/project.kdenlive

This file is a thin entry point: it just calls into the `kdenlivetools`
package (in this same directory), reusing the same timeline-flattening
and track-write-back machinery as kdenlive_speech_split.py, minus the
speech-detection step:
  - kdenlive_project.py : Kdenlive/MLT XML helpers (fps, duration patching)
  - timeline.py          : flattens tracks, removes blanks, keeps clips in sync
  - concat.py            : orchestrates the two steps above (no VAD/ffmpeg needed)
  - concat_cli.py        : argument parsing + entry point (see main() below)

See README.md for requirements and usage details.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kdenlivetools.concat_cli import main  # noqa: E402

if __name__ == "__main__":
    main()
