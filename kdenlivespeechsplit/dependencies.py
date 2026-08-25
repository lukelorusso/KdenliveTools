"""
Dependency checks.

Verifies that the external tools/libraries this script needs are actually
available, and reports a clear, actionable warning instead of a stack trace
if something is missing.
"""

import os
import shutil
import sys


def find_bundled_model():
    """Locate silero_vad.onnx inside an installed 'silero-vad' pip package.

    Returns the path, or None if the package (or the file inside it) isn't
    installed. We only need this one data file from the package - the
    inference code in vad.py is a hand-written, torch-free replacement for
    the rest of the package.
    """
    try:
        import silero_vad
    except ImportError:
        return None
    model_path = os.path.join(os.path.dirname(silero_vad.__file__), "data", "silero_vad.onnx")
    return model_path if os.path.isfile(model_path) else None


def check_dependencies():
    """Check required external tools / python libs.

    Returns model_path (str) if everything is OK, or None (after printing a
    warning) otherwise.
    """
    problems = []

    if shutil.which("ffmpeg") is None:
        problems.append("- 'ffmpeg' executable not found in PATH (install with your package manager).")
    if shutil.which("ffprobe") is None:
        problems.append("- 'ffprobe' executable not found in PATH (usually bundled with ffmpeg).")

    try:
        import numpy  # noqa: F401
    except ImportError:
        problems.append("- Python package 'numpy' is missing (pip install numpy).")

    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        problems.append("- Python package 'onnxruntime' is missing (pip install onnxruntime).")

    model_path = find_bundled_model()
    if model_path is None:
        problems.append(
            "- Python package 'silero-vad' is missing (or its model file couldn't be found).\n"
            "  Install it with: pip install silero-vad==6.2.1\n"
            "  See the 'Requirements' section of README.md for details."
        )

    if problems:
        print("WARNING: missing dependencies detected, cannot continue.", file=sys.stderr)
        print("See README.md ('Requirements' section) for setup instructions.\n", file=sys.stderr)
        for p in problems:
            print(p, file=sys.stderr)
        return None
    return model_path
