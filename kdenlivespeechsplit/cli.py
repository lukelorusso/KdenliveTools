"""
Command-line interface: argument parsing + program entry point.
"""

import argparse

from .pipeline import run, save_interactively

_DESCRIPTION = """\
Split the main video/audio clip of a Kdenlive project into many smaller
clips, keeping only the parts where someone is talking (voice activity
detection), placed back-to-back on the timeline (silence removed, ripple
style).
"""


def build_arg_parser():
    parser = argparse.ArgumentParser(description=_DESCRIPTION)
    parser.add_argument("project", help="Path to the .kdenlive project file")
    parser.add_argument("--threshold", type=float, default=0.5, help="VAD speech probability threshold")
    parser.add_argument("--min-speech-ms", type=int, default=400, help="Minimum speech segment duration (ms)")
    parser.add_argument("--min-silence-ms", type=int, default=700, help="Minimum silence duration to cut on (ms)")
    parser.add_argument("--pad-ms", type=int, default=200, help="Padding added around each speech segment (ms)")
    return parser


def main():
    args = build_arg_parser().parse_args()
    tree = run(
        args.project,
        threshold=args.threshold,
        min_speech_ms=args.min_speech_ms,
        min_silence_ms=args.min_silence_ms,
        pad_ms=args.pad_ms,
    )
    save_interactively(tree, args.project)


if __name__ == "__main__":
    main()
