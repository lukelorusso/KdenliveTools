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
    parser.add_argument(
        "--contiguous", action="store_true",
        help="Bake all kept speech segments into one single continuous "
             "video/audio clip (re-encoded with ffmpeg) instead of leaving "
             "them as separate back-to-back clips on the timeline (default).",
    )
    parser.add_argument(
        "--speed", type=float, default=1.0,
        help="Speed up (>1.0, e.g. 1.2) or slow down (<1.0, e.g. 0.8) the "
             "kept segments. Uses the same 'Change Speed' mechanism as "
             "Kdenlive itself, unless --contiguous is also set, in which "
             "case speed is applied while baking the segments together. "
             "0.0 means no speed change (same as omitting this flag/the "
             "default 1.0).",
    )
    parser.add_argument(
        "--compensate-pitch", action=argparse.BooleanOptionalAction, default=True,
        help="Keep audio pitch unchanged when --speed is not 1.0 (default: "
             "on, same as Kdenlive's 'Compensate pitch' checkbox). Use "
             "--no-compensate-pitch to let pitch shift naturally instead.",
    )
    parser.add_argument(
        "--begin", metavar="HH:MM:SS:FF", default=None,
        help="Only process (VAD/--speed/--contiguous all included) clips at/after "
             "this timeline position (inclusive, SMPTE timecode as shown by "
             "Kdenlive's own playhead, e.g. 00:19:58:08). Clips before it are left "
             "completely untouched. Default: from the very start.",
    )
    parser.add_argument(
        "--end", metavar="HH:MM:SS:FF", default=None,
        help="Only process clips at/before this timeline position (inclusive, same "
             "HH:MM:SS:FF format as --begin). Clips after it are left untouched "
             "(not re-cut/sped-up) but shifted earlier by however much silence was "
             "removed within the range. Default: through the end of the timeline.",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()
    # 0.0 is a sentinel for "no speed change" (same as the 1.0 default/
    # omitting --speed entirely) - it is NOT a literal 0x playback speed
    # (which is undefined/would divide by zero in the timewarp math).
    speed = args.speed if args.speed != 0.0 else 1.0
    tree = run(
        args.project,
        threshold=args.threshold,
        min_speech_ms=args.min_speech_ms,
        min_silence_ms=args.min_silence_ms,
        pad_ms=args.pad_ms,
        contiguous=args.contiguous,
        speed=speed,
        compensate_pitch=args.compensate_pitch,
        begin=args.begin,
        end=args.end,
    )
    save_interactively(tree, args.project)


if __name__ == "__main__":
    main()
