"""
Command-line interface for kdenlive_concat.py: argument parsing + program
entry point. Mirrors cli.py's structure, but wired to the concat pipeline
(no VAD-related flags needed).
"""

import argparse

from .concat import run
from .pipeline import save_interactively

_DESCRIPTION = """\
Concatenate every clip on every track of a Kdenlive project back-to-back
(blanks removed), keeping clips in their original order/track, with the
sole goal of leaving a never-empty timeline.
"""


def build_arg_parser():
    parser = argparse.ArgumentParser(description=_DESCRIPTION)
    parser.add_argument("project", help="Path to the .kdenlive project file")
    parser.add_argument(
        "--begin", metavar="HH:MM:SS:FF", default=None,
        help="Only concatenate clips at/after this timeline position (inclusive, "
             "SMPTE timecode as shown by Kdenlive's own playhead, e.g. 00:19:58:08). "
             "Clips before it are left untouched. Default: from the very start.",
    )
    parser.add_argument(
        "--end", metavar="HH:MM:SS:FF", default=None,
        help="Only concatenate clips at/before this timeline position (inclusive, "
             "same HH:MM:SS:FF format as --begin). Clips after it are left untouched "
             "but shifted earlier by however much blank space was removed within the "
             "range. Default: through the end of the timeline.",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()
    tree = run(args.project, begin=args.begin, end=args.end)
    save_interactively(tree, args.project, suffix="_concat")


if __name__ == "__main__":
    main()
