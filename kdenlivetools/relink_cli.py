"""
Command-line interface for kdenlive_av_relink.py: argument parsing +
program entry point. Mirrors concat_cli.py's structure, wired to the
relink pipeline instead.
"""

import argparse

from .pipeline import save_interactively
from .relink import run

_DESCRIPTION = """\
Re-link (Kdenlive's video/audio "link" chain icon) any video and audio
clip that sit at the exact same timeline position but aren't currently
linked - e.g. clips that lost their link from manual editing, or from a
project edited by an older version of this project's own tools (before
this feature existed). Never moves, cuts, or removes any clip - purely
adds missing links.
"""


def build_arg_parser():
    parser = argparse.ArgumentParser(description=_DESCRIPTION)
    parser.add_argument("project", help="Path to the .kdenlive project file")
    parser.add_argument(
        "--begin", metavar="HH:MM:SS:FF", default=None,
        help="Only look for unlinked clip pairs starting at/after this timeline "
             "position (inclusive, SMPTE timecode as shown by Kdenlive's own "
             "playhead, e.g. 00:19:58:08). Default: from the very start.",
    )
    parser.add_argument(
        "--end", metavar="HH:MM:SS:FF", default=None,
        help="Only look for unlinked clip pairs starting at/before this timeline "
             "position (inclusive, same HH:MM:SS:FF format as --begin). Default: "
             "through the end of the timeline.",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()
    tree = run(args.project, begin=args.begin, end=args.end)
    save_interactively(tree, args.project, suffix="_relinked")


if __name__ == "__main__":
    main()
