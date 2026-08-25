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
    return parser


def main():
    args = build_arg_parser().parse_args()
    tree = run(args.project)
    save_interactively(tree, args.project, suffix="_concat")


if __name__ == "__main__":
    main()
