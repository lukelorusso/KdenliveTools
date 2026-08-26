#!/usr/bin/env python3
"""
kdenlive_av_relink.py

Scan a Kdenlive project for video and audio clips that sit at the exact
same timeline position but aren't currently linked (Kdenlive's
video/audio "link" chain icon) - e.g. clips that lost their link from
manual editing, or from a project edited by an older version of this
project's own kdenlive_concat.py/kdenlive_speech_split.py tools, before
they started preserving that link automatically (see
kdenlivetools/groups.py) - and re-establish it.

This tool never moves, cuts, or removes any clip: it's purely additive,
only ever adding a link that's currently missing.

Usage:
    python3 kdenlive_av_relink.py /path/to/project.kdenlive

This file is a thin entry point: it just calls into the `kdenlivetools`
package (in this same directory), reusing the same AV-link machinery
kdenlive_concat.py/kdenlive_speech_split.py already use after their own
edits:
  - groups.py    : the actual "find co-located, unlinked clips and link
                    them" logic (relink_colocated_av_clips())
  - relink.py    : orchestrates the step above (parses the project,
                    resolves --begin/--end, prints a summary)
  - relink_cli.py : argument parsing + entry point (see main() below)

See README.md for requirements and usage details.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kdenlivetools.relink_cli import main  # noqa: E402

if __name__ == "__main__":
    main()
