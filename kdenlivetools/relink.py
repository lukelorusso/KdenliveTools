"""
kdenlive_av_relink.py's pipeline: scans an existing project for
video-side/audio-side clips that sit at the exact same timeline
position but aren't currently linked (e.g. a project hand-edited, or
edited by an older version of this project's own tools, before
groups.py existed) and (re-)establishes the same Kdenlive "AVSplit"
link kdenlive_concat.py/kdenlive_speech_split.py already maintain for
their own edits - see kdenlivetools/groups.py.

Purely additive: unlike the other two tools, this one never
repositions, cuts, or removes any clip - it only ever adds a missing
link (never removes or overrides an existing one - see
relink_colocated_av_clips()'s "already grouped" check).
"""

import os
import sys
import xml.etree.ElementTree as ET

from .groups import relink_colocated_av_clips
from .kdenlive_project import get_project_fps
from .timecode import describe_range, parse_range


def run(project_path, begin=None, end=None):
    """Run the relink pass. `begin`/`end` are optional SMPTE-style
    "HH:MM:SS:FF" strings (as shown by Kdenlive's own timeline/
    playhead), scoping the scan to just clip pairs starting inside that
    (inclusive) range - same semantics as the other two tools' own
    `--begin`/`--end` (see timecode.parse_range()). Returns the
    ElementTree ready to be saved, or exits the process (sys.exit) on
    unrecoverable errors, matching the other tools' behaviour."""

    if not os.path.isfile(project_path):
        print(f"ERROR: project file not found: {project_path}", file=sys.stderr)
        sys.exit(1)

    tree = ET.parse(project_path)
    root = tree.getroot()

    fps = get_project_fps(root)
    print(f"Project framerate: {float(fps):.3f} fps")

    try:
        begin_frame, end_frame = parse_range(begin, end, fps)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    begin_desc, end_desc = describe_range(begin_frame, end_frame, fps)
    print(f"Scanning for unlinked, co-located video/audio clip pairs from "
          f"{begin_desc} to {end_desc} (inclusive)...")

    created = relink_colocated_av_clips(root, fps, begin_frame, end_frame)
    if created:
        print(f"Linked {created} video/audio clip pair(s) that were sitting unlinked at the same position.")
    else:
        print("No unlinked, co-located video/audio clip pairs found in range - nothing to do.")

    return tree
