"""
Kdenlive/MLT project (XML) helpers that don't belong to the timeline
flattening/rewriting logic itself (see timeline.py for that).
"""

import uuid
from fractions import Fraction
import xml.etree.ElementTree as ET


def get_project_fps(root):
    profile = root.find("profile")
    num = int(profile.get("frame_rate_num"))
    den = int(profile.get("frame_rate_den"))
    return Fraction(num, den)


def measure_playlist_frames(playlist, tc_to_frames):
    """Total frame length of a playlist as it currently stands (blanks +
    entries) - used to find a project's (pre-edit) total duration.

    Any video (or audio) playlist works for this, even an empty one:
    Kdenlive keeps every track's playlist padded to the same overall
    sequence length (a lone trailing <blank> on tracks with no clips),
    so this is NOT simply the sum of real clip durations - there can be
    extra trailing blank space beyond the last clip.
    """
    total = 0
    for child in playlist:
        if child.tag == "blank":
            total += tc_to_frames(child.get("length"))
        elif child.tag == "entry":
            total += tc_to_frames(child.get("out")) - tc_to_frames(child.get("in")) + 1
    return total


def patch_durations(root, old_out_tc, old_duration_tc, new_out_tc, new_duration_tc):
    """Update tractor 'out' attributes and kdenlive:duration properties that
    matched the previous (pre-edit) total project length.

    Since silence was removed, the whole project timeline is now shorter.
    Kdenlive stores the total length in a few different places (the
    containing tracks/tractors and a "kdenlive:duration" property); this
    finds every place that still has the OLD length and updates it to the
    NEW one, so the project doesn't end with a long blank/black tail.
    """
    changed = 0
    for tractor in root.iter("tractor"):
        if tractor.get("out") == old_out_tc:
            tractor.set("out", new_out_tc)
            changed += 1
    for track in root.iter("track"):
        if track.get("out") == old_out_tc:
            track.set("out", new_out_tc)
            changed += 1
    for prop in root.iter("property"):
        if prop.get("name") == "kdenlive:duration" and prop.text == old_duration_tc:
            prop.text = new_duration_tc
            changed += 1
    return changed


def _next_kdenlive_id(root):
    """Smallest unused positive integer for a new 'kdenlive:id' property
    (Kdenlive's internal per-bin-clip numeric id)."""
    used = set()
    for el in list(root.iter("chain")) + list(root.iter("producer")):
        for prop in el.findall("property"):
            if prop.get("name") == "kdenlive:id" and prop.text and prop.text.isdigit():
                used.add(int(prop.text))
    return str(max(used, default=0) + 1)


def register_new_bin_clip(root, producer_el):
    """Register a newly-created <chain>/<producer> as a real project bin
    clip, so it opens in Kdenlive exactly like a clip added by hand.

    A bare <entry> in the main bin playlist is NOT enough: Kdenlive's
    timeline builder (meltBuilder.cpp) looks clips up by their
    "kdenlive:control_uuid" property (matched against the bin's known
    clips), not by the producer's XML id. Without a unique
    "kdenlive:id"/"kdenlive:control_uuid" pair matching a real bin
    entry, every timeline usage of the clip fails with "Project
    corrupted. Clip ... not found in project bin." So we mint both
    here, matching the pattern real Kdenlive clips use (see e.g. a
    project's chain/producer elements sharing the same kdenlive:id +
    kdenlive:control_uuid as their main_bin entry).
    """
    main_bin = root.find(".//playlist[@id='main_bin']")
    if main_bin is None:
        return  # unexpected project layout; nothing sane to do
    producer_id = producer_el.get("id")
    kid = _next_kdenlive_id(root)
    control_uuid = "{" + str(uuid.uuid4()) + "}"
    for name, value in [("kdenlive:id", kid), ("kdenlive:control_uuid", control_uuid)]:
        prop = ET.SubElement(producer_el, "property", {"name": name})
        prop.text = value
    ET.SubElement(main_bin, "entry", {"in": "0", "out": "-1", "producer": producer_id})
