"""
Shared test helpers for this project's test suite.

Builds minimal, synthetic .kdenlive (MLT XML) project files. By default
these reference a SYNTHETIC_RESOURCE placeholder path (never actually
opened/decoded) at SYNTHETIC_FPS - suitable for kdenlive_concat.py's,
kdenlive_av_relink.py's, and most of groups.py's tests, which are pure
XML surgery. Only tests that run the real VAD pipeline
(kdenlive_speech_split.py) need the real test video (testvideo_540p60.mp4,
alongside this file) - pass resource=TEST_VIDEO, fps=test_video_fps()
explicitly in that case.
"""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kdenlivetools.groups import GROUPS_PROPERTY_NAME, sequence_tractor  # noqa: E402
from kdenlivetools.timecode import make_time_converters  # noqa: E402

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_VIDEO = os.path.join(TEST_DIR, "testvideo_540p60.mp4")
REPO_ROOT = os.path.dirname(TEST_DIR)
ENTRY_SCRIPT = os.path.join(REPO_ROOT, "kdenlive_speech_split.py")
CONCAT_ENTRY_SCRIPT = os.path.join(REPO_ROOT, "kdenlive_concat.py")
RELINK_ENTRY_SCRIPT = os.path.join(REPO_ROOT, "kdenlive_av_relink.py")


def probe_duration_s(path):
    """Real duration (seconds) of a media file, via ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", path],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return float(out)


def probe_fps(path):
    """Video frame rate (as a float), via ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate", "-of", "default=nk=1:nw=1", path],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    num, den = out.split("/")
    return float(num) / float(den)


# Only probed by the (few) tests that actually decode the real test
# video (kdenlive_speech_split.py's VAD pipeline, plus one test in
# test_kdenlive_groups.py) - see test_video_fps()/test_video_frames()
# below. Most tests (kdenlive_concat.py, kdenlive_av_relink.py, and most
# of groups.py's tests) are pure XML surgery that never opens a
# producer's resource file, so they use the SYNTHETIC_* constants
# instead and don't require testvideo_540p60.mp4 to be present at all.
SYNTHETIC_FPS = 60.0
SYNTHETIC_FRAMES = 1043
SYNTHETIC_RESOURCE = "/synthetic/placeholder.mp4"  # deliberately not a real file - never opened, but
                                                    # must look like a real path (absolute, video extension)
                                                    # since flatten_tracks() validates that shape - see
                                                    # kdenlivetools/timeline.py's VIDEO_EXTENSIONS check.


def test_video_fps():
    """Real fps of TEST_VIDEO, via ffprobe - only call this from tests
    that actually decode the real file (guarded by their own
    setUpModule() skip check)."""
    return probe_fps(TEST_VIDEO)


def test_video_frames():
    """Real total frame count of TEST_VIDEO, via ffprobe."""
    return round(probe_duration_s(TEST_VIDEO) * test_video_fps())


def build_single_clip_project(path, resource=SYNTHETIC_RESOURCE, fps=SYNTHETIC_FPS, frames=SYNTHETIC_FRAMES):
    """Write a minimal .kdenlive project at `path`: one V track + one A
    track, each with a single entry spanning the whole clip (frames
    [0, frames-1]) on the SAME producer/resource (one file with embedded
    audio, matching this script's assumptions - see README's
    Limitations). Returns `path`.
    """
    _, frames_to_tc = make_time_converters(fps)

    root = ET.Element("mlt")
    ET.SubElement(root, "profile", {"frame_rate_num": str(int(round(fps * 1000))), "frame_rate_den": "1000"})

    prod = ET.SubElement(root, "chain", {"id": "prod0"})
    for name, value in (("resource", resource), ("mlt_service", "avformat-novalidate")):
        prop = ET.SubElement(prod, "property", {"name": name})
        prop.text = value

    main_bin = ET.SubElement(root, "playlist", {"id": "main_bin"})
    ET.SubElement(main_bin, "entry", {"in": "0", "out": "-1", "producer": "prod0"})

    video_playlist = ET.SubElement(root, "playlist", {"id": "playlist0"})
    ET.SubElement(video_playlist, "entry", {
        "producer": "prod0", "in": frames_to_tc(0), "out": frames_to_tc(frames - 1),
    })
    audio_playlist = ET.SubElement(root, "playlist", {"id": "playlist1"})
    ET.SubElement(audio_playlist, "entry", {
        "producer": "prod0", "in": frames_to_tc(0), "out": frames_to_tc(frames - 1),
    })

    tractor = ET.SubElement(root, "tractor", {"id": "tractor0", "out": frames_to_tc(frames - 1)})
    ET.SubElement(tractor, "track", {"producer": "playlist0", "hide": "audio"})
    ET.SubElement(tractor, "track", {"producer": "playlist1", "hide": "video"})

    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def build_multi_track_project(path, layout, resource=SYNTHETIC_RESOURCE, fps=SYNTHETIC_FPS):
    """Write a .kdenlive project with an arbitrary number of V/A track
    pairs, each containing clips *and* gaps - used by kdenlive_concat.py's
    tests (single-clip-per-track isn't enough to exercise blank removal
    or multi-track write-back).

    `layout` is a list of tracks; each track is a list of items:
      ("clip", in_frame, out_frame)  - a clip referencing `resource`
      ("blank", length_frames)       - a gap (no clip)
    The SAME layout is used for both the video side and the audio side
    (one V/A track pair per list entry, both referencing the same
    producer/in/out), since flatten_tracks() requires the video and
    audio tracks to be cut identically.
    """
    _, frames_to_tc = make_time_converters(fps)

    root = ET.Element("mlt")
    ET.SubElement(root, "profile", {"frame_rate_num": str(int(round(fps * 1000))), "frame_rate_den": "1000"})

    prod = ET.SubElement(root, "chain", {"id": "prod0"})
    for name, value in (("resource", resource), ("mlt_service", "avformat-novalidate")):
        prop = ET.SubElement(prod, "property", {"name": name})
        prop.text = value

    main_bin = ET.SubElement(root, "playlist", {"id": "main_bin"})
    ET.SubElement(main_bin, "entry", {"in": "0", "out": "-1", "producer": "prod0"})

    video_ids, audio_ids = [], []
    for i, track in enumerate(layout):
        video_playlist = ET.SubElement(root, "playlist", {"id": f"video{i}"})
        audio_playlist = ET.SubElement(root, "playlist", {"id": f"audio{i}"})
        for item in track:
            if item[0] == "clip":
                _, in_frame, out_frame = item
                for playlist in (video_playlist, audio_playlist):
                    ET.SubElement(playlist, "entry", {
                        "producer": "prod0", "in": frames_to_tc(in_frame), "out": frames_to_tc(out_frame),
                    })
            elif item[0] == "blank":
                _, length_frames = item
                for playlist in (video_playlist, audio_playlist):
                    ET.SubElement(playlist, "blank", {"length": frames_to_tc(length_frames)})
            else:
                raise ValueError(f"unknown layout item: {item!r}")
        video_ids.append(video_playlist.get("id"))
        audio_ids.append(audio_playlist.get("id"))

    tractor = ET.SubElement(root, "tractor", {"id": "tractor0"})
    for vid in video_ids:
        ET.SubElement(tractor, "track", {"producer": vid, "hide": "audio"})
    for aid in audio_ids:
        ET.SubElement(tractor, "track", {"producer": aid, "hide": "video"})

    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def build_nested_mix_track_project(path, layout, resource=SYNTHETIC_RESOURCE, fps=SYNTHETIC_FPS):
    """Like `build_multi_track_project()`, but reproduces the structure a
    real, actively-edited Kdenlive project actually uses: each V/A track
    is wrapped in its OWN per-track <tractor> (Kdenlive's "mix"/overlap
    mechanism - a track with overlapping clips gets 2 inner playlists
    joined by an MLT `mix` transition; a track with no overlaps still
    gets this wrapper, just with a single inner playlist), and the
    project's real sequence <tractor> sits one level up, with a
    background ("black_track") <track> as its first child followed by
    one <track> per per-track tractor (no `hide` attribute at this
    outer level - that lives on the per-track tractor's own inner
    <track> children instead).

    This is what exposed the track-position/AV-relink bug that
    `build_multi_track_project()`'s flat, single-level structure never
    exercised: with nested per-track tractors, `sequence_tractor()`'s
    old "first tractor with any <track> child" heuristic picks one of
    the inner per-track tractors instead of the real sequence tractor,
    and the resulting track-position numbering doesn't match Kdenlive's
    own (which counts one position per per-track tractor, skipping the
    background track - see groups.py's `_sequence_track_playlists()`).
    """
    _, frames_to_tc = make_time_converters(fps)

    root = ET.Element("mlt")
    ET.SubElement(root, "profile", {"frame_rate_num": str(int(round(fps * 1000))), "frame_rate_den": "1000"})

    prod = ET.SubElement(root, "chain", {"id": "prod0"})
    for name, value in (("resource", resource), ("mlt_service", "avformat-novalidate")):
        prop = ET.SubElement(prod, "property", {"name": name})
        prop.text = value

    black = ET.SubElement(root, "producer", {"id": "producer0"})
    for name, value in (("resource", "black"), ("mlt_service", "color"), ("kdenlive:playlistid", "black_track")):
        prop = ET.SubElement(black, "property", {"name": name})
        prop.text = value

    main_bin = ET.SubElement(root, "playlist", {"id": "main_bin"})
    ET.SubElement(main_bin, "entry", {"in": "0", "out": "-1", "producer": "prod0"})

    outer_track_ids = []
    for i, track in enumerate(layout):
        video_playlist = ET.SubElement(root, "playlist", {"id": f"video{i}"})
        audio_playlist = ET.SubElement(root, "playlist", {"id": f"audio{i}"})
        for item in track:
            if item[0] == "clip":
                _, in_frame, out_frame = item
                for playlist in (video_playlist, audio_playlist):
                    ET.SubElement(playlist, "entry", {
                        "producer": "prod0", "in": frames_to_tc(in_frame), "out": frames_to_tc(out_frame),
                    })
            elif item[0] == "blank":
                _, length_frames = item
                for playlist in (video_playlist, audio_playlist):
                    ET.SubElement(playlist, "blank", {"length": frames_to_tc(length_frames)})
            else:
                raise ValueError(f"unknown layout item: {item!r}")

        video_wrapper = ET.SubElement(root, "tractor", {"id": f"trackV{i}"})
        ET.SubElement(video_wrapper, "track", {"producer": f"video{i}", "hide": "audio"})
        audio_wrapper = ET.SubElement(root, "tractor", {"id": f"trackA{i}"})
        ET.SubElement(audio_wrapper, "track", {"producer": f"audio{i}", "hide": "video"})
        outer_track_ids.append(f"trackV{i}")
        outer_track_ids.append(f"trackA{i}")

    sequence = ET.SubElement(root, "tractor", {"id": "sequence_tractor"})
    ET.SubElement(sequence, "property", {"name": "kdenlive:uuid"}).text = "{00000000-0000-0000-0000-000000000000}"
    ET.SubElement(sequence, "track", {"producer": "producer0"})
    for outer_id in outer_track_ids:
        ET.SubElement(sequence, "track", {"producer": outer_id})

    outer_wrapper = ET.SubElement(root, "tractor", {"id": "master_tractor"})
    ET.SubElement(outer_wrapper, "track", {"producer": "sequence_tractor"})

    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def set_av_groups(root, pairs):
    """Attach a Kdenlive AV-link ("groups") property directly onto the
    project's sequence <tractor>, one "AVSplit" group per
    ((video_track_idx, video_pos), (audio_track_idx, audio_pos)) pair in
    `pairs` - used by groups.py's tests to start from a project with
    pre-existing links (so a fix can be checked to still be present, at
    the new position, after an edit). Track indices/positions use the
    same "track:position" addressing groups.py itself uses (0-based
    track index in document/<track> order, start frame on that track).
    """
    tractor = sequence_tractor(root)
    groups = [
        {
            "type": "AVSplit",
            "children": [
                {"type": "Leaf", "leaf": "clip", "data": f"{v_track}:{v_pos}:-1"},
                {"type": "Leaf", "leaf": "clip", "data": f"{a_track}:{a_pos}:-1"},
            ],
        }
        for (v_track, v_pos), (a_track, a_pos) in pairs
    ]
    prop = ET.SubElement(tractor, "property", {"name": GROUPS_PROPERTY_NAME})
    prop.text = json.dumps(groups)
    return prop


def get_av_groups(root):
    """Parse the project's "groups" property (if any) back into a set of
    frozenset({(track, pos), (track, pos)}) pairs for easy test
    assertions - order/nesting-agnostic, so tests can check "this pair
    is linked" without caring how groups.py structured the JSON."""
    tractor = sequence_tractor(root)
    if tractor is None:
        return set()
    for prop in tractor.findall("property"):
        if prop.get("name") == GROUPS_PROPERTY_NAME:
            if not prop.text or not prop.text.strip():
                return set()
            data = json.loads(prop.text)
            break
    else:
        return set()

    pairs = set()

    def walk(node):
        children = node.get("children")
        if children is None:
            return
        leaves = [
            tuple(int(x) for x in c["data"].split(":")[:2])
            for c in children if c.get("leaf") == "clip"
        ]
        if node.get("type") == "AVSplit" and len(leaves) == 2:
            pairs.add(frozenset(leaves))
        for c in children:
            walk(c)

    for node in data:
        walk(node)
    return pairs
    return path
