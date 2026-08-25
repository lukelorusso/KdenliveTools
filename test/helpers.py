"""
Shared test helpers for the kdenlive_speech_split.py test suite.

Builds a minimal, synthetic .kdenlive (MLT XML) project file that wraps
the real test video (testvideo_540p60.mp4, alongside this file) as a
single video+audio clip on one V track + one A track - the simplest
layout flatten_tracks()/the whole pipeline supports.
"""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kdenlivetools.timecode import make_time_converters  # noqa: E402

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_VIDEO = os.path.join(TEST_DIR, "testvideo_540p60.mp4")
REPO_ROOT = os.path.dirname(TEST_DIR)
ENTRY_SCRIPT = os.path.join(REPO_ROOT, "kdenlive_speech_split.py")
CONCAT_ENTRY_SCRIPT = os.path.join(REPO_ROOT, "kdenlive_concat.py")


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


TEST_VIDEO_FPS = probe_fps(TEST_VIDEO)
TEST_VIDEO_DURATION_S = probe_duration_s(TEST_VIDEO)
TEST_VIDEO_FRAMES = round(TEST_VIDEO_DURATION_S * TEST_VIDEO_FPS)


def build_single_clip_project(path, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS, frames=TEST_VIDEO_FRAMES):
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


def build_multi_track_project(path, layout, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS):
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
    return path
