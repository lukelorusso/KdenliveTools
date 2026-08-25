"""
Kdenlive/MLT project (XML) domain model and editing.

Handles everything that is specific to how a .kdenlive project represents
its timeline: finding the main clip, and rewriting/patching the XML once
speech segments have been computed elsewhere.
"""

import os
import xml.etree.ElementTree as ET
from fractions import Fraction

from .timecode import make_time_converters

VIDEO_EXTENSIONS = (
    ".mp4", ".mov", ".mkv", ".avi", ".m4v", ".mts", ".mxf", ".webm", ".insv",
)


class MainClip:
    def __init__(self, resource, chains, entries_by_chain):
        self.resource = resource
        self.chains = chains  # list of chain ids sharing this resource
        # dict: chain_id -> (playlist_elem, entry_elem, entry_index)
        self.entries_by_chain = entries_by_chain


def get_project_fps(root):
    profile = root.find("profile")
    num = int(profile.get("frame_rate_num"))
    den = int(profile.get("frame_rate_den"))
    return Fraction(num, den)


def find_main_clip(root):
    """Find the (single) real media clip used on the timeline.

    In a Kdenlive project, a timeline clip that has both video and audio is
    internally stored as TWO copies of the same source file (called
    "chains" in the MLT XML): one on a video-only track and one on an
    audio-only track, kept in sync. This function locates that pair (or a
    single occurrence, if only one exists) so both can be edited together.

    Returns a MainClip, or raises RuntimeError with an explanation if the
    project layout isn't the simple single-clip case this script supports.
    """
    # Playlist ids that are actually used as timeline tracks (referenced by
    # a <track> element somewhere). This excludes the project bin's own
    # "main_bin" playlist, which merely lists available clips and isn't part
    # of the timeline.
    track_playlist_ids = {track.get("producer") for track in root.iter("track")}

    chains_by_resource = {}
    for chain in root.iter("chain"):
        resource = None
        service = None
        for prop in chain.findall("property"):
            if prop.get("name") == "resource":
                resource = prop.text
            if prop.get("name") == "mlt_service":
                service = prop.text
        if not resource or resource == "black":
            continue
        if service and "avformat" not in service:
            continue
        if not os.path.isabs(resource) or not resource.lower().endswith(VIDEO_EXTENSIONS):
            continue

        # Only count this chain if it's actually used from a timeline track
        # playlist (skip bin-only references).
        used_on_timeline = any(
            entry.get("producer") == chain.get("id")
            for playlist in root.iter("playlist")
            if playlist.get("id") in track_playlist_ids
            for entry in playlist.findall("entry")
        )
        if not used_on_timeline:
            continue

        chains_by_resource.setdefault(resource, []).append(chain.get("id"))

    if not chains_by_resource:
        raise RuntimeError("No real media (video) chain/producer found in this project.")

    if len(chains_by_resource) > 1:
        details = "\n".join(f"  - {res} ({len(ids)} occurrence(s))" for res, ids in chains_by_resource.items())
        raise RuntimeError(
            "This project references more than one distinct video clip; this "
            "script only supports a single-clip project as described. Found:\n"
            f"{details}"
        )

    resource, chain_ids = next(iter(chains_by_resource.items()))

    # For each chain id, find the playlist containing its main entry
    # (the entry with the largest span).
    entries_by_chain = {}
    for chain_id in chain_ids:
        best = None  # (span, playlist, entry, index)
        for playlist in root.iter("playlist"):
            if playlist.get("id") not in track_playlist_ids:
                continue
            for idx, entry in enumerate(playlist.findall("entry")):
                if entry.get("producer") != chain_id:
                    continue
                tc_to_frames, _ = make_time_converters(60)  # fps placeholder, only relative compare needed
                in_f = tc_to_frames(entry.get("in"))
                out_f = tc_to_frames(entry.get("out"))
                span = out_f - in_f
                if best is None or span > best[0]:
                    best = (span, playlist, entry, idx)
        if best is None:
            raise RuntimeError(f"Could not find a playlist entry using chain '{chain_id}'.")
        entries_by_chain[chain_id] = (best[1], best[2], best[3])

    if not (1 <= len(entries_by_chain) <= 2):
        raise RuntimeError(
            "Expected the main clip to appear once (video+audio together) or "
            f"twice (split video/audio tracks), found {len(entries_by_chain)} occurrences."
        )

    return MainClip(resource, chain_ids, entries_by_chain)


def build_entry(producer, in_tc, out_tc, template_entry):
    entry = ET.Element("entry", {"in": in_tc, "out": out_tc, "producer": producer})
    for child in template_entry:
        entry.append(child)
    return entry


def replace_clip_with_segments(root, main_clip, segments, fps):
    """Replace the single long clip entry with one entry per speech segment.

    Runs once per "chain" (video copy and audio copy), so both stay in
    sync. Segments are converted from seconds to frames and clamped to the
    original clip's in/out range, then inserted back-to-back (no blanks
    between them) in place of the original single entry.
    """
    tc_to_frames, frames_to_tc = make_time_converters(fps)

    new_total_frames = None

    for chain_id, (playlist, entry, idx) in main_clip.entries_by_chain.items():
        entry_in = tc_to_frames(entry.get("in"))

        # Compute new entries for this playlist. Entry in/out are expressed
        # in source-clip time, independent of any leading <blank> on the
        # playlist (blanks only affect the playlist's overall length,
        # handled separately below).
        new_entries = []
        prev_out_f = -1
        for seg in segments:
            in_f = entry_in + round(seg["start"] * fps)
            out_f = entry_in + round(seg["end"] * fps) - 1
            in_f = max(entry_in, in_f)
            out_f = min(tc_to_frames(entry.get("out")), out_f)
            if out_f <= in_f or in_f <= prev_out_f:
                continue
            new_entries.append((in_f, out_f))
            prev_out_f = out_f

        if not new_entries:
            raise RuntimeError("No valid speech segments computed - aborting without modifying anything.")

        pos = list(playlist).index(entry)
        playlist.remove(entry)
        for i, (in_f, out_f) in enumerate(new_entries):
            new_entry = build_entry(chain_id, frames_to_tc(in_f), frames_to_tc(out_f), entry)
            playlist.insert(pos + i, new_entry)

        # Total frames used by this playlist = leading blanks (in frames,
        # measured directly from playlist content) + sum of new entry lengths.
        blank_frames = 0
        for child in playlist:
            if child.tag == "blank":
                blank_frames += tc_to_frames(child.get("length"))
        clip_frames = sum(o - i + 1 for i, o in new_entries)
        total_frames = blank_frames + clip_frames
        new_total_frames = total_frames  # identical across chains by construction

    return new_total_frames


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
