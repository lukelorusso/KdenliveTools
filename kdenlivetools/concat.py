"""
Concat pipeline: reuses the same timeline-flattening/write-back machinery
as the speech-split pipeline (see pipeline.py, timeline.py), but skips
speech detection entirely.

Job: concatenate every clip on every track back-to-back (blanks removed),
so the timeline is never empty, while keeping each clip's relative
position/order intact (order is preserved, tracks stay in sync, clips
simply lose the gaps between them). No VAD, no audio decoding, no ffmpeg
required - this is pure XML surgery, exactly like step 0 + step 6 of the
speech-split pipeline with no filtering step in between.
"""

import os
import sys
import xml.etree.ElementTree as ET

from .kdenlive_project import get_project_fps, measure_playlist_frames, patch_durations
from .timecode import make_time_converters
from .timeline import FinalEntry, flatten_tracks, write_track_entries


def run(project_path):
    """Run the concat pipeline. Returns the ElementTree ready to be saved,
    or exits the process (sys.exit) on unrecoverable errors, matching the
    speech-split pipeline's behaviour."""

    if not os.path.isfile(project_path):
        print(f"ERROR: project file not found: {project_path}", file=sys.stderr)
        sys.exit(1)

    tree = ET.parse(project_path)
    root = tree.getroot()

    fps = get_project_fps(root)
    print(f"Project framerate: {float(fps):.3f} fps")

    # Reuse the exact same flattening logic used by the speech-split
    # pipeline's "step 0": merges all video/audio tracks into one
    # ordered, gap-free clip list per side, remembering each clip's
    # original track.
    try:
        flat = flatten_tracks(root, fps)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Flattened timeline: {len(flat.video_refs)} clip(s) across the video/audio tracks.")

    tc_to_frames, frames_to_tc = make_time_converters(fps)
    old_total_frames = measure_playlist_frames(flat.video_playlists[0], tc_to_frames)
    old_out_tc = frames_to_tc(old_total_frames - 1)
    old_duration_tc = frames_to_tc(old_total_frames)

    # No filtering step: every flattened clip is kept as-is, just
    # rewritten back-to-back (write_track_entries already removes any
    # gaps and keeps each clip on its original track).
    video_final = [
        FinalEntry(r.chain_id, r.in_frames, r.out_frames, r.template_entry, r.source_playlist)
        for r in flat.video_refs
    ]
    audio_final = [
        FinalEntry(r.chain_id, r.in_frames, r.out_frames, r.template_entry, r.source_playlist)
        for r in flat.audio_refs
    ]

    write_track_entries(flat.video_playlists, video_final, fps)
    write_track_entries(flat.audio_playlists, audio_final, fps)

    new_total_frames = sum(fe.out_frames - fe.in_frames + 1 for fe in video_final)
    new_out_tc = frames_to_tc(new_total_frames - 1)
    new_duration_tc = frames_to_tc(new_total_frames)

    changed = patch_durations(root, old_out_tc, old_duration_tc, new_out_tc, new_duration_tc)
    print(f"Updated {changed} duration/out reference(s) "
          f"({old_duration_tc} -> {new_duration_tc}).")

    return tree
