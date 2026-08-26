"""
Concat pipeline: reuses the same timeline-flattening/write-back machinery
as the speech-split pipeline (see pipeline.py, timeline.py), but skips
speech detection entirely.

Two modes:

- Default (no --begin/--end): concatenate every clip on every track
  back-to-back (blanks removed), so the timeline is never empty. Tracks
  are serialized one after another (see flatten_tracks/write_track_entries)
  - this is the tool's original, whole-project behaviour.

- Ranged (--begin and/or --end given): only remove blank space that
  falls within the given [begin, end] timecode range (inclusive); clips
  and blanks entirely outside the range are left byte-for-byte untouched
  at their original position, and anything after `end` simply shifts
  earlier by however much blank space was removed from within the range.
  Each track is processed independently, using its own real (pre-edit)
  timeline position - see _run_ranged() below for the full rationale.
"""

import os
import sys
import xml.etree.ElementTree as ET

from .groups import finalize_av_links
from .kdenlive_project import apply_duration_patch, get_project_fps, measure_playlist_frames
from .timecode import describe_range, make_time_converters, parse_range
from .timeline import FinalEntry, collect_track_playlists, flatten_tracks, write_track_entries


def run(project_path, begin=None, end=None):
    """Run the concat pipeline. `begin`/`end` are optional SMPTE-style
    "HH:MM:SS:FF" strings (as shown by Kdenlive's own timeline/playhead):
    if either is given, only clips inside that (inclusive) range are
    concatenated - see _run_ranged(). Returns the ElementTree ready to be
    saved, or exits the process (sys.exit) on unrecoverable errors,
    matching the speech-split pipeline's behaviour."""

    if not os.path.isfile(project_path):
        print(f"ERROR: project file not found: {project_path}", file=sys.stderr)
        sys.exit(1)

    tree = ET.parse(project_path)
    root = tree.getroot()

    fps = get_project_fps(root)
    print(f"Project framerate: {float(fps):.3f} fps")

    if begin is None and end is None:
        _run_full(root, fps)
    else:
        _run_ranged(root, fps, begin, end)

    return tree


def _run_full(root, fps):
    """Original (unbounded) behaviour: flatten every track into one
    ordered, gap-free clip list per side, then rewrite it back-to-back."""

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

    # No filtering step: every flattened clip is kept as-is, just
    # rewritten back-to-back (write_track_entries already removes any
    # gaps and keeps each clip on its original track).
    video_final = [
        FinalEntry(r.chain_id, r.in_frames, r.out_frames, r.template_entry, r.source_playlist, r.speed)
        for r in flat.video_refs
    ]
    audio_final = [
        FinalEntry(r.chain_id, r.in_frames, r.out_frames, r.template_entry, r.source_playlist, r.speed)
        for r in flat.audio_refs
    ]

    write_track_entries(flat.video_playlists, video_final, fps)
    write_track_entries(flat.audio_playlists, audio_final, fps)

    # Rewriting clips onto a new, compacted timeline invalidates any
    # existing Kdenlive AV-link ("groups") data (it's keyed by bare
    # track:position, not by clip identity - see groups.py) - drop the
    # stale references and re-link whatever clips ended up co-located.
    finalize_av_links(root, fps)

    apply_duration_patch(root, flat.video_playlists[0], tc_to_frames, frames_to_tc, old_total_frames)


def _run_ranged(root, fps, begin, end):
    """Ranged mode: only remove blank space within [begin, end] (both
    inclusive; either may be omitted to mean "from the start"/"to the
    end"). Every track (<track> playlist, video or audio) is processed
    INDEPENDENTLY, in place:
      - clips are NEVER modified, trimmed, or removed - only <blank>
        gaps are touched;
      - a blank entirely outside [begin, end] is left untouched;
      - a blank entirely inside [begin, end] is removed outright;
      - a blank straddling one edge of the range is trimmed down to
        just its portion(s) outside the range (the inside portion is
        dropped);
    the net effect is that clips before `begin` don't move at all, and
    everything from `end` onward shifts earlier by exactly the total
    amount of blank space that got removed - a scoped "ripple delete".

    This deliberately does NOT reuse flatten_tracks()'s "serialize every
    track into one global sequence" model (that's specific to the
    default, unbounded mode - see _run_full()): here, "timeline
    position" means each track's own real, pre-edit position (as you'd
    see scrubbing Kdenlive's playhead), which is what a user-supplied
    timecode range naturally refers to. For the common case of a single
    V+A track pair (this tool's primary use case), both modes agree.
    """
    tc_to_frames, frames_to_tc = make_time_converters(fps)

    try:
        begin_frame, end_frame = parse_range(begin, end, fps)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    playlists = collect_track_playlists(root)
    if not playlists:
        print("ERROR: no tracks found on the timeline.", file=sys.stderr)
        sys.exit(1)

    begin_desc, end_desc = describe_range(begin_frame, end_frame, fps)
    print(f"Concatenating clips from {begin_desc} to {end_desc} "
          f"(inclusive) on {len(playlists)} track(s)...")

    # Duration bookkeeping (tractor/track "out" + kdenlive:duration
    # properties) follows the FIRST track only: if different tracks lose
    # different amounts of blank space within the range, there is no
    # single "new project length" that's correct for every track - this
    # is a documented simplification (see README), matching the fact
    # that Kdenlive's own overall project length is normally driven by
    # its primary (first video) track anyway.
    primary_playlist = playlists[0]
    old_primary_frames = measure_playlist_frames(primary_playlist, tc_to_frames)

    total_removed = 0
    for playlist in playlists:
        total_removed += _remove_blanks_in_range(playlist, begin_frame, end_frame, tc_to_frames, frames_to_tc)

    print(f"Removed {total_removed} frame(s) of blank space total across {len(playlists)} track(s).")

    # See _run_full()'s call - ranged mode ripples clip positions earlier
    # by however much blank space was removed, which is exactly the kind
    # of position shift that silently breaks Kdenlive's groups' bare
    # track:position clip references.
    finalize_av_links(root, fps)

    # Re-measured directly from the (now rewritten) primary playlist,
    # rather than arithmetic on the amount removed from it - identical
    # result, but shared with the other "measure -> patch -> print" call
    # sites (see apply_duration_patch()).
    apply_duration_patch(root, primary_playlist, tc_to_frames, frames_to_tc, old_primary_frames)


def _remove_blanks_in_range(playlist, begin_frame, end_frame, tc_to_frames, frames_to_tc):
    """Walk `playlist`'s children in order, tracking each child's real
    (pre-edit) start/end frame position. <entry> (clip) children are
    always kept exactly as-is. <blank> children are trimmed down to only
    the portion(s) that fall OUTSIDE [begin_frame, end_frame] (either
    bound may be None; None for `end_frame` means unbounded to the end).
    Rewrites `playlist`'s children in place. Returns the number of blank
    frames removed.
    """
    new_children = []
    pos = 0
    removed = 0
    for child in list(playlist):
        if child.tag == "entry":
            length = tc_to_frames(child.get("out")) - tc_to_frames(child.get("in")) + 1
            new_children.append(child)
            pos += length
        elif child.tag == "blank":
            length = tc_to_frames(child.get("length"))
            child_start = pos
            child_end = pos + length - 1
            pos += length

            kept_before = max(0, min(length, begin_frame - child_start))
            kept_after = max(0, min(length, child_end - end_frame)) if end_frame is not None else 0
            removed += length - kept_before - kept_after

            if kept_before > 0:
                new_children.append(_make_blank(kept_before, frames_to_tc))
            if kept_after > 0:
                new_children.append(_make_blank(kept_after, frames_to_tc))
        else:
            new_children.append(child)  # unknown/other child - preserve, don't touch position

    for child in list(playlist):
        playlist.remove(child)
    for child in new_children:
        playlist.append(child)

    return removed


def _make_blank(length_frames, frames_to_tc):
    return ET.Element("blank", {"length": frames_to_tc(length_frames)})
