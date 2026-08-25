"""
Timeline flattening.

Generalizes the old "single main clip" assumption: a Kdenlive project can
have several video/audio tracks, each with several clips and blanks. This
module collapses all of that down to one ordered, gap-free list of clips
per side (video / audio) for the purposes of speech detection/cutting -
"step 0" of the pipeline, run before any speech detection happens. The
original per-clip track is remembered (`ClipRef.source_playlist`) so the
final cut pieces can be written back onto the SAME tracks they came from,
rather than being collapsed onto a single track (see write_track_entries).

Terminology used here:
  - A "ref" is one clip occurrence on the timeline: which producer
    (<chain>/<producer> id) it uses, its resource file, its in/out
    frame range within that resource, and which playlist/track it came
    from.
  - "video refs" come from tracks marked hide="audio" (video is not
    hidden -> these are the picture-carrying tracks).
  - "audio refs" come from tracks marked hide="video" (audio is not
    hidden -> these are the sound-carrying tracks).
"""

import bisect
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from .timecode import make_time_converters

VIDEO_EXTENSIONS = (
    ".mp4", ".mov", ".mkv", ".avi", ".m4v", ".mts", ".mxf", ".webm", ".insv",
)


@dataclass
class ClipRef:
    chain_id: str            # producer id to reuse when rebuilding entries
    resource: str             # absolute path to the source media file
    in_frames: int             # first frame used (inclusive)
    out_frames: int             # last frame used (inclusive)
    template_entry: ET.Element   # original <entry>, for copying its child properties
    source_playlist: ET.Element  # the <playlist> (track) this clip originally came from


@dataclass
class FlattenedTimeline:
    video_refs: list
    audio_refs: list
    video_playlists: list   # every video-side playlist (track), for clearing/write-back
    audio_playlists: list   # every audio-side playlist (track), for clearing/write-back


def _resource_of(root, producer_id):
    """Return the resource path of a <chain>/<producer> id, or None if it's
    not a real media reference (e.g. a color/blank producer)."""
    for tag in ("chain", "producer"):
        for el in root.iter(tag):
            if el.get("id") != producer_id:
                continue
            resource, service = None, None
            for prop in el.findall("property"):
                if prop.get("name") == "resource":
                    resource = prop.text
                if prop.get("name") == "mlt_service":
                    service = prop.text
            if not resource or resource == "black":
                return None
            if service and "avformat" not in service:
                return None
            if not os.path.isabs(resource) or not resource.lower().endswith(VIDEO_EXTENSIONS):
                return None
            return resource
    return None


def _collect_side_playlists(root, hide_value):
    """Return, in document order, the playlists used as timeline tracks
    whose <track> element has hide == hide_value."""
    result = []
    for track in root.iter("track"):
        if track.get("hide") != hide_value:
            continue
        playlist = root.find(f".//playlist[@id='{track.get('producer')}']")
        if playlist is not None:
            result.append(playlist)
    return result


def _refs_from_playlists(root, playlists, fps):
    """Flatten a list of playlists (in order) into one gap-free ref list,
    dropping every <blank> - clips are always placed back-to-back in time
    (for speech-segment mapping), while remembering which playlist/track
    each clip actually came from (see `source_playlist`), so results can
    later be written back onto their original track."""
    tc_to_frames, _ = make_time_converters(fps)
    refs = []
    for playlist in playlists:
        for entry in playlist.findall("entry"):
            resource = _resource_of(root, entry.get("producer"))
            if resource is None:
                continue  # skip non-media / unsupported entries
            refs.append(ClipRef(
                chain_id=entry.get("producer"),
                resource=resource,
                in_frames=tc_to_frames(entry.get("in")),
                out_frames=tc_to_frames(entry.get("out")),
                template_entry=entry,
                source_playlist=playlist,
            ))
    return refs


def flatten_tracks(root, fps):
    """Analyze the project and flatten it to one video + one audio clip
    list. Raises RuntimeError (with an explanation) for layouts this
    script doesn't support (e.g. mismatched video/audio track content).
    """
    video_playlists = _collect_side_playlists(root, "audio")  # hide=audio -> picture tracks
    audio_playlists = _collect_side_playlists(root, "video")  # hide=video -> sound tracks

    if not video_playlists or not audio_playlists:
        raise RuntimeError(
            "Could not find both a video track and an audio track on the "
            "timeline (expected <track hide=\"audio\"> and <track hide=\"video\"> "
            "elements)."
        )

    video_refs = _refs_from_playlists(root, video_playlists, fps)
    audio_refs = _refs_from_playlists(root, audio_playlists, fps)

    if not video_refs or not audio_refs:
        raise RuntimeError("No usable media clips found on the video/audio tracks.")

    if len(video_refs) != len(audio_refs):
        raise RuntimeError(
            f"Video track has {len(video_refs)} clip(s) but audio track has "
            f"{len(audio_refs)}. This script requires the video and audio "
            "tracks to be cut identically (in sync) - independently edited "
            "tracks aren't supported."
        )
    for i, (v, a) in enumerate(zip(video_refs, audio_refs)):
        if (v.out_frames - v.in_frames) != (a.out_frames - a.in_frames):
            raise RuntimeError(
                f"Video and audio clip #{i + 1} have different lengths; "
                "the video and audio tracks must stay in sync."
            )

    # Every video/audio playlist is handed back as-is (untouched here);
    # write-back later clears + rewrites each one so clips end up back on
    # their ORIGINAL track (see write_track_entries in pipeline.py's caller).
    return FlattenedTimeline(video_refs, audio_refs, video_playlists, audio_playlists)


@dataclass
class FinalEntry:
    chain_id: str
    in_frames: int
    out_frames: int
    template_entry: ET.Element
    source_playlist: ET.Element  # original track this piece should be written back onto


def map_segments_to_refs(video_refs, audio_refs, speech_segments, fps):
    """Map speech segments (in seconds, over the concatenated/flattened
    timeline audio) back to real (chain, in_frames, out_frames) cuts.

    A segment that spans across a clip boundary is split into one piece
    per clip it touches, so the output always references real source
    frame ranges.
    """
    durations_s = [(r.out_frames - r.in_frames + 1) / fps for r in video_refs]
    offsets_s = []
    acc = 0.0
    for d in durations_s:
        offsets_s.append(acc)
        acc += d
    total_s = acc

    video_final, audio_final = [], []
    for seg in speech_segments:
        start_s = max(0.0, seg["start"])
        end_s = min(total_s, seg["end"])
        i = max(0, bisect.bisect_right(offsets_s, start_s) - 1)
        cur = start_s
        while cur < end_s and i < len(video_refs):
            clip_start = offsets_s[i]
            clip_end = clip_start + durations_s[i]
            piece_end = min(end_s, clip_end)
            if piece_end > cur:
                local_in = round((cur - clip_start) * fps)
                local_out = round((piece_end - clip_start) * fps) - 1
                if local_out >= local_in:
                    v, a = video_refs[i], audio_refs[i]
                    video_final.append(FinalEntry(
                        v.chain_id, v.in_frames + local_in, v.in_frames + local_out,
                        v.template_entry, v.source_playlist,
                    ))
                    audio_final.append(FinalEntry(
                        a.chain_id, a.in_frames + local_in, a.in_frames + local_out,
                        a.template_entry, a.source_playlist,
                    ))
            cur = piece_end
            i += 1
    return video_final, audio_final


def write_track_entries(playlists, final_entries, fps):
    """Write `final_entries` (already in new, silence-removed timeline
    chronological order) back onto their ORIGINAL tracks, so clips stay
    on the track they started on instead of all being collapsed onto a
    single track.

    `playlists` is every candidate playlist on this side (video or
    audio) - all of them are cleared first, even ones that end up with
    no surviving entries (e.g. a clip whose speech was entirely cut, or
    a track that's unused after --contiguous baking). For each track
    that does keep entries, a leading <blank> is inserted whenever an
    earlier stretch of the new timeline is occupied only by *other*
    tracks' entries, keeping every track aligned on the same new,
    compacted timeline.
    """
    _, frames_to_tc = make_time_converters(fps)
    for playlist in playlists:
        for child in list(playlist):
            playlist.remove(child)

    by_playlist = {}
    cursor = 0  # cumulative frame position on the NEW (compacted) timeline
    for fe in final_entries:
        duration = fe.out_frames - fe.in_frames + 1
        group = by_playlist.setdefault(id(fe.source_playlist), (fe.source_playlist, []))
        group[1].append((cursor, duration, fe))
        cursor += duration

    for playlist, items in by_playlist.values():
        pos = 0
        for start, duration, fe in items:
            if start > pos:
                ET.SubElement(playlist, "blank", {"length": frames_to_tc(start - pos)})
            entry = ET.SubElement(
                playlist, "entry",
                {"in": frames_to_tc(fe.in_frames), "out": frames_to_tc(fe.out_frames), "producer": fe.chain_id},
            )
            for child in fe.template_entry:
                entry.append(child)
            pos = start + duration
