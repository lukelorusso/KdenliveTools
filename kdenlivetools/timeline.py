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
import copy
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from .timecode import make_time_converters

VIDEO_EXTENSIONS = (
    ".mp4", ".mov", ".mkv", ".avi", ".m4v", ".mts", ".mxf", ".webm", ".insv",
)

# A "timewarp" producer (MLT's native speed-change wrapper, as used by
# Kdenlive's "Change Speed" and by this project's own --speed option) has
# resource="<speed>:<real path>", e.g. "1.1:/path/to/clip.mp4", instead of
# a plain path, plus (usually) separate "warp_resource"/"warp_speed"
# properties carrying the same two values individually. This pattern is
# the fallback used to recover both from the combined resource string
# when those separate properties aren't present.
_TIMEWARP_RESOURCE_RE = re.compile(r"^(-?\d+(?:\.\d+)?):(.+)$")


@dataclass
class ClipRef:
    chain_id: str            # producer id to reuse when rebuilding entries
    resource: str             # absolute path to the source media file
    in_frames: int             # first frame used (inclusive)
    out_frames: int             # last frame used (inclusive)
    template_entry: ET.Element   # original <entry>, for copying its child properties
    source_playlist: ET.Element  # the <playlist> (track) this clip originally came from
    speed: float = 1.0             # underlying producer's playback speed (timewarp); 1.0 = normal


@dataclass
class FlattenedTimeline:
    video_refs: list
    audio_refs: list
    video_playlists: list   # every video-side playlist (track), for clearing/write-back
    audio_playlists: list   # every audio-side playlist (track), for clearing/write-back


def _build_producer_index(root):
    """Map every <chain>/<producer> id to its element, scanning the tree
    ONCE - built by refs_from_entries() and reused for every clip it
    resolves, instead of each _producer_media_info() call re-scanning the
    whole tree for a single id (which made building refs O(clips *
    producers) on projects with many clips/tracks).

    <chain> is iterated before <producer>, and an id already present is
    never overwritten, to preserve the original lookup's tie-break rule
    (a <chain> match always wins over a same-id <producer>, regardless of
    document order) in the unlikely case both tags reuse the same id.
    """
    index = {}
    for tag in ("chain", "producer"):
        for el in root.iter(tag):
            el_id = el.get("id")
            if el_id is not None and el_id not in index:
                index[el_id] = el
    return index


def _producer_media_info(el):
    """Return (resource, speed) for a resolved <chain>/<producer> element
    (see `_build_producer_index()`), or None if it's not a real media
    reference (e.g. a color/blank producer, or an id with no matching
    element at all).

    Recognizes plain "avformat" clips (speed always 1.0) as well as
    "timewarp"-wrapped ones (Kdenlive's native "Change Speed", also
    produced by this project's own --speed option), so already
    speed-changed clips are still treated as real media rather than being
    silently skipped. `speed` is the underlying producer's playback speed
    factor: frame N of the warped/timeline domain corresponds to real
    source frame N*speed (see speed.py's warp_frame/warp_range for the
    precise mapping) - callers that read real seconds/frames directly off
    the source file (audio extraction, --contiguous baking) must multiply
    by this factor first.
    """
    if el is not None:
        props = {p.get("name"): p.text for p in el.findall("property") if p.get("name")}
        resource = props.get("resource")
        service = props.get("mlt_service")
        if not resource or resource == "black":
            return None

        speed = 1.0
        if service == "timewarp":
            prefix_match = _TIMEWARP_RESOURCE_RE.match(resource)
            warp_resource = props.get("warp_resource")
            warp_speed = props.get("warp_speed")
            if warp_resource:
                resource = warp_resource
            elif prefix_match:
                resource = prefix_match.group(2)
            else:
                return None  # unrecognized timewarp resource format
            if warp_speed is not None:
                try:
                    speed = float(warp_speed)
                except ValueError:
                    speed = 1.0
            elif prefix_match:
                speed = float(prefix_match.group(1))
        elif service and "avformat" not in service:
            return None

        if not os.path.isabs(resource) or not resource.lower().endswith(VIDEO_EXTENSIONS):
            return None
        return resource, speed
    return None


def collect_track_playlists(root):
    """Return, in document order, every playlist used as a timeline track
    (<track> element - either hide="audio" or hide="video"), regardless
    of side. Unlike _collect_side_playlists(), this doesn't distinguish
    video from audio - used by operations that process every track
    independently (see kdenlive_concat.py's --begin/--end ranged mode)."""
    result = []
    seen_ids = set()
    for track in root.iter("track"):
        playlist_id = track.get("producer")
        if playlist_id in seen_ids:
            continue
        playlist = root.find(f".//playlist[@id='{playlist_id}']")
        if playlist is not None:
            result.append(playlist)
            seen_ids.add(playlist_id)
    return result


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


def video_and_audio_side_playlists(root):
    """Public wrapper around `_collect_side_playlists()` for callers
    outside this module (see groups.py's AV-link relinking, which needs
    to identify the video-side/audio-side tracks without going through
    the full `flatten_tracks()` validation)."""
    return _collect_side_playlists(root, "audio"), _collect_side_playlists(root, "video")


def refs_from_entries(root, entry_playlist_pairs, fps):
    """Build ClipRefs from an explicit ordered list of (entry, playlist)
    pairs. Shared by flatten_tracks() (every <entry> of each whole-track
    playlist) and the --begin/--end ranged mode in pipeline.py (just the
    in-range subset/pieces produced by split_playlist_by_range()) - so
    both go through the exact same producer/speed lookup logic."""
    tc_to_frames, _ = make_time_converters(fps)
    producer_index = _build_producer_index(root)  # built once, reused for every entry below
    refs = []
    for entry, playlist in entry_playlist_pairs:
        info = _producer_media_info(producer_index.get(entry.get("producer")))
        if info is None:
            continue  # skip non-media / unsupported entries
        resource, speed = info
        refs.append(ClipRef(
            chain_id=entry.get("producer"),
            resource=resource,
            in_frames=tc_to_frames(entry.get("in")),
            out_frames=tc_to_frames(entry.get("out")),
            template_entry=entry,
            source_playlist=playlist,
            speed=speed,
        ))
    return refs


def _refs_from_playlists(root, playlists, fps):
    """Flatten a list of playlists (in order) into one gap-free ref list,
    dropping every <blank> - clips are always placed back-to-back in time
    (for speech-segment mapping), while remembering which playlist/track
    each clip actually came from (see `source_playlist`), so results can
    later be written back onto their original track."""
    pairs = [(entry, playlist) for playlist in playlists for entry in playlist.findall("entry")]
    return refs_from_entries(root, pairs, fps)


def validate_matched_refs(video_refs, audio_refs):
    """Shared validation: `video_refs`/`audio_refs` must pair up 1:1, with
    matching per-pair duration and playback speed - used by both
    flatten_tracks() (the whole project) and pipeline.py's --begin/--end
    ranged mode (just the in-range subset). Raises RuntimeError (with an
    explanation) otherwise; doesn't check for emptiness (a ranged run
    with nothing in range is a valid no-op, not an error - callers check
    that separately before calling this)."""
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
        if v.speed != a.speed:
            raise RuntimeError(
                f"Video and audio clip #{i + 1} have different playback "
                f"speeds ({v.speed}x vs {a.speed}x); the video and audio "
                "tracks must stay in sync."
            )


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

    validate_matched_refs(video_refs, audio_refs)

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
    speed: float = 1.0              # carried over from the source ClipRef (see above)


def map_segments_to_refs(video_refs, audio_refs, speech_segments, fps):
    """Map speech segments (in REAL seconds, over the concatenated/flattened
    timeline audio - see pipeline.py's extraction, which already accounts
    for any pre-existing timewarp speed) back to real (chain, in_frames,
    out_frames) cuts, in each clip's own (possibly warped) frame domain.

    A segment that spans across a clip boundary is split into one piece
    per clip it touches, so the output always references real source
    frame ranges.
    """
    # Real (not warped) duration of each clip, matching the real-seconds
    # audio actually fed to VAD (a timewarp-sped clip's warped frame count
    # covers MORE or LESS real time depending on its speed factor).
    durations_s = [(r.out_frames - r.in_frames + 1) * r.speed / fps for r in video_refs]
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
                v, a = video_refs[i], audio_refs[i]
                # Real-seconds offsets within the clip need to be converted
                # back to the clip's own (warped) frame domain by dividing
                # by its speed (inverse of the *speed multiply used above
                # and in pipeline.py's audio extraction).
                local_in = round((cur - clip_start) * fps / v.speed)
                local_out = round((piece_end - clip_start) * fps / v.speed) - 1
                if local_out >= local_in:
                    video_final.append(FinalEntry(
                        v.chain_id, v.in_frames + local_in, v.in_frames + local_out,
                        v.template_entry, v.source_playlist, v.speed,
                    ))
                    audio_final.append(FinalEntry(
                        a.chain_id, a.in_frames + local_in, a.in_frames + local_out,
                        a.template_entry, a.source_playlist, a.speed,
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


def _clone_entry_range(template, new_in, new_out, frames_to_tc):
    """Clone `template` (an original <entry>) with a different in/out
    range but the same producer and child properties/filters - used to
    split a single <entry> that straddles a --begin/--end boundary into
    up to 3 sibling pieces (see split_playlist_by_range()). Children are
    deep-copied since more than one clone of the same template may be
    created (before/mid/after), and a single Element can't safely be
    shared as a child of multiple parents."""
    clone = ET.Element("entry", {
        "producer": template.get("producer"), "in": frames_to_tc(new_in), "out": frames_to_tc(new_out),
    })
    for child in template:
        clone.append(copy.deepcopy(child))
    return clone


def split_playlist_by_range(playlist, begin_frame, end_frame, tc_to_frames, frames_to_tc):
    """Walk `playlist`'s ORIGINAL children (not yet mutated) in order,
    tracking each child's real (pre-edit) position, and split them into
    three groups relative to [begin_frame, end_frame] (both inclusive;
    `end_frame` may be None for "to the end"):

      - before: original <blank>/<entry> elements entirely before
        `begin_frame`, kept EXACTLY as-is.
      - in_range_entries: the portion of each <entry> that overlaps
        [begin_frame, end_frame]. Unlike a <blank>, an <entry> straddling
        a range boundary is NOT dropped/kept whole - it's SPLIT at the
        boundary (mirroring what Kdenlive's own razor tool would do): the
        outside portion(s) become new, shorter <entry> clones (same
        producer/child properties, adjusted in/out) appended to `before`/
        `after`, and only the inside portion is returned here. This
        matters a lot for projects where a long recording is still one
        single, un-cut <entry> spanning most/all of the timeline - without
        splitting, --begin/--end would have no real effect on it at all.
      - after: original <blank>/<entry> elements entirely after
        `end_frame`, kept EXACTLY as-is (symmetric to `before`).

    <blank>s straddling a boundary are trimmed down to just their
    portion(s) outside the range (the inside portion is simply dropped -
    that's the "space removed" itself, unlike a clip's inside portion,
    which still needs to be fed through VAD/cutting/speed).

    Used by kdenlive_speech_split.py's --begin/--end ranged mode: only
    `in_range_entries` get fed through VAD/cutting/speed (via
    timeline.refs_from_entries()); `before`/`after` are written straight
    back, untouched (see write_track_entries_ranged()).
    """
    before, in_range_entries, after = [], [], []
    pos = 0
    for child in list(playlist):
        if child.tag == "entry":
            entry_in = tc_to_frames(child.get("in"))
            entry_out = tc_to_frames(child.get("out"))
            length = entry_out - entry_in + 1
            child_start, child_end = pos, pos + length - 1
            pos += length
            if child_end < begin_frame:
                before.append(child)
            elif end_frame is not None and child_start > end_frame:
                after.append(child)
            else:
                overlap_start = max(child_start, begin_frame)
                overlap_end = min(child_end, end_frame) if end_frame is not None else child_end
                before_len = overlap_start - child_start
                after_len = child_end - overlap_end
                split = before_len > 0 or after_len > 0
                if before_len > 0:
                    before.append(_clone_entry_range(child, entry_in, entry_in + before_len - 1, frames_to_tc))
                mid_in, mid_out = entry_in + before_len, entry_out - after_len
                in_range_entries.append(_clone_entry_range(child, mid_in, mid_out, frames_to_tc) if split else child)
                if after_len > 0:
                    after.append(_clone_entry_range(child, entry_out - after_len + 1, entry_out, frames_to_tc))
        elif child.tag == "blank":
            length = tc_to_frames(child.get("length"))
            child_start, child_end = pos, pos + length - 1
            pos += length
            if child_end < begin_frame:
                before.append(child)
            elif end_frame is not None and child_start > end_frame:
                after.append(child)
            else:
                kept_before = max(0, min(length, begin_frame - child_start))
                kept_after = max(0, min(length, child_end - end_frame)) if end_frame is not None else 0
                if kept_before > 0:
                    before.append(ET.Element("blank", {"length": frames_to_tc(kept_before)}))
                if kept_after > 0:
                    after.append(ET.Element("blank", {"length": frames_to_tc(kept_after)}))
        else:
            # Unknown/other child type - extremely unlikely in a real
            # Kdenlive playlist; keep it wherever it currently sits
            # relative to the range rather than risk dropping it.
            before.append(child) if pos <= begin_frame else after.append(child)
    return before, in_range_entries, after


def write_track_entries_ranged(playlists, before_map, after_map, final_entries, fps):
    """Like write_track_entries(), but for --begin/--end ranged mode:
    each playlist is rebuilt as [that playlist's own `before_map` nodes,
    unchanged] + [its share of the new, gap-free, cut `final_entries`]
    + [its own `after_map` nodes, unchanged] - so untouched clips outside
    the range keep their exact original XML, and the in-range clips are
    concatenated immediately in between (with no extra blank at the
    seam), which is exactly what "shifts the after-range clips earlier
    by however much space was removed" in practice.

    `before_map`/`after_map`: {id(playlist): [elements]}, as produced by
    split_playlist_by_range() for each playlist.
    """
    _, frames_to_tc = make_time_converters(fps)
    for playlist in playlists:
        for child in list(playlist):
            playlist.remove(child)

    by_playlist = {}
    for fe in final_entries:
        group = by_playlist.setdefault(id(fe.source_playlist), (fe.source_playlist, []))
        group[1].append(fe)

    for playlist in playlists:
        for child in before_map.get(id(playlist), []):
            playlist.append(child)
        for fe in by_playlist.get(id(playlist), (None, []))[1]:
            entry = ET.SubElement(
                playlist, "entry",
                {"in": frames_to_tc(fe.in_frames), "out": frames_to_tc(fe.out_frames), "producer": fe.chain_id},
            )
            for child in fe.template_entry:
                entry.append(child)
        for child in after_map.get(id(playlist), []):
            playlist.append(child)
