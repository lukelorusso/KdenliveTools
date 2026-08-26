"""
AV-link ("groups") preservation.

Kdenlive visually links a clip's video and audio pieces together (the
"link/unlink" chain icon in the timeline) as a `"AVSplit"` entry inside
a project-wide "groups" tree, stored as a JSON array in a
`kdenlive:sequenceproperties.groups` <property> on the sequence's
<tractor> element (see Kdenlive's `GroupsModel::toJson()`/`fromJson()`
in src/timeline2/model/groupsmodel.cpp). Crucially, each leaf clip
reference in that JSON is NOT tied to the underlying producer/`<entry>`
at all - it's a bare `"<track position>:<start frame>:<sub layer>"`
string, re-resolved back to a clip purely by (track, position) when
Kdenlive reloads the project (`GroupsModel::fromJson()`:
`ptr->getClipByStartPosition(trackId, pos)`). That means ANY tool
(like this one) that shifts clips around - removing blanks, cutting
for speech - without also touching this JSON silently invalidates
every affected group: Kdenlive can't find a clip at the old (track,
position) anymore and the link is just gone when the project reopens,
with no warning. This module keeps that JSON in sync with whatever
this project's tools did to the timeline, so previously-linked
video/audio clips reopen still linked - see `finalize_av_links()`,
called once at the end of both kdenlive_speech_split.py's and
kdenlive_concat.py's pipelines.

This is deliberately independent of any single pipeline's internals
(it only reads the rewritten XML, not any of timeline.py's
ClipRef/FinalEntry bookkeeping) so the same `relink_colocated_av_clips()`
also works as a standalone repair pass over an already-broken project
(one that lost links from a run of this bug, or from manual editing) -
see the planned "relink orphan audio/video clips" tool.
"""

import json
import xml.etree.ElementTree as ET

from .timecode import make_time_converters
from .timeline import video_and_audio_side_playlists

GROUPS_PROPERTY_NAME = "kdenlive:sequenceproperties.groups"


def sequence_tractor(root):
    """The <tractor> that directly owns the timeline's <track> children
    (as opposed to any other nested/background tractor) - the one
    Kdenlive attaches `kdenlive:sequenceproperties.*` properties to.

    Identified via its background ("black_track") <track>: Kdenlive
    always creates one project-wide black/background clip (a
    <producer>/<chain> carrying a `kdenlive:playlistid` property equal
    to "black_track") and inserts it as the first <track> of the
    sequence tractor - this is the one reliable marker that
    distinguishes the REAL sequence tractor from Kdenlive's other
    nested tractors, in particular the per-track "mix" tractors it
    creates for a track that has overlapping clips (each of those is
    also just a plain <tractor> with <track> children, but none of them
    ever reference the black_track producer). Falls back to "first
    tractor with any <track> child" for projects that don't carry this
    marker (e.g. this project's own synthetic single-level test
    fixtures, or hand-written/very old project files)."""
    black_track_ids = {
        el.get("id")
        for el in root.iter()
        if el.tag in ("producer", "chain")
        and any(
            prop.get("name") == "kdenlive:playlistid" and prop.text == "black_track"
            for prop in el.findall("property")
        )
    }
    if black_track_ids:
        for tractor in root.iter("tractor"):
            if any(track.get("producer") in black_track_ids for track in tractor.findall("track")):
                return tractor
    for tractor in root.iter("tractor"):
        if tractor.find("track") is not None:
            return tractor
    return None


def _sequence_track_playlists(root, tractor):
    """Yield (position, playlist) for every real timeline track directly
    owned by `tractor` (the sequence tractor), in Kdenlive's own 0-based
    "track position" order (`TimelineModel::getTrackPosition()`, i.e.
    the index into `m_allTracks`) - position 0 is the first non-
    background track.

    Kdenlive represents a track that has overlapping/mixed clips as a
    NESTED per-track <tractor> (a <track> whose producer is itself a
    <tractor>, containing 1-2 <track hide=.../> children - one per
    overlapping playlist, joined by an MLT "mix" transition) rather
    than referencing a playlist directly. This is transparently
    unwrapped here so such a track still resolves to exactly ONE
    position, with all of its inner playlist(s) yielded at that same
    position - both other tools' code (concat.py/pipeline.py) already
    handles this correctly for gathering clips (via
    `collect_track_playlists()`'s recursive `root.iter("track")` walk),
    but that walk's enumeration order does NOT match Kdenlive's real
    per-track position numbering, which is why this module needs its
    own, independent walk instead of reusing it.

    The project-wide background ("black_track") <track>, if present, is
    skipped entirely rather than being counted as position 0 - matching
    how Kdenlive itself excludes it (it's inserted directly into the
    underlying MLT tractor at load time, but never registered as one of
    `m_allTracks`, which is what `getTrackPosition()`/
    `getTrackIndexFromPosition()` actually index into)."""
    position = 0
    for track in tractor.findall("track"):
        target_id = track.get("producer")
        playlist = root.find(f".//playlist[@id='{target_id}']")
        if playlist is not None:
            # Old/flat style: the sequence tractor's own <track> element
            # references a playlist directly.
            yield position, playlist
            position += 1
            continue
        inner_tractor = root.find(f".//tractor[@id='{target_id}']")
        if inner_tractor is None:
            # Neither a playlist nor a nested per-track tractor - this
            # is the background ("black_track") <track>; skip it
            # without consuming a track position.
            continue
        found_any = False
        for inner_track in inner_tractor.findall("track"):
            inner_playlist = root.find(f".//playlist[@id='{inner_track.get('producer')}']")
            if inner_playlist is not None:
                yield position, inner_playlist
                found_any = True
        if found_any:
            position += 1


def track_position_index(root):
    """{id(playlist): 0-based index}, in the same order Kdenlive assigns
    internal track positions - see `_sequence_track_playlists()`. Group
    leaf refs written using these indices resolve to the right track
    when Kdenlive reopens the project."""
    tractor = sequence_tractor(root)
    if tractor is None:
        return {}
    return {id(pl): pos for pos, pl in _sequence_track_playlists(root, tractor)}


def load_groups(root):
    """Return (tractor_element_or_None, property_element_or_None, parsed
    JSON list). A missing/empty property is treated as an empty list -
    a project with no clip groups at all is a normal, common case. An
    unparseable property is left completely alone (returned as an empty
    list, and `save_groups()` will only be reached if there's something
    new to add - see callers)."""
    tractor = sequence_tractor(root)
    if tractor is None:
        return None, None, []
    for prop in tractor.findall("property"):
        if prop.get("name") == GROUPS_PROPERTY_NAME:
            text = prop.text or ""
            if not text.strip():
                return tractor, prop, []
            try:
                data = json.loads(text)
            except ValueError:
                return tractor, prop, []
            return tractor, prop, (data if isinstance(data, list) else [])
    return tractor, None, []


def save_groups(root, tractor, prop, groups):
    """Write `groups` (parsed JSON list) back to the project, creating
    the property if it didn't already exist, or removing it if the
    project now has no groups left at all (avoids leaving a stray empty
    `[]` property behind)."""
    if tractor is None:
        return
    if not groups:
        if prop is not None:
            tractor.remove(prop)
        return
    text = json.dumps(groups, separators=(",", ":"))
    if prop is None:
        prop = ET.SubElement(tractor, "property", {"name": GROUPS_PROPERTY_NAME})
    prop.text = text


def _parse_leaf_data(data):
    """Parse a leaf's "track:position:subLayer" `data` string. Returns
    (track, position, sub_layer_str), or (None, None, None) if it isn't
    the expected numeric "track:position[:sub]" shape."""
    parts = (data or "").split(":")
    if len(parts) < 2:
        return None, None, None
    track_str, pos_str = parts[0], parts[1]
    if not track_str.lstrip("-").isdigit() or not pos_str.lstrip("-").isdigit():
        return None, None, None
    sub = parts[2] if len(parts) > 2 else "-1"
    return int(track_str), int(pos_str), sub


def _all_entry_positions(root, fps):
    """{(track_index, start_frame)} for every real <entry> currently
    sitting on any timeline track (video, audio, or otherwise) - i.e.
    every position a group leaf could still legitimately point to."""
    tc_to_frames, _ = make_time_converters(fps)
    tractor = sequence_tractor(root)
    if tractor is None:
        return set()
    positions = set()
    for idx, playlist in _sequence_track_playlists(root, tractor):
        pos = 0
        for child in playlist:
            if child.tag == "entry":
                positions.add((idx, pos))
                pos += tc_to_frames(child.get("out")) - tc_to_frames(child.get("in")) + 1
            elif child.tag == "blank":
                pos += tc_to_frames(child.get("length"))
    return positions


def prune_dangling_groups(root, fps):
    """Drop any group-tree leaf whose (track, position) no longer has a
    real <entry> starting there - i.e. this project's timeline was
    rewritten and that clip moved/was removed - and any group left with
    fewer than 2 members as a result (a "link" of 1 clip is meaningless).
    Leaves for kinds other than "clip" (composition/subtitle - never
    touched by this project's tools) are always left alone, since their
    positions aren't tracked here. Safe/idempotent to call on a project
    with no groups at all."""
    tractor, prop, groups = load_groups(root)
    if tractor is None or not groups:
        return

    valid_positions = _all_entry_positions(root, fps)

    def prune(node):
        if "children" not in node:
            if node.get("leaf") != "clip":
                return node
            track, pos, _ = _parse_leaf_data(node.get("data"))
            if track is None or (track, pos) in valid_positions:
                return node
            return None
        kids = [kept for child in node.get("children", []) if (kept := prune(child)) is not None]
        if len(kids) < 2:
            return None
        new_node = dict(node)
        new_node["children"] = kids
        return new_node

    new_groups = [kept for node in groups if (kept := prune(node)) is not None]
    save_groups(root, tractor, prop, new_groups)


def _grouped_positions(groups):
    """{(track, position)} already referenced by ANY existing group
    (whatever its type) - used to avoid touching clips the user (or a
    previous run) already deliberately grouped/linked."""
    result = set()

    def walk(node):
        if "children" not in node:
            if node.get("leaf") == "clip":
                track, pos, _ = _parse_leaf_data(node.get("data"))
                if track is not None:
                    result.add((track, pos))
            return
        for child in node.get("children", []):
            walk(child)

    for node in groups:
        walk(node)
    return result


def relink_colocated_av_clips(root, fps, begin_frame=None, end_frame=None):
    """(Re-)establish a Kdenlive "AVSplit" link between every video-side
    clip and audio-side clip that start at the exact same frame position
    on their respective tracks, as long as:
      - neither clip is already part of some other group (don't
        override deliberate/existing grouping decisions), and
      - the match is unambiguous: exactly one video-side clip AND
        exactly one audio-side clip start at that position (a position
        with more than one candidate on either side is left alone
        rather than guessed at).

    `begin_frame`/`end_frame` (both inclusive; `end_frame=None` means
    "to the end") optionally restrict which candidate positions are
    considered at all - a clip pair starting outside that window is
    left completely alone, exactly like both other tools' own
    `--begin`/`--end` (see `timecode.parse_range()`). Both default to
    None (`begin_frame` treated as 0), i.e. "consider the whole
    timeline" - the same default both other tools use when
    `--begin`/`--end` are omitted.

    This single rule is exactly what this project's own pipelines
    guarantee for the clips they themselves write (see
    write_track_entries()/write_track_entries_ranged() in timeline.py -
    a video/audio pair is always written with the same duration, so
    they always land at the same start position), but is intentionally
    conservative for arbitrary/hand-edited or previously-broken
    projects - see this module's docstring re: the standalone "relink
    orphan clips" use case.

    Returns the number of new links created.
    """
    begin_frame = begin_frame if begin_frame is not None else 0
    tc_to_frames, _ = make_time_converters(fps)
    track_idx = track_position_index(root)
    video_playlists, audio_playlists = video_and_audio_side_playlists(root)

    def positions_by_frame(playlists):
        by_pos = {}
        for playlist in playlists:
            idx = track_idx[id(playlist)]
            pos = 0
            for child in playlist:
                if child.tag == "entry":
                    by_pos.setdefault(pos, []).append(idx)
                    pos += tc_to_frames(child.get("out")) - tc_to_frames(child.get("in")) + 1
                elif child.tag == "blank":
                    pos += tc_to_frames(child.get("length"))
        return by_pos

    video_by_pos = positions_by_frame(video_playlists)
    audio_by_pos = positions_by_frame(audio_playlists)

    tractor, prop, groups = load_groups(root)
    already_grouped = _grouped_positions(groups)

    new_pairs = []
    for pos, v_tracks in video_by_pos.items():
        if pos < begin_frame or (end_frame is not None and pos > end_frame):
            continue
        a_tracks = audio_by_pos.get(pos)
        if len(v_tracks) != 1 or not a_tracks or len(a_tracks) != 1:
            continue
        v_key, a_key = (v_tracks[0], pos), (a_tracks[0], pos)
        if v_key in already_grouped or a_key in already_grouped:
            continue
        new_pairs.append((v_key, a_key))

    if not new_pairs:
        return 0

    for (v_track, v_pos), (a_track, a_pos) in new_pairs:
        groups.append({
            "type": "AVSplit",
            "children": [
                {"type": "Leaf", "leaf": "clip", "data": f"{v_track}:{v_pos}:-1"},
                {"type": "Leaf", "leaf": "clip", "data": f"{a_track}:{a_pos}:-1"},
            ],
        })
    save_groups(root, tractor, prop, groups)
    return len(new_pairs)


def finalize_av_links(root, fps):
    """Shared tail-end call for both pipelines, run once after all
    timeline rewriting is done: drop now-stale group references left
    behind by the edit, then re-establish video/audio links for
    whatever clips ended up co-located again. See module docstring."""
    prune_dangling_groups(root, fps)
    relink_colocated_av_clips(root, fps)
