"""
Unit tests for kdenlivetools/groups.py - the AV-link ("groups")
preservation fix.

Background/bug: Kdenlive stores a clip's video/audio "link" (the
timeline chain icon) as a JSON blob keyed ONLY by bare
"<track index>:<start frame>" (see groups.py's module docstring) - not
by clip identity. Both kdenlive_concat.py and kdenlive_speech_split.py
rewrite clip positions (removing blanks, cutting for speech), which
silently invalidated any such link without this fix: reopening the
edited project in Kdenlive showed some clips (whichever ones actually
moved) with their video/audio link gone.

These tests cover both the low-level groups.py functions (fast,
synthetic fixtures, no VAD/ffmpeg needed) and a full end-to-end run of
kdenlive_speech_split.py against the real test video (the only test in
this file that needs it - guarded by its own class-level skip check),
asserting that every surviving video/audio clip pair is linked in the
OUTPUT project, regardless of whether it was linked in the input.

Run with:
    python3 -m unittest discover -s test -v
"""

import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from helpers import (
    TEST_VIDEO, SYNTHETIC_FPS, build_multi_track_project, build_nested_mix_track_project,
    build_single_clip_project, get_av_groups, set_av_groups, test_video_fps,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kdenlivetools.concat import run as concat_run  # noqa: E402
from kdenlivetools.groups import (  # noqa: E402
    prune_dangling_groups, relink_colocated_av_clips, sequence_tractor, track_position_index,
)
from kdenlivetools.pipeline import run as pipeline_run  # noqa: E402
from kdenlivetools.timecode import frames_to_smpte_timecode, make_time_converters  # noqa: E402


class TmpProjectTestCase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="kdt_groups_test_")
        self.project_path = os.path.join(self.tmpdir, "project.kdenlive")

    def tearDown(self):
        for name in os.listdir(self.tmpdir):
            os.remove(os.path.join(self.tmpdir, name))
        os.rmdir(self.tmpdir)


# ---------------------------------------------------------------------------
# Low-level groups.py behaviour against synthetic multi-track fixtures.
# Track index convention (see build_multi_track_project): all video
# tracks first (document order), then all audio tracks - a 2-track
# layout gives video0=0, video1=1, audio0=2, audio1=3.
# ---------------------------------------------------------------------------

class TestPruneDanglingGroups(TmpProjectTestCase):
    def test_stale_leaf_position_is_dropped(self):
        # track 0 (video0): one clip at position 50 (after a leading blank).
        layout = [[("blank", 50), ("clip", 0, 99)]]
        build_multi_track_project(self.project_path, layout)
        tree = ET.parse(self.project_path)
        root = tree.getroot()
        # Pretend a group already links video0@50 with audio0@50 (matches
        # the clip's real pre-edit position).
        set_av_groups(root, [((0, 50), (1, 50))])

        # Now simulate an edit that moved the clip without going through
        # finalize_av_links (i.e. the pre-fix bug): the group's stale
        # leaf (pos 50) no longer matches any real clip.
        _, frames_to_tc = make_time_converters(SYNTHETIC_FPS)
        for playlist_id in ("video0", "audio0"):
            playlist = root.find(f".//playlist[@id='{playlist_id}']")
            for child in list(playlist):
                playlist.remove(child)
            ET.SubElement(playlist, "entry", {
                "in": frames_to_tc(0), "out": frames_to_tc(99),
            })  # now starts at 0, not 50

        prune_dangling_groups(root, SYNTHETIC_FPS)
        self.assertEqual(get_av_groups(root), set(), "stale (track, position) leaf must be dropped")

    def test_still_valid_group_is_left_alone(self):
        layout = [[("clip", 0, 99)]]
        build_multi_track_project(self.project_path, layout)
        tree = ET.parse(self.project_path)
        root = tree.getroot()
        set_av_groups(root, [((0, 0), (1, 0))])  # matches the real (untouched) clip position

        prune_dangling_groups(root, SYNTHETIC_FPS)
        self.assertEqual(get_av_groups(root), {frozenset({(0, 0), (1, 0)})})


class TestRelinkColocatedAvClips(TmpProjectTestCase):
    def test_unlinked_colocated_clips_get_linked(self):
        layout = [[("clip", 0, 99)]]
        build_multi_track_project(self.project_path, layout)  # no pre-existing groups at all
        tree = ET.parse(self.project_path)
        root = tree.getroot()

        created = relink_colocated_av_clips(root, SYNTHETIC_FPS)
        self.assertEqual(created, 1)
        self.assertEqual(get_av_groups(root), {frozenset({(0, 0), (1, 0)})})

    def test_ambiguous_position_is_left_unlinked(self):
        # Two video tracks both have a clip starting at frame 0 - which
        # one belongs with the (single) audio clip at frame 0 is
        # genuinely ambiguous, so neither should be auto-linked.
        layout = [[("clip", 0, 99)], [("clip", 0, 49)]]
        build_multi_track_project(self.project_path, layout)
        tree = ET.parse(self.project_path)
        root = tree.getroot()
        # Remove the audio1 clip so there's exactly one ambiguous video
        # side (video0, video1) vs one clean audio side (audio0) - still
        # 2 video candidates at position 0.
        audio1 = root.find(".//playlist[@id='audio1']")
        for child in list(audio1):
            audio1.remove(child)

        created = relink_colocated_av_clips(root, SYNTHETIC_FPS)
        self.assertEqual(created, 0)
        self.assertEqual(get_av_groups(root), set())

    def test_already_grouped_clip_is_not_touched(self):
        layout = [[("clip", 0, 99)]]
        build_multi_track_project(self.project_path, layout)
        tree = ET.parse(self.project_path)
        root = tree.getroot()
        # Deliberately link video0@0 to something else entirely (not its
        # natural audio0@0 partner) - relink must not override it.
        set_av_groups(root, [((0, 0), (1, 999))])

        relink_colocated_av_clips(root, SYNTHETIC_FPS)
        self.assertEqual(get_av_groups(root), {frozenset({(0, 0), (1, 999)})})


# ---------------------------------------------------------------------------
# Regression coverage for the nested "per-track mix tractor" structure a
# real, actively-edited Kdenlive project actually uses (see
# build_nested_mix_track_project()'s docstring). This is what all the
# fixtures above never exercise - `sequence_tractor()` used to pick the
# WRONG tractor on this structure (the first per-track tractor rather
# than the real sequence tractor), and `track_position_index()` used to
# number tracks by an arbitrary document-order walk that didn't match
# Kdenlive's real per-track numbering - together these caused
# `relink_colocated_av_clips()` to link two clips on the SAME side
# (e.g. two video tracks) together instead of a real video/audio pair,
# exactly the "link is gone/wrong after running the script" bug
# reported against a real project.
# ---------------------------------------------------------------------------

class TestNestedMixTractorStructure(TmpProjectTestCase):
    def test_sequence_tractor_is_the_one_with_kdenlive_uuid(self):
        layout = [[("clip", 0, 99)]]
        build_nested_mix_track_project(self.project_path, layout)
        tree = ET.parse(self.project_path)
        root = tree.getroot()

        tractor = sequence_tractor(root)
        self.assertIsNotNone(tractor)
        self.assertEqual(tractor.get("id"), "sequence_tractor")

    def test_track_positions_skip_the_background_track_and_unwrap_mix_tractors(self):
        # 2 V/A track pairs -> 4 real tracks: video0, audio0, video1, audio1
        # (interleaved per-track order, as build_nested_mix_track_project
        # emits it) at positions 0, 1, 2, 3 - NOT counting the
        # background ("black_track") <track> that comes first in the
        # sequence tractor's own <track> list.
        layout = [[("clip", 0, 99)], [("clip", 0, 49)]]
        build_nested_mix_track_project(self.project_path, layout)
        tree = ET.parse(self.project_path)
        root = tree.getroot()

        index = track_position_index(root)
        positions = sorted(index.values())
        self.assertEqual(positions, [0, 1, 2, 3], "background track must not be counted as a position")

        video0 = root.find(".//playlist[@id='video0']")
        audio0 = root.find(".//playlist[@id='audio0']")
        video1 = root.find(".//playlist[@id='video1']")
        audio1 = root.find(".//playlist[@id='audio1']")
        self.assertEqual(index[id(video0)], 0)
        self.assertEqual(index[id(audio0)], 1)
        self.assertEqual(index[id(video1)], 2)
        self.assertEqual(index[id(audio1)], 3)

    def test_relink_pairs_video_with_its_own_audio_not_another_video_track(self):
        # The exact real-world symptom: with the nested/mix-tractor
        # structure, a naive/wrong track-position scheme can pair up two
        # video-side tracks (or two audio-side tracks) instead of a true
        # video/audio pair. Assert the resulting group always contains
        # exactly one video-side and one audio-side track position.
        layout = [[("clip", 0, 99)], [("blank", 100), ("clip", 0, 49)]]
        build_nested_mix_track_project(self.project_path, layout)
        tree = ET.parse(self.project_path)
        root = tree.getroot()

        created = relink_colocated_av_clips(root, SYNTHETIC_FPS)
        self.assertEqual(created, 2)

        index = track_position_index(root)
        video_positions = {index[id(root.find(f".//playlist[@id='video{i}']"))] for i in range(2)}
        audio_positions = {index[id(root.find(f".//playlist[@id='audio{i}']"))] for i in range(2)}

        for group in get_av_groups(root):
            self.assertEqual(len(group), 2)
            tracks = {track for track, _pos in group}
            self.assertEqual(
                len(tracks & video_positions), 1,
                f"group {group} must contain exactly one video-side track, got tracks {tracks}",
            )
            self.assertEqual(
                len(tracks & audio_positions), 1,
                f"group {group} must contain exactly one audio-side track, got tracks {tracks}",
            )

    def test_concat_preserves_links_on_nested_mix_tractor_project(self):
        # End-to-end: kdenlive_concat.py must still (re-)establish
        # correct video/audio links (not video/video ones) when run
        # against a project using the real nested tractor structure.
        layout = [[("blank", 50), ("clip", 0, 99)], [("clip", 0, 49), ("blank", 25), ("clip", 0, 24)]]
        build_nested_mix_track_project(self.project_path, layout)

        result_tree = concat_run(self.project_path)
        result_root = result_tree.getroot()

        index = track_position_index(result_root)
        video_positions = {index[id(result_root.find(f".//playlist[@id='video{i}']"))] for i in range(2)}
        audio_positions = {index[id(result_root.find(f".//playlist[@id='audio{i}']"))] for i in range(2)}

        groups = get_av_groups(result_root)
        self.assertTrue(groups, "expected at least one AV link to be (re-)established")
        for group in groups:
            tracks = {track for track, _pos in group}
            self.assertEqual(len(tracks & video_positions), 1)
            self.assertEqual(len(tracks & audio_positions), 1)


# ---------------------------------------------------------------------------
# End-to-end: kdenlive_concat.py must keep (or (re-)establish) the
# video/audio link for every clip it moves.
# ---------------------------------------------------------------------------

class TestConcatPreservesAvLinks(TmpProjectTestCase):
    def test_existing_link_follows_clip_to_its_new_position(self):
        # Clip starts at frame 50 pre-edit; after blank removal it moves
        # to frame 0. A pre-existing link at the OLD position must
        # resolve to the NEW one, not vanish.
        layout = [[("blank", 50), ("clip", 0, 99)]]
        build_multi_track_project(self.project_path, layout)
        tree = ET.parse(self.project_path)
        root = tree.getroot()
        set_av_groups(root, [((0, 50), (1, 50))])
        tree.write(self.project_path, encoding="utf-8", xml_declaration=True)

        result_tree = concat_run(self.project_path)
        result_root = result_tree.getroot()
        self.assertEqual(get_av_groups(result_root), {frozenset({(0, 0), (1, 0)})})

    def test_previously_unlinked_clip_becomes_linked(self):
        # No pre-existing group at all - the fix must still leave the
        # single surviving video/audio pair linked afterward ("keep this
        # link no matter what" also covers clips that were never
        # explicitly linked but sit on the matching video/audio tracks).
        layout = [[("blank", 50), ("clip", 0, 99), ("blank", 30), ("clip", 200, 299)]]
        build_multi_track_project(self.project_path, layout)

        result_tree = concat_run(self.project_path)
        result_root = result_tree.getroot()
        # Two clips end up back-to-back at positions 0 and 100.
        self.assertEqual(get_av_groups(result_root), {
            frozenset({(0, 0), (1, 0)}),
            frozenset({(0, 100), (1, 100)}),
        })

    def test_multi_track_links_all_resolve_to_new_positions(self):
        layout = [
            [("blank", 50), ("clip", 0, 99), ("blank", 30), ("clip", 200, 299)],  # video0/audio0: 2 clips
            [("blank", 400), ("clip", 500, 649)],                                  # video1/audio1: 1 clip
        ]
        build_multi_track_project(self.project_path, layout)
        tree = ET.parse(self.project_path)
        root = tree.getroot()
        # track order: video0=0, video1=1, audio0=2, audio1=3
        set_av_groups(root, [((0, 50), (2, 50)), ((0, 130), (2, 130)), ((1, 400), (3, 400))])
        tree.write(self.project_path, encoding="utf-8", xml_declaration=True)

        result_tree = concat_run(self.project_path)
        result_root = result_tree.getroot()
        self.assertEqual(get_av_groups(result_root), {
            frozenset({(0, 0), (2, 0)}),
            frozenset({(0, 100), (2, 100)}),
            frozenset({(1, 200), (3, 200)}),
        })

    def test_ranged_mode_relinks_shifted_clips(self):
        # Ranged concat only removes blanks INSIDE [begin, end]; content
        # after `end` ripples earlier - any link on a clip that shifted
        # must follow it.
        layout = [[("clip", 0, 49), ("blank", 100), ("clip", 100, 149)]]
        build_multi_track_project(self.project_path, layout)
        tree = ET.parse(self.project_path)
        root = tree.getroot()
        set_av_groups(root, [((0, 150), (1, 150))])  # the second clip, pre-edit
        tree.write(self.project_path, encoding="utf-8", xml_declaration=True)

        result_tree = concat_run(self.project_path, begin=frames_to_smpte_timecode(0, SYNTHETIC_FPS))
        result_root = result_tree.getroot()
        # The blank (frames 50-149) is entirely removed -> second clip
        # shifts from 150 to 50; the first clip (never explicitly linked
        # before) also ends up (re-)linked, since it's still a valid
        # co-located video/audio pair - see relink_colocated_av_clips().
        self.assertEqual(get_av_groups(result_root), {
            frozenset({(0, 0), (1, 0)}),
            frozenset({(0, 50), (1, 50)}),
        })


# ---------------------------------------------------------------------------
# End-to-end: kdenlive_speech_split.py must link every kept video/audio
# segment pair, even though VAD physically cuts/splits clips.
# ---------------------------------------------------------------------------

class TestSpeechSplitPreservesAvLinks(TmpProjectTestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(TEST_VIDEO):
            raise unittest.SkipTest(f"test video not found: {TEST_VIDEO}")
        cls.TEST_VIDEO_FPS = test_video_fps()

    def test_every_kept_segment_pair_is_linked(self):
        build_single_clip_project(self.project_path, resource=TEST_VIDEO, fps=self.TEST_VIDEO_FPS)
        tree = ET.parse(self.project_path)
        root = tree.getroot()
        set_av_groups(root, [((0, 0), (1, 0))])  # the original, single, un-cut clip
        tree.write(self.project_path, encoding="utf-8", xml_declaration=True)

        result_tree = pipeline_run(
            self.project_path, threshold=-1.0, pad_ms=0,  # keep 100% of audio as speech (deterministic)
        )
        result_root = result_tree.getroot()

        video0 = result_root.find(".//playlist[@id='playlist0']")
        audio0 = result_root.find(".//playlist[@id='playlist1']")
        video_starts = self._entry_start_positions(video0)
        audio_starts = self._entry_start_positions(audio0)
        self.assertTrue(video_starts, "expected at least one kept clip")
        self.assertEqual(video_starts, audio_starts, "video/audio cut points must line up")

        expected_links = {frozenset({(0, pos), (1, pos)}) for pos in video_starts}
        self.assertEqual(get_av_groups(result_root), expected_links)

    @classmethod
    def _entry_start_positions(cls, playlist):
        from kdenlivetools.timecode import make_time_converters
        tc_to_frames, _ = make_time_converters(cls.TEST_VIDEO_FPS)
        positions = []
        pos = 0
        for child in playlist:
            if child.tag == "entry":
                positions.append(pos)
                pos += tc_to_frames(child.get("out")) - tc_to_frames(child.get("in")) + 1
            elif child.tag == "blank":
                pos += tc_to_frames(child.get("length"))
        return positions


if __name__ == "__main__":
    unittest.main()
