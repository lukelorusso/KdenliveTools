"""
Unit tests for kdenlive_concat.py, exercising the real concat pipeline
against synthetic multi-track/multi-clip .kdenlive projects (built with
test/helpers.py's build_multi_track_project()) wrapping the real test
video (testvideo_540p60.mp4, alongside this file).

No VAD/ffmpeg is involved here (concat.py is pure XML surgery), so
these tests are fast and don't need the full dependency stack that
kdenlive_speech_split.py's tests require.

Run with:
    python3 -m unittest discover -s test -v
(from the repo root), or simply:
    python3 test/test_kdenlive_concat.py
"""

import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from helpers import (
    CONCAT_ENTRY_SCRIPT, TEST_VIDEO, TEST_VIDEO_FPS,
    build_multi_track_project, build_single_clip_project,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kdenlivetools.concat import run as concat_run  # noqa: E402
from kdenlivetools.speed import build_timewarp_producer  # noqa: E402
from kdenlivetools.timecode import frames_to_smpte_timecode, make_time_converters  # noqa: E402


def setUpModule():
    if not os.path.isfile(TEST_VIDEO):
        raise unittest.SkipTest(f"test video not found: {TEST_VIDEO}")


class TmpProjectTestCase(unittest.TestCase):
    """Each test gets its own throwaway directory (concat.py mutates the
    project in memory only, but a couple of tests also invoke the real
    CLI subprocess, which writes an output file next to the project)."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="kdt_concat_test_")
        self.project_path = os.path.join(self.tmpdir, "project.kdenlive")

    def tearDown(self):
        for name in os.listdir(self.tmpdir):
            os.remove(os.path.join(self.tmpdir, name))
        os.rmdir(self.tmpdir)

    @staticmethod
    def _entries_and_blanks(playlist):
        return [(child.tag, dict(child.attrib)) for child in playlist]

    @staticmethod
    def _frames(tc, fps=TEST_VIDEO_FPS):
        tc_to_frames, _ = make_time_converters(fps)
        return tc_to_frames(tc)


# ---------------------------------------------------------------------------
# Single track, single clip: nothing to remove - output must be a no-op.
# ---------------------------------------------------------------------------

class TestSingleClipIsUnchanged(TmpProjectTestCase):
    def test_single_contiguous_clip_is_left_alone(self):
        build_single_clip_project(self.project_path, frames=300)
        tree = concat_run(self.project_path)
        root = tree.getroot()
        video0 = root.find(".//playlist[@id='playlist0']")
        entries = [c for c in video0 if c.tag == "entry"]
        self.assertEqual(len(entries), 1)
        self.assertEqual(self._frames(entries[0].get("in")), 0)
        self.assertEqual(self._frames(entries[0].get("out")), 299)


# ---------------------------------------------------------------------------
# Single track, multiple clips separated by blanks: blanks must be
# removed, clips packed back-to-back, in their original order.
# ---------------------------------------------------------------------------

class TestSingleTrackBlankRemoval(TmpProjectTestCase):
    def test_blanks_removed_clips_packed_back_to_back(self):
        layout = [
            [("blank", 50), ("clip", 0, 99), ("blank", 30), ("clip", 200, 299), ("blank", 20), ("clip", 400, 449)],
        ]
        build_multi_track_project(self.project_path, layout)
        tree = concat_run(self.project_path)
        root = tree.getroot()
        video0 = root.find(".//playlist[@id='video0']")
        entries = [c for c in video0 if c.tag == "entry"]
        blanks = [c for c in video0 if c.tag == "blank"]

        self.assertEqual(len(blanks), 0, "no blanks should remain within a single track")
        self.assertEqual(len(entries), 3)
        # Original clip content (in/out) must be preserved untouched...
        self.assertEqual([(self._frames(e.get("in")), self._frames(e.get("out"))) for e in entries],
                          [(0, 99), (200, 299), (400, 449)])

    def test_new_total_duration_equals_sum_of_clip_lengths(self):
        layout = [
            [("blank", 50), ("clip", 0, 99), ("blank", 30), ("clip", 200, 299)],
        ]
        build_multi_track_project(self.project_path, layout)
        tree = concat_run(self.project_path)
        root = tree.getroot()
        video0 = root.find(".//playlist[@id='video0']")
        total_frames = sum(
            self._frames(c.get("out")) - self._frames(c.get("in")) + 1
            for c in video0 if c.tag == "entry"
        )
        self.assertEqual(total_frames, 100 + 100)  # two 100-frame clips, no blanks


# ---------------------------------------------------------------------------
# Multiple V/A track pairs: intra-track blanks are removed; each track's
# own clips stay back-to-back and in original order; a later track's
# clips are appended after all of an earlier track's clips (concat.py's
# documented, simplified behaviour - it does not try to preserve
# cross-track relative timing, only a never-empty, gap-free result).
# ---------------------------------------------------------------------------

class TestMultiTrackConcat(TmpProjectTestCase):
    def test_each_track_keeps_its_own_clips_in_order_gap_free(self):
        layout = [
            [("blank", 50), ("clip", 0, 99), ("blank", 30), ("clip", 200, 299)],  # track 0: 2 clips
            [("blank", 400), ("clip", 500, 649)],                                  # track 1: 1 clip
        ]
        build_multi_track_project(self.project_path, layout)
        tree = concat_run(self.project_path)
        root = tree.getroot()

        video0 = root.find(".//playlist[@id='video0']")
        video1 = root.find(".//playlist[@id='video1']")

        entries0 = [(self._frames(e.get("in")), self._frames(e.get("out")))
                    for e in video0 if e.tag == "entry"]
        entries1 = [(self._frames(e.get("in")), self._frames(e.get("out")))
                    for e in video1 if e.tag == "entry"]
        self.assertEqual(entries0, [(0, 99), (200, 299)])
        self.assertEqual(entries1, [(500, 649)])

        # track 0 has no leftover blanks; track 1 gets exactly ONE leading
        # blank sized to skip past track 0's total (100+100=200 frames),
        # since track 0 is flattened/written first.
        self.assertEqual([c.tag for c in video0], ["entry", "entry"])
        blanks1 = [c for c in video1 if c.tag == "blank"]
        self.assertEqual(len(blanks1), 1)
        self.assertEqual(self._frames(blanks1[0].get("length")), 200)

    def test_video_and_audio_tracks_stay_mirrored(self):
        layout = [
            [("clip", 0, 149), ("blank", 40), ("clip", 300, 399)],
            [("blank", 100), ("clip", 500, 599)],
        ]
        build_multi_track_project(self.project_path, layout)
        tree = concat_run(self.project_path)
        root = tree.getroot()
        for i in (0, 1):
            video = root.find(f".//playlist[@id='video{i}']")
            audio = root.find(f".//playlist[@id='audio{i}']")
            video_entries = [(c.tag, self._frames(c.get("in")) if c.tag == "entry" else None,
                               self._frames(c.get("out")) if c.tag == "entry" else None) for c in video]
            audio_entries = [(c.tag, self._frames(c.get("in")) if c.tag == "entry" else None,
                               self._frames(c.get("out")) if c.tag == "entry" else None) for c in audio]
            self.assertEqual(video_entries, audio_entries)


# ---------------------------------------------------------------------------
# Speed-changed (MLT timewarp) clips must be preserved/propagated intact.
# ---------------------------------------------------------------------------

class TestTimewarpSpeedIsPreserved(TmpProjectTestCase):
    def _build_timewarp_project(self, speed):
        _, frames_to_tc = make_time_converters(TEST_VIDEO_FPS)
        root = ET.Element("mlt")
        ET.SubElement(root, "profile", {
            "frame_rate_num": str(int(round(TEST_VIDEO_FPS * 1000))), "frame_rate_den": "1000",
        })
        producer = build_timewarp_producer("prod0", TEST_VIDEO, speed, True, out_frames=299, fps=TEST_VIDEO_FPS)
        root.append(producer)
        main_bin = ET.SubElement(root, "playlist", {"id": "main_bin"})
        ET.SubElement(main_bin, "entry", {"in": "0", "out": "-1", "producer": "prod0"})
        video = ET.SubElement(root, "playlist", {"id": "video0"})
        ET.SubElement(video, "blank", {"length": frames_to_tc(20)})
        ET.SubElement(video, "entry", {"producer": "prod0", "in": frames_to_tc(0), "out": frames_to_tc(99)})
        audio = ET.SubElement(root, "playlist", {"id": "audio0"})
        ET.SubElement(audio, "blank", {"length": frames_to_tc(20)})
        ET.SubElement(audio, "entry", {"producer": "prod0", "in": frames_to_tc(0), "out": frames_to_tc(99)})
        tractor = ET.SubElement(root, "tractor", {"id": "tractor0"})
        ET.SubElement(tractor, "track", {"producer": "video0", "hide": "audio"})
        ET.SubElement(tractor, "track", {"producer": "audio0", "hide": "video"})
        ET.ElementTree(root).write(self.project_path, encoding="utf-8", xml_declaration=True)

    def test_timewarp_clip_survives_blank_removal(self):
        for speed in (0.5, 1.4, 2.0):
            with self.subTest(speed=speed):
                self._build_timewarp_project(speed)
                tree = concat_run(self.project_path)
                root = tree.getroot()
                video0 = root.find(".//playlist[@id='video0']")
                entries = [c for c in video0 if c.tag == "entry"]
                self.assertEqual(len(entries), 1)
                self.assertEqual(self._frames(entries[0].get("in")), 0)
                self.assertEqual(self._frames(entries[0].get("out")), 99)
                # the timewarp producer itself (speed/pitch settings) must
                # be untouched - concat.py only rewrites playlist entries.
                producer = root.find(".//producer[@id='prod0']")
                warp_speed = next(p.text for p in producer.findall("property") if p.get("name") == "warp_speed")
                self.assertEqual(float(warp_speed), speed)


# ---------------------------------------------------------------------------
# Error paths: unsupported layouts must abort cleanly (SystemExit(1)),
# never with a raw/uncaught exception.
# ---------------------------------------------------------------------------

class TestErrorPaths(TmpProjectTestCase):
    def test_missing_project_file_exits_cleanly(self):
        with self.assertRaises(SystemExit) as ctx:
            concat_run(os.path.join(self.tmpdir, "does_not_exist.kdenlive"))
        self.assertEqual(ctx.exception.code, 1)

    def test_no_media_clips_exits_cleanly(self):
        # A project with tracks but zero entries (only blanks).
        layout = [[("blank", 100)]]
        build_multi_track_project(self.project_path, layout)
        with self.assertRaises(SystemExit) as ctx:
            concat_run(self.project_path)
        self.assertEqual(ctx.exception.code, 1)

    def test_mismatched_video_audio_clip_counts_exits_cleanly(self):
        # Build a project by hand where the video side has 2 clips but
        # the audio side only has 1 - flatten_tracks() must reject this.
        _, frames_to_tc = make_time_converters(TEST_VIDEO_FPS)
        root = ET.Element("mlt")
        ET.SubElement(root, "profile", {
            "frame_rate_num": str(int(round(TEST_VIDEO_FPS * 1000))), "frame_rate_den": "1000",
        })
        prod = ET.SubElement(root, "chain", {"id": "prod0"})
        for name, value in (("resource", TEST_VIDEO), ("mlt_service", "avformat-novalidate")):
            prop = ET.SubElement(prod, "property", {"name": name})
            prop.text = value
        main_bin = ET.SubElement(root, "playlist", {"id": "main_bin"})
        ET.SubElement(main_bin, "entry", {"in": "0", "out": "-1", "producer": "prod0"})
        video0 = ET.SubElement(root, "playlist", {"id": "video0"})
        ET.SubElement(video0, "entry", {"producer": "prod0", "in": frames_to_tc(0), "out": frames_to_tc(99)})
        ET.SubElement(video0, "entry", {"producer": "prod0", "in": frames_to_tc(200), "out": frames_to_tc(299)})
        audio0 = ET.SubElement(root, "playlist", {"id": "audio0"})
        ET.SubElement(audio0, "entry", {"producer": "prod0", "in": frames_to_tc(0), "out": frames_to_tc(199)})
        tractor = ET.SubElement(root, "tractor", {"id": "tractor0"})
        ET.SubElement(tractor, "track", {"producer": "video0", "hide": "audio"})
        ET.SubElement(tractor, "track", {"producer": "audio0", "hide": "video"})
        ET.ElementTree(root).write(self.project_path, encoding="utf-8", xml_declaration=True)

        with self.assertRaises(SystemExit) as ctx:
            concat_run(self.project_path)
        self.assertEqual(ctx.exception.code, 1)


# ---------------------------------------------------------------------------
# --begin / --end ranged mode: only blank space inside [begin, end]
# (inclusive) is removed; everything outside is left untouched at its
# original position, and content from `end` onward shifts earlier by
# exactly the amount of blank space removed.
# ---------------------------------------------------------------------------

class TestRangedConcat(TmpProjectTestCase):
    # Single track layout (frame positions, @60fps):
    #   blank(50)  [0-49]      before any clip
    #   clip(0,99) [50-149]    clip A (100 frames)
    #   blank(30)  [150-179]   gap A-B
    #   clip(200,299) [180-279] clip B (100 frames)
    #   blank(20)  [280-299]   gap B-C
    #   clip(400,449) [300-349] clip C (50 frames)
    #   blank(100) [350-449]   trailing gap
    LAYOUT = [[
        ("blank", 50), ("clip", 0, 99), ("blank", 30), ("clip", 200, 299),
        ("blank", 20), ("clip", 400, 449), ("blank", 100),
    ]]

    def _tc(self, frame):
        return frames_to_smpte_timecode(frame, TEST_VIDEO_FPS)

    def _entries_and_blanks(self, root, playlist_id="video0"):
        playlist = root.find(f".//playlist[@id='{playlist_id}']")
        result = []
        for c in playlist:
            if c.tag == "entry":
                result.append(("clip", self._frames(c.get("in")), self._frames(c.get("out"))))
            elif c.tag == "blank":
                result.append(("blank", self._frames(c.get("length"))))
        return result

    def test_no_bounds_matches_default_full_flatten_for_single_track(self):
        # begin=None, end=None inside _run_ranged() isn't reachable (that
        # combination routes to _run_full() instead) - this test just
        # documents/asserts that entry point behaviour.
        build_multi_track_project(self.project_path, self.LAYOUT)
        tree = concat_run(self.project_path)  # no begin/end -> _run_full()
        result = self._entries_and_blanks(tree.getroot())
        self.assertEqual(result, [("clip", 0, 99), ("clip", 200, 299), ("clip", 400, 449)])

    def test_begin_only_leaves_earlier_clips_untouched(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        # begin at frame 160, inside the 30-frame gap [150-179]: keeps
        # frames 150-159 (10 frames) of that gap, drops the rest; with no
        # --end, every blank from `begin` onward (including the trailing
        # one) is entirely "in range" and fully removed.
        tree = concat_run(self.project_path, begin=self._tc(160))
        result = self._entries_and_blanks(tree.getroot())
        self.assertEqual(result, [
            ("blank", 50), ("clip", 0, 99), ("blank", 10), ("clip", 200, 299), ("clip", 400, 449),
        ])

    def test_end_only_leaves_later_clips_untouched(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        # end at frame 290, inside the 20-frame gap [280-299]: keeps
        # frames 291-299 (9 frames) of that gap, drops the rest.
        tree = concat_run(self.project_path, end=self._tc(290))
        result = self._entries_and_blanks(tree.getroot())
        self.assertEqual(result, [
            ("clip", 0, 99), ("clip", 200, 299), ("blank", 9), ("clip", 400, 449), ("blank", 100),
        ])

    def test_begin_and_end_bound_a_middle_window(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        tree = concat_run(self.project_path, begin=self._tc(160), end=self._tc(290))
        result = self._entries_and_blanks(tree.getroot())
        self.assertEqual(result, [
            ("blank", 50), ("clip", 0, 99), ("blank", 10), ("clip", 200, 299),
            ("blank", 9), ("clip", 400, 449), ("blank", 100),
        ])

    def test_range_boundaries_are_inclusive(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        # begin exactly at the first frame of the 30-frame gap (150): the
        # WHOLE gap is >= begin, so it's entirely removed (0 kept); with
        # no --end, every later blank is fully in-range too.
        tree = concat_run(self.project_path, begin=self._tc(150))
        result = self._entries_and_blanks(tree.getroot())
        self.assertEqual(result, [
            ("blank", 50), ("clip", 0, 99), ("clip", 200, 299), ("clip", 400, 449),
        ])

    def test_range_outside_any_blank_is_a_no_op(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        # [begin, end] = [60, 70] falls entirely inside clip A (no blank
        # there at all) - nothing should change.
        tree = concat_run(self.project_path, begin=self._tc(60), end=self._tc(70))
        result = self._entries_and_blanks(tree.getroot())
        self.assertEqual(result, [
            ("blank", 50), ("clip", 0, 99), ("blank", 30), ("clip", 200, 299),
            ("blank", 20), ("clip", 400, 449), ("blank", 100),
        ])

    def test_clips_are_never_modified_only_blanks(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        tree = concat_run(self.project_path, begin=self._tc(0), end=self._tc(449))
        result = self._entries_and_blanks(tree.getroot())
        clips = [r for r in result if r[0] == "clip"]
        self.assertEqual(clips, [("clip", 0, 99), ("clip", 200, 299), ("clip", 400, 449)])

    def test_video_and_audio_tracks_processed_independently(self):
        tree_path = self.project_path
        build_multi_track_project(tree_path, self.LAYOUT)
        tree = concat_run(tree_path, begin=self._tc(160), end=self._tc(290))
        root = tree.getroot()
        self.assertEqual(
            self._entries_and_blanks(root, "video0"),
            self._entries_and_blanks(root, "audio0"),
        )

    def test_end_before_begin_exits_cleanly(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        with self.assertRaises(SystemExit) as ctx:
            concat_run(self.project_path, begin=self._tc(200), end=self._tc(100))
        self.assertEqual(ctx.exception.code, 1)

    def test_malformed_timecode_exits_cleanly(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        for bad_tc in ("not-a-timecode", "00:00:00", "00:99:00:00"):
            with self.subTest(bad_tc=bad_tc):
                with self.assertRaises(SystemExit) as ctx:
                    concat_run(self.project_path, begin=bad_tc)
                self.assertEqual(ctx.exception.code, 1)

    @staticmethod
    def _frames(tc):
        tc_to_frames, _ = make_time_converters(TEST_VIDEO_FPS)
        return tc_to_frames(tc)


# ---------------------------------------------------------------------------
# Full CLI (subprocess) end-to-end checks - exercise argument parsing and
# the interactive save prompt for real.
# ---------------------------------------------------------------------------

class TestFullCLIEndToEnd(TmpProjectTestCase):
    def _default_output_path(self):
        return os.path.join(
            os.path.dirname(self.project_path),
            os.path.splitext(os.path.basename(self.project_path))[0] + "_concat.kdenlive",
        )

    def test_cli_end_to_end_multi_track_project(self):
        layout = [
            [("blank", 50), ("clip", 0, 99), ("blank", 30), ("clip", 200, 299)],
            [("blank", 400), ("clip", 500, 649)],
        ]
        build_multi_track_project(self.project_path, layout)
        out_path = self._default_output_path()
        try:
            result = subprocess.run(
                [sys.executable, CONCAT_ENTRY_SCRIPT, self.project_path],
                input="\n", capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(os.path.isfile(out_path))
        finally:
            if os.path.isfile(out_path):
                os.remove(out_path)

    def test_cli_ranged_end_to_end(self):
        build_multi_track_project(self.project_path, TestRangedConcat.LAYOUT)
        out_path = self._default_output_path()
        begin_tc = frames_to_smpte_timecode(160, TEST_VIDEO_FPS)
        end_tc = frames_to_smpte_timecode(290, TEST_VIDEO_FPS)
        try:
            result = subprocess.run(
                [sys.executable, CONCAT_ENTRY_SCRIPT, self.project_path, "--begin", begin_tc, "--end", end_tc],
                input="\n", capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(os.path.isfile(out_path))
        finally:
            if os.path.isfile(out_path):
                os.remove(out_path)

    def test_cli_nonexistent_project_file_exits_nonzero(self):
        result = subprocess.run(
            [sys.executable, CONCAT_ENTRY_SCRIPT, "/no/such/project.kdenlive"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)

    def test_cli_missing_project_argument_exits_nonzero(self):
        result = subprocess.run(
            [sys.executable, CONCAT_ENTRY_SCRIPT], capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
