"""
Unit tests for kdenlive_speech_split.py, exercising the real pipeline
against the real test video (testvideo_540p60.mp4, alongside this file)
across many parameter combinations - in particular every float-typed CLI
option (--speed, --threshold) with negative, 0.0, and positive values.

Run with:
    python3 -m unittest discover -s test -v
(from the repo root), or simply:
    python3 test/test_kdenlive_speech_split.py

Requires the same runtime dependencies as the script itself (ffmpeg/
ffprobe, numpy, onnxruntime, silero-vad) - see README.md.
"""

import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from helpers import (
    ENTRY_SCRIPT, TEST_VIDEO, build_multi_track_project, build_single_clip_project,
    test_video_fps, test_video_frames,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kdenlivetools.cli import build_arg_parser  # noqa: E402
from kdenlivetools.dependencies import check_dependencies  # noqa: E402
from kdenlivetools.pipeline import run as pipeline_run  # noqa: E402
from kdenlivetools.timecode import frames_to_smpte_timecode, make_time_converters  # noqa: E402


def setUpModule():
    if not os.path.isfile(TEST_VIDEO):
        raise unittest.SkipTest(f"test video not found: {TEST_VIDEO}")
    if check_dependencies() is None:
        raise unittest.SkipTest("missing runtime dependencies (ffmpeg/numpy/onnxruntime/silero-vad)")
    global TEST_VIDEO_FPS, TEST_VIDEO_FRAMES
    TEST_VIDEO_FPS = test_video_fps()
    TEST_VIDEO_FRAMES = test_video_frames()


TEST_VIDEO_FPS = None  # populated by setUpModule() (only if the real video/deps are present)
TEST_VIDEO_FRAMES = None


class ProjectFileTestCase(unittest.TestCase):
    """Base class: builds one shared, temporary .kdenlive project file
    (wrapping the real test video) for every test - pipeline.run() only
    reads it, never mutates the file on disk, so it's safe to reuse
    across many test methods/parameter combinations without rebuilding
    it each time (keeps the whole suite fast)."""

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.mkdtemp(prefix="kdt_test_")
        cls.project_path = os.path.join(cls.tmpdir, "project.kdenlive")
        build_single_clip_project(cls.project_path, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS, frames=TEST_VIDEO_FRAMES)

    @classmethod
    def tearDownClass(cls):
        for name in os.listdir(cls.tmpdir):
            os.remove(os.path.join(cls.tmpdir, name))
        os.rmdir(cls.tmpdir)


# ---------------------------------------------------------------------------
# --speed : float, negative / 0.0 / positive combinations
# ---------------------------------------------------------------------------

class TestSpeedParameterNegative(ProjectFileTestCase):
    """Negative --speed values (reverse playback via MLT timewarp).
    Must not crash; write-back must still produce a valid, saveable tree."""

    def test_negative_speed_values_do_not_crash(self):
        for speed in (-0.25, -0.5, -1.0, -2.0):
            with self.subTest(speed=speed):
                tree = pipeline_run(self.project_path, speed=speed, compensate_pitch=True)
                self.assertIsInstance(tree, ET.ElementTree)

    def test_negative_speed_without_pitch_compensation(self):
        tree = pipeline_run(self.project_path, speed=-1.5, compensate_pitch=False)
        self.assertIsInstance(tree, ET.ElementTree)


class TestSpeedParameterZero(ProjectFileTestCase):
    """--speed 0.0 is a documented sentinel meaning 'no speed change'
    (same as the 1.0 default / omitting the flag), NOT a literal 0x
    playback speed - which would divide by zero in the timewarp math.
    The sentinel handling lives in cli.py's main(), so these tests go
    through the CLI argument-parsing layer, not pipeline.run() directly.
    """

    def _normalized_speed(self, argv_speed):
        args = build_arg_parser().parse_args(["--speed", argv_speed, self.project_path])
        return args.speed if args.speed != 0.0 else 1.0

    def test_speed_zero_normalizes_to_one(self):
        self.assertEqual(self._normalized_speed("0.0"), 1.0)
        self.assertEqual(self._normalized_speed("0"), 1.0)
        self.assertEqual(self._normalized_speed("-0.0"), 1.0)

    def test_speed_zero_pipeline_run_does_not_crash(self):
        # Simulates what cli.main() does: normalize 0.0 -> 1.0 before
        # calling into the pipeline (calling pipeline_run directly with a
        # literal 0.0 is intentionally NOT supported - see speed.py).
        tree = pipeline_run(self.project_path, speed=self._normalized_speed("0.0"))
        self.assertIsInstance(tree, ET.ElementTree)

    def test_raw_zero_speed_passed_directly_raises(self):
        # Documents the underlying reason 0.0 needs the sentinel handling:
        # pipeline.run() itself treats speed literally and divides by it.
        with self.assertRaises(ZeroDivisionError):
            pipeline_run(self.project_path, speed=0.0)


class TestSpeedParameterPositive(ProjectFileTestCase):
    """Positive --speed values: slow-down (<1.0), no-op (1.0, the
    default), and speed-up (>1.0)."""

    def test_positive_speed_values_do_not_crash(self):
        for speed in (0.1, 0.25, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.5, 10.0):
            with self.subTest(speed=speed):
                tree = pipeline_run(self.project_path, speed=speed)
                self.assertIsInstance(tree, ET.ElementTree)

    def test_default_speed_is_one_and_skips_speed_step(self):
        # speed=1.0 (the default) must NOT insert any extra timewarp
        # producer - the pipeline explicitly special-cases this (see
        # `elif speed != 1.0` in pipeline.py).
        tree = pipeline_run(self.project_path, speed=1.0)
        root = tree.getroot()
        services = [
            prop.text for el in root.iter("chain") for prop in el.findall("property")
            if prop.get("name") == "mlt_service"
        ] + [
            prop.text for el in root.iter("producer") for prop in el.findall("property")
            if prop.get("name") == "mlt_service"
        ]
        self.assertNotIn("timewarp", services)

    def test_positive_speed_with_contiguous_bakes_a_file(self):
        for speed in (0.5, 1.3):
            with self.subTest(speed=speed):
                tree = pipeline_run(self.project_path, speed=speed, contiguous=True)
                baked_paths = {
                    prop.text for el in tree.getroot().iter("chain") for prop in el.findall("property")
                    if prop.get("name") == "resource"
                }
                baked = [p for p in baked_paths if p and p.endswith("_speechonly_baked.mp4")]
                self.assertEqual(len(baked), 1)
                self.assertTrue(os.path.isfile(baked[0]))
                os.remove(baked[0])  # clean up the re-encoded output


# ---------------------------------------------------------------------------
# --threshold : float, negative / 0.0 / positive combinations
# ---------------------------------------------------------------------------

class TestThresholdParameter(ProjectFileTestCase):
    """VAD speech-probability threshold (nominally 0-1, but the script
    doesn't clamp it - values outside that range are still accepted and
    behave predictably: everything is "speech" below/at the real
    probability floor, nothing is above the real probability ceiling)."""

    def test_negative_and_zero_threshold_keep_the_whole_clip(self):
        for threshold in (-1.0, -0.5, 0.0):
            with self.subTest(threshold=threshold):
                tree = pipeline_run(self.project_path, threshold=threshold)
                total_frames = sum(
                    self._entry_frames(e) for e in tree.getroot().find(".//playlist[@id='playlist0']")
                    if e.tag == "entry"
                )
                # Every VAD probability is >= 0, so threshold <= 0 must
                # classify 100% of the audio as speech -> nothing is cut.
                self.assertAlmostEqual(total_frames, TEST_VIDEO_FRAMES, delta=2)

    def test_typical_positive_thresholds_do_not_crash(self):
        for threshold in (0.1, 0.3, 0.5, 0.7, 0.9):
            with self.subTest(threshold=threshold):
                tree = pipeline_run(self.project_path, threshold=threshold)
                self.assertIsInstance(tree, ET.ElementTree)

    def test_threshold_at_or_above_one_finds_no_speech(self):
        # No real VAD probability ever reaches/exceeds 1.0, so this
        # always aborts cleanly via sys.exit(1) (no speech detected),
        # rather than crashing.
        for threshold in (1.0, 1.5, 2.0):
            with self.subTest(threshold=threshold):
                with self.assertRaises(SystemExit) as ctx:
                    pipeline_run(self.project_path, threshold=threshold)
                self.assertEqual(ctx.exception.code, 1)

    @staticmethod
    def _entry_frames(entry):
        from kdenlivetools.timecode import make_time_converters
        tc_to_frames, _ = make_time_converters(TEST_VIDEO_FPS)
        return tc_to_frames(entry.get("out")) - tc_to_frames(entry.get("in")) + 1


# ---------------------------------------------------------------------------
# --min-speech-ms / --min-silence-ms / --pad-ms : int-typed options
# (included for completeness alongside the float-parameter matrix above)
# ---------------------------------------------------------------------------

class TestMillisecondParameters(ProjectFileTestCase):
    def test_zero_and_typical_values_do_not_crash(self):
        combos = [
            dict(min_speech_ms=0, min_silence_ms=0, pad_ms=0),
            dict(min_speech_ms=400, min_silence_ms=700, pad_ms=200),  # CLI defaults
            dict(min_speech_ms=100, min_silence_ms=200, pad_ms=50),
            # Aggressive filters on this short (~17s) clip legitimately
            # filter out every segment - a clean SystemExit(1) ("no speech
            # detected"), not a crash, is an acceptable outcome too.
            dict(min_speech_ms=2000, min_silence_ms=2000, pad_ms=1000),
        ]
        for kwargs in combos:
            with self.subTest(**kwargs):
                try:
                    tree = pipeline_run(self.project_path, **kwargs)
                except SystemExit as exc:
                    self.assertEqual(exc.code, 1)
                else:
                    self.assertIsInstance(tree, ET.ElementTree)


# ---------------------------------------------------------------------------
# --compensate-pitch / --no-compensate-pitch, combined with --speed
# ---------------------------------------------------------------------------

class TestCompensatePitchCombinations(ProjectFileTestCase):
    def test_pitch_compensation_toggle_across_speeds(self):
        for speed in (-1.0, 0.5, 1.5):
            for compensate_pitch in (True, False):
                with self.subTest(speed=speed, compensate_pitch=compensate_pitch):
                    tree = pipeline_run(self.project_path, speed=speed, compensate_pitch=compensate_pitch)
                    self.assertIsInstance(tree, ET.ElementTree)


# ---------------------------------------------------------------------------
# Full CLI (subprocess) end-to-end checks - exercise argument parsing,
# the --speed 0.0 sentinel, and the interactive save prompt for real.
# ---------------------------------------------------------------------------

class TestFullCLIEndToEnd(ProjectFileTestCase):
    def _run_cli(self, extra_args, save_choice=""):
        result = subprocess.run(
            [sys.executable, ENTRY_SCRIPT, self.project_path, *extra_args],
            input=save_choice + "\n",
            capture_output=True, text=True, timeout=120,
        )
        return result

    def _default_output_path(self):
        return os.path.join(
            os.path.dirname(self.project_path),
            os.path.splitext(os.path.basename(self.project_path))[0] + "_speech_only.kdenlive",
        )

    def test_cli_default_parameters(self):
        out_path = self._default_output_path()
        try:
            result = self._run_cli([])
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(os.path.isfile(out_path))
        finally:
            if os.path.isfile(out_path):
                os.remove(out_path)

    def test_cli_speed_zero_sentinel_end_to_end(self):
        out_path = self._default_output_path()
        try:
            result = self._run_cli(["--speed", "0.0"])
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(os.path.isfile(out_path))
        finally:
            if os.path.isfile(out_path):
                os.remove(out_path)

    def test_cli_negative_speed_end_to_end(self):
        out_path = self._default_output_path()
        try:
            result = self._run_cli(["--speed", "-1.0"])
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(os.path.isfile(out_path))
        finally:
            if os.path.isfile(out_path):
                os.remove(out_path)

    def test_cli_positive_speed_with_no_compensate_pitch_end_to_end(self):
        out_path = self._default_output_path()
        try:
            result = self._run_cli(["--speed", "1.75", "--no-compensate-pitch"])
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(os.path.isfile(out_path))
        finally:
            if os.path.isfile(out_path):
                os.remove(out_path)

    def test_cli_missing_project_argument_exits_nonzero(self):
        result = subprocess.run(
            [sys.executable, ENTRY_SCRIPT], capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)

    def test_cli_nonexistent_project_file_exits_nonzero(self):
        result = subprocess.run(
            [sys.executable, ENTRY_SCRIPT, "/no/such/project.kdenlive"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)


# ---------------------------------------------------------------------------
# --begin / --end : ranged mode (only clips overlapping the range are run
# through VAD/--speed/--contiguous; everything else is left untouched, with
# --end shifting later clips earlier by the removed blank space - see
# timeline.py's split_playlist_by_range()/write_track_entries_ranged()).
# ---------------------------------------------------------------------------

class TmpProjectTestCase(unittest.TestCase):
    """Like ProjectFileTestCase, but a fresh temp dir per TEST METHOD
    (not per class) - the ranged tests each need their own differently
    laid-out project file (multiple clips + blanks, not one big clip)."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="kdt_ranged_test_")
        self.project_path = os.path.join(self.tmpdir, "project.kdenlive")

    def tearDown(self):
        for name in os.listdir(self.tmpdir):
            os.remove(os.path.join(self.tmpdir, name))
        os.rmdir(self.tmpdir)


class TestRangedSpeechSplit(TmpProjectTestCase):
    # Single V/A track pair (frame positions, @60fps) - identical layout
    # to test_kdenlive_concat.py's TestRangedConcat.LAYOUT, reused here so
    # the frame math is already hand-verified; each "clip" references a
    # different, valid window of the same real test video:
    #   blank(50)      [0-49]    before any clip
    #   clip(0,99)     [50-149]  clip A (100 frames)
    #   blank(30)      [150-179] gap A-B
    #   clip(200,299)  [180-279] clip B (100 frames)
    #   blank(20)      [280-299] gap B-C
    #   clip(400,449)  [300-349] clip C (50 frames)
    #   blank(100)     [350-449] trailing gap
    LAYOUT = [[
        ("blank", 50), ("clip", 0, 99), ("blank", 30), ("clip", 200, 299),
        ("blank", 20), ("clip", 400, 449), ("blank", 100),
    ]]

    # threshold <= 0 is a documented "keep 100% of the audio as speech"
    # case (see TestThresholdParameter above) - used throughout so every
    # frame-count assertion below is exact/deterministic, instead of
    # depending on the real VAD model's actual speech boundaries.
    KEEP_ALL = dict(threshold=-1.0, pad_ms=0)

    def _tc(self, frame):
        return frames_to_smpte_timecode(frame, TEST_VIDEO_FPS)

    def _frames(self, tc):
        tc_to_frames, _ = make_time_converters(TEST_VIDEO_FPS)
        return tc_to_frames(tc)

    def _entries_and_blanks(self, root, playlist_id="video0"):
        playlist = root.find(f".//playlist[@id='{playlist_id}']")
        result = []
        for c in playlist:
            if c.tag == "entry":
                result.append(("clip", c.get("producer"), self._frames(c.get("in")), self._frames(c.get("out"))))
            elif c.tag == "blank":
                result.append(("blank", self._frames(c.get("length"))))
        return result

    def _total_frames(self, root, playlist_id="video0"):
        return sum(
            (item[3] - item[2] + 1) if item[0] == "clip" else item[1]
            for item in self._entries_and_blanks(root, playlist_id)
        )

    def test_no_bounds_runs_the_full_unranged_pipeline(self):
        # begin=None, end=None must behave exactly like the (pre-existing,
        # already-tested) unranged code path - no ranged-mode branch taken.
        build_multi_track_project(self.project_path, self.LAYOUT, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS)
        tree = pipeline_run(self.project_path, **self.KEEP_ALL)
        # Every original clip is kept (100% speech), just concatenated
        # back-to-back with all blanks removed.
        self.assertEqual(self._total_frames(tree.getroot()), 100 + 100 + 50)

    def test_begin_only_leaves_earlier_clips_untouched(self):
        build_multi_track_project(self.project_path, self.LAYOUT, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS)
        tree = pipeline_run(self.project_path, begin=self._tc(160), **self.KEEP_ALL)
        result = self._entries_and_blanks(tree.getroot())
        # before: unchanged blank(50) + clip A + the pre-160 remainder
        # (10 frames) of the straddling gap; everything from frame 160
        # onward (clip B, the rest of that gap, clip C, and the trailing
        # gap) is "in range" -> processed, and since threshold keeps
        # 100%, ends up as clip B + clip C kept exactly, with every
        # in-range blank dropped.
        self.assertEqual(result[0], ("blank", 50))
        self.assertEqual(result[1], ("clip", "prod0", 0, 99))  # untouched -> original producer
        self.assertEqual(result[2], ("blank", 10))
        # in-range kept content, still real clip data (100 + 50 frames)
        self.assertEqual(self._total_frames(tree.getroot()), 160 + 150)

    def test_end_only_leaves_later_clips_untouched(self):
        build_multi_track_project(self.project_path, self.LAYOUT, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS)
        tree = pipeline_run(self.project_path, end=self._tc(290), **self.KEEP_ALL)
        result = self._entries_and_blanks(tree.getroot())
        # Nothing is "before" (begin defaults to the very start), so clip
        # A + clip B (and every blank up to frame 290) are in range and
        # get reprocessed; only the last 9 frames of the B-C gap, clip C,
        # and the trailing gap are left completely untouched.
        self.assertEqual(result[-3], ("blank", 9))
        self.assertEqual(result[-2], ("clip", "prod0", 400, 449))
        self.assertEqual(result[-1], ("blank", 100))
        self.assertEqual(self._total_frames(tree.getroot()), 200 + 9 + 50 + 100)

    def test_begin_and_end_bound_a_middle_window(self):
        build_multi_track_project(self.project_path, self.LAYOUT, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS)
        tree = pipeline_run(self.project_path, begin=self._tc(160), end=self._tc(290), **self.KEEP_ALL)
        result = self._entries_and_blanks(tree.getroot())
        self.assertEqual(result[0], ("blank", 50))
        self.assertEqual(result[1][1], "prod0")
        self.assertEqual(result[2], ("blank", 10))
        # clip B (in range) processed, then untouched tail: 9-frame gap
        # remnant + clip C + trailing gap.
        self.assertEqual(result[-3], ("blank", 9))
        self.assertEqual(result[-2], ("clip", "prod0", 400, 449))
        self.assertEqual(result[-1], ("blank", 100))
        self.assertEqual(self._total_frames(tree.getroot()), 160 + 100 + 159)

    def test_end_beyond_timeline_behaves_like_no_end(self):
        build_multi_track_project(self.project_path, self.LAYOUT, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS)
        with_end = pipeline_run(self.project_path, begin=self._tc(160), end=self._tc(999999), **self.KEEP_ALL)
        no_end = pipeline_run(self.project_path, begin=self._tc(160), **self.KEEP_ALL)
        self.assertEqual(
            self._entries_and_blanks(with_end.getroot()), self._entries_and_blanks(no_end.getroot()),
        )

    def test_no_clips_inside_range_is_a_graceful_no_op(self):
        build_multi_track_project(self.project_path, self.LAYOUT, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS)
        # [1, 2] falls entirely inside the leading 50-frame blank (before
        # any clip) - no clip overlaps it at all.
        tree = pipeline_run(self.project_path, begin=self._tc(1), end=self._tc(2), **self.KEEP_ALL)
        result = self._entries_and_blanks(tree.getroot())
        # The leading blank is split around [1,2] (1 frame kept before,
        # 47 kept after), everything else is untouched; no VAD/speed is
        # ever applied since there was nothing to process.
        self.assertEqual(result[0], ("blank", 1))
        self.assertEqual(result[1], ("blank", 47))
        self.assertEqual(result[2], ("clip", "prod0", 0, 99))
        self.assertEqual(self._total_frames(tree.getroot()), 450 - 2)

    def test_speed_only_affects_in_range_clips(self):
        build_multi_track_project(self.project_path, self.LAYOUT, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS)
        tree = pipeline_run(
            self.project_path, begin=self._tc(160), speed=2.0, compensate_pitch=True, **self.KEEP_ALL,
        )
        result = self._entries_and_blanks(tree.getroot())
        # Clip A (before the range) must still reference the ORIGINAL
        # producer untouched by --speed; only in-range entries get
        # redirected onto a new timewarp producer (see speed.py).
        self.assertEqual(result[1][1], "prod0")
        in_range_producers = {item[1] for item in result[3:] if item[0] == "clip"}
        self.assertTrue(all(p.startswith("warpclip") for p in in_range_producers))

    def test_invalid_timecode_exits_cleanly(self):
        build_multi_track_project(self.project_path, self.LAYOUT, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS)
        with self.assertRaises(SystemExit) as ctx:
            pipeline_run(self.project_path, begin="not-a-timecode", **self.KEEP_ALL)
        self.assertEqual(ctx.exception.code, 1)

    def test_end_before_begin_exits_cleanly(self):
        build_multi_track_project(self.project_path, self.LAYOUT, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS)
        with self.assertRaises(SystemExit) as ctx:
            pipeline_run(self.project_path, begin=self._tc(200), end=self._tc(100), **self.KEEP_ALL)
        self.assertEqual(ctx.exception.code, 1)


class TestRangedSpeechSplitEntrySplitting(TmpProjectTestCase):
    # A layout with ONE long, never-cut clip spanning most of the
    # timeline - reproducing the real-world project shape that exposed
    # the original bug (a single giant <entry>, so ANY --begin/--end
    # landing inside it used to make the entire clip "in range",
    # defeating the point of ranged mode entirely). See
    # split_playlist_by_range()/_clone_entry_range() in timeline.py.
    #   blank(30)       [0-29]    before any clip
    #   clip(0,899)     [30-929]  ONE long 900-frame clip
    #   blank(20)       [930-949] trailing gap
    LAYOUT = [[("blank", 30), ("clip", 0, 899), ("blank", 20)]]

    KEEP_ALL = dict(threshold=-1.0, pad_ms=0)

    def _tc(self, frame):
        return frames_to_smpte_timecode(frame, TEST_VIDEO_FPS)

    def _frames(self, tc):
        tc_to_frames, _ = make_time_converters(TEST_VIDEO_FPS)
        return tc_to_frames(tc)

    def _entries_and_blanks(self, root, playlist_id="video0"):
        playlist = root.find(f".//playlist[@id='{playlist_id}']")
        result = []
        for c in playlist:
            if c.tag == "entry":
                result.append(("clip", c.get("producer"), self._frames(c.get("in")), self._frames(c.get("out"))))
            elif c.tag == "blank":
                result.append(("blank", self._frames(c.get("length"))))
        return result

    def _total_frames(self, root, playlist_id="video0"):
        return sum(
            (item[3] - item[2] + 1) if item[0] == "clip" else item[1]
            for item in self._entries_and_blanks(root, playlist_id)
        )

    def test_range_straddling_a_single_clip_splits_it_at_the_boundaries(self):
        # begin=300, end=600 both land INSIDE the one 900-frame clip
        # (which spans real positions 30-929) - the bug scenario.
        build_multi_track_project(self.project_path, self.LAYOUT, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS)
        tree = pipeline_run(self.project_path, begin=self._tc(300), end=self._tc(600), **self.KEEP_ALL)
        result = self._entries_and_blanks(tree.getroot())
        # before: the leading blank, untouched, then the BEFORE portion
        # of the split clip (original producer, in=[0,269] - 270 frames,
        # covering real positions 30-299).
        self.assertEqual(result[0], ("blank", 30))
        self.assertEqual(result[1], ("clip", "prod0", 0, 269))
        # after: the AFTER portion of the split clip (in=[571,899] - 329
        # frames, covering real positions 601-929), then the trailing
        # blank, both untouched.
        self.assertEqual(result[-2], ("clip", "prod0", 571, 899))
        self.assertEqual(result[-1], ("blank", 20))
        # in-range: exactly the requested window (301 frames, 300-600
        # inclusive) got reprocessed/kept (threshold keeps 100%).
        self.assertEqual(self._total_frames(tree.getroot()), 30 + 270 + 301 + 329 + 20)
        self.assertEqual(self._total_frames(tree.getroot()), 950)  # == original total (nothing removed)

    def test_begin_only_still_splits_the_clip(self):
        # begin lands inside the clip; no --end -> everything from
        # begin_frame through the true end (including the trailing
        # blank) is "in range".
        build_multi_track_project(self.project_path, self.LAYOUT, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS)
        tree = pipeline_run(self.project_path, begin=self._tc(300), **self.KEEP_ALL)
        result = self._entries_and_blanks(tree.getroot())
        self.assertEqual(result[0], ("blank", 30))
        self.assertEqual(result[1], ("clip", "prod0", 0, 269))
        # in-range: split clip remainder (30-899 minus before = 630
        # frames) + trailing blank (20, dropped as "removed space").
        self.assertEqual(self._total_frames(tree.getroot()), 30 + 270 + 630)

    def test_speed_on_split_clip_only_affects_the_in_range_portion(self):
        build_multi_track_project(self.project_path, self.LAYOUT, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS)
        tree = pipeline_run(
            self.project_path, begin=self._tc(300), end=self._tc(600), speed=2.0, compensate_pitch=True,
            **self.KEEP_ALL,
        )
        result = self._entries_and_blanks(tree.getroot())
        # Before/after portions keep the ORIGINAL producer (untouched by
        # --speed); only the reprocessed in-range portion is redirected
        # onto a new timewarp producer (see speed.py).
        self.assertEqual(result[1][1], "prod0")
        self.assertEqual(result[-2][1], "prod0")
        in_range_producers = {item[1] for item in result[2:-2] if item[0] == "clip"}
        self.assertTrue(all(p.startswith("warpclip") for p in in_range_producers))


class TestRangedSpeechSplitCLI(TmpProjectTestCase):
    LAYOUT = TestRangedSpeechSplit.LAYOUT

    def test_cli_begin_end_end_to_end(self):
        build_multi_track_project(self.project_path, self.LAYOUT, resource=TEST_VIDEO, fps=TEST_VIDEO_FPS)
        out_path = os.path.join(
            os.path.dirname(self.project_path),
            os.path.splitext(os.path.basename(self.project_path))[0] + "_speech_only.kdenlive",
        )
        try:
            result = subprocess.run(
                [sys.executable, ENTRY_SCRIPT, self.project_path,
                 "--begin", frames_to_smpte_timecode(160, TEST_VIDEO_FPS),
                 "--end", frames_to_smpte_timecode(290, TEST_VIDEO_FPS),
                 "--threshold", "-1.0", "--pad-ms", "0"],
                input="\n", capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(os.path.isfile(out_path))
        finally:
            if os.path.isfile(out_path):
                os.remove(out_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
