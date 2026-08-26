"""
Unit tests for kdenlive_av_relink.py - the standalone tool that scans a
project for video/audio clips sitting at the same timeline position but
not currently linked, and (re-)establishes Kdenlive's video/audio
"link" (see kdenlivetools/groups.py and kdenlivetools/relink.py) for
them, WITHOUT moving/cutting/removing any clip.

No VAD/ffmpeg is involved (this tool is pure XML surgery, like
kdenlive_concat.py), so these tests are fast and use a synthetic
placeholder resource/fps - they don't need the real test video at all.

Run with:
    python3 -m unittest discover -s test -v
"""

import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from helpers import (
    RELINK_ENTRY_SCRIPT, SYNTHETIC_FPS,
    build_multi_track_project, build_single_clip_project, get_av_groups, set_av_groups,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kdenlivetools.relink import run as relink_run  # noqa: E402
from kdenlivetools.timecode import frames_to_smpte_timecode  # noqa: E402


class TmpProjectTestCase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="kdt_relink_test_")
        self.project_path = os.path.join(self.tmpdir, "project.kdenlive")

    def tearDown(self):
        for name in os.listdir(self.tmpdir):
            os.remove(os.path.join(self.tmpdir, name))
        os.rmdir(self.tmpdir)

    @staticmethod
    def _tc(frame):
        return frames_to_smpte_timecode(frame, SYNTHETIC_FPS)


# ---------------------------------------------------------------------------
# Whole-timeline (no --begin/--end) behaviour.
# ---------------------------------------------------------------------------

class TestRelinkWholeTimeline(TmpProjectTestCase):
    def test_unlinked_single_pair_gets_linked(self):
        build_single_clip_project(self.project_path, frames=300)  # no pre-existing groups at all
        tree = relink_run(self.project_path)
        root = tree.getroot()
        self.assertEqual(get_av_groups(root), {frozenset({(0, 0), (1, 0)})})

    def test_already_linked_pair_is_left_alone(self):
        build_single_clip_project(self.project_path, frames=300)
        tree = ET.parse(self.project_path)
        root = tree.getroot()
        set_av_groups(root, [((0, 0), (1, 0))])
        tree.write(self.project_path, encoding="utf-8", xml_declaration=True)

        result_tree = relink_run(self.project_path)
        # Still exactly the one link - re-running must be a safe no-op,
        # not a duplicate.
        self.assertEqual(get_av_groups(result_tree.getroot()), {frozenset({(0, 0), (1, 0)})})

    def test_multiple_unlinked_pairs_all_get_linked(self):
        layout = [
            [("clip", 0, 99), ("blank", 30), ("clip", 200, 299)],  # video0/audio0: 2 clips, back-to-back
        ]
        build_multi_track_project(self.project_path, layout)
        tree = relink_run(self.project_path)
        root = tree.getroot()
        self.assertEqual(get_av_groups(root), {
            frozenset({(0, 0), (1, 0)}),
            frozenset({(0, 130), (1, 130)}),
        })

    def test_deliberately_unlinked_partner_is_not_touched(self):
        # A clip already grouped with something ELSE entirely (not its
        # natural co-located partner) must not be overridden.
        build_single_clip_project(self.project_path, frames=300)
        tree = ET.parse(self.project_path)
        root = tree.getroot()
        set_av_groups(root, [((0, 0), (1, 999))])
        tree.write(self.project_path, encoding="utf-8", xml_declaration=True)

        result_tree = relink_run(self.project_path)
        self.assertEqual(get_av_groups(result_tree.getroot()), {frozenset({(0, 0), (1, 999)})})

    def test_no_clips_at_all_is_a_graceful_no_op(self):
        layout = [[("blank", 100)]]
        build_multi_track_project(self.project_path, layout)
        tree = relink_run(self.project_path)
        self.assertEqual(get_av_groups(tree.getroot()), set())

    def test_ambiguous_multi_track_position_is_left_unlinked(self):
        # Two video tracks both start a clip at frame 0; only one audio
        # clip at frame 0 - genuinely ambiguous which video clip it
        # belongs to, so neither should be auto-linked.
        layout = [[("clip", 0, 99)], [("clip", 0, 49)]]
        build_multi_track_project(self.project_path, layout)
        tree = ET.parse(self.project_path)
        root = tree.getroot()
        audio1 = root.find(".//playlist[@id='audio1']")
        for child in list(audio1):
            audio1.remove(child)
        tree.write(self.project_path, encoding="utf-8", xml_declaration=True)

        result_tree = relink_run(self.project_path)
        self.assertEqual(get_av_groups(result_tree.getroot()), set())

    def test_never_moves_or_modifies_clip_content(self):
        # This tool is purely additive - clip in/out/positions must be
        # byte-for-byte identical before and after.
        layout = [[("blank", 40), ("clip", 0, 99), ("blank", 20), ("clip", 200, 299)]]
        build_multi_track_project(self.project_path, layout)
        before = ET.parse(self.project_path).getroot()
        before_video0 = [(c.tag, dict(c.attrib)) for c in before.find(".//playlist[@id='video0']")]

        tree = relink_run(self.project_path)
        after_video0 = [(c.tag, dict(c.attrib)) for c in tree.getroot().find(".//playlist[@id='video0']")]
        self.assertEqual(before_video0, after_video0)


# ---------------------------------------------------------------------------
# --begin/--end scoping: only clip pairs STARTING inside the (inclusive)
# range get considered at all - same semantics as the other two tools.
# ---------------------------------------------------------------------------

class TestRelinkRanged(TmpProjectTestCase):
    # video0/audio0 (@60fps): clip A [0-99], clip B [130-229], clip C [260-309]
    LAYOUT = [[("clip", 0, 99), ("blank", 30), ("clip", 200, 299), ("blank", 30), ("clip", 400, 449)]]

    def test_begin_only_excludes_earlier_pairs(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        tree = relink_run(self.project_path, begin=self._tc(140))
        # Clip A (0) and B (130) start before --begin - excluded; only C
        # (260) starts at/after 140 - included.
        self.assertEqual(get_av_groups(tree.getroot()), {frozenset({(0, 260), (1, 260)})})

    def test_end_only_excludes_later_pairs(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        tree = relink_run(self.project_path, end=self._tc(140))
        # Clips A (0) and B (130) start at/before frame 140; C (260) doesn't.
        self.assertEqual(get_av_groups(tree.getroot()), {
            frozenset({(0, 0), (1, 0)}),
            frozenset({(0, 130), (1, 130)}),
        })

    def test_begin_and_end_bound_a_middle_window(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        tree = relink_run(self.project_path, begin=self._tc(100), end=self._tc(200))
        # Only clip B (starts at 130) falls inside [100, 200].
        self.assertEqual(get_av_groups(tree.getroot()), {frozenset({(0, 130), (1, 130)})})

    def test_range_boundaries_are_inclusive(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        tree = relink_run(self.project_path, begin=self._tc(130), end=self._tc(130))
        self.assertEqual(get_av_groups(tree.getroot()), {frozenset({(0, 130), (1, 130)})})

    def test_range_with_no_clip_pairs_is_a_no_op(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        tree = relink_run(self.project_path, begin=self._tc(101), end=self._tc(129))
        self.assertEqual(get_av_groups(tree.getroot()), set())

    def test_end_before_begin_exits_cleanly(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        with self.assertRaises(SystemExit):
            relink_run(self.project_path, begin=self._tc(100), end=self._tc(50))

    def test_invalid_timecode_exits_cleanly(self):
        build_multi_track_project(self.project_path, self.LAYOUT)
        with self.assertRaises(SystemExit):
            relink_run(self.project_path, begin="not-a-timecode")


# ---------------------------------------------------------------------------
# Full CLI process, end-to-end.
# ---------------------------------------------------------------------------

class TestRelinkCLIEndToEnd(TmpProjectTestCase):
    def _default_output_path(self):
        return os.path.join(
            os.path.dirname(self.project_path),
            os.path.splitext(os.path.basename(self.project_path))[0] + "_relinked.kdenlive",
        )

    def test_cli_end_to_end_links_unlinked_pair(self):
        build_single_clip_project(self.project_path, frames=300)
        out_path = self._default_output_path()
        try:
            result = subprocess.run(
                [sys.executable, RELINK_ENTRY_SCRIPT, self.project_path],
                input="\n", capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(os.path.isfile(out_path))
            saved_root = ET.parse(out_path).getroot()
            self.assertEqual(get_av_groups(saved_root), {frozenset({(0, 0), (1, 0)})})
        finally:
            if os.path.isfile(out_path):
                os.remove(out_path)

    def test_cli_ranged_end_to_end(self):
        build_multi_track_project(self.project_path, TestRelinkRanged.LAYOUT)
        out_path = self._default_output_path()
        begin_tc = frames_to_smpte_timecode(100, SYNTHETIC_FPS)
        end_tc = frames_to_smpte_timecode(200, SYNTHETIC_FPS)
        try:
            result = subprocess.run(
                [sys.executable, RELINK_ENTRY_SCRIPT, self.project_path, "--begin", begin_tc, "--end", end_tc],
                input="\n", capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(os.path.isfile(out_path))
            saved_root = ET.parse(out_path).getroot()
            self.assertEqual(get_av_groups(saved_root), {frozenset({(0, 130), (1, 130)})})
        finally:
            if os.path.isfile(out_path):
                os.remove(out_path)

    def test_cli_nonexistent_project_file_exits_nonzero(self):
        result = subprocess.run(
            [sys.executable, RELINK_ENTRY_SCRIPT, "/no/such/project.kdenlive"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)

    def test_cli_missing_project_argument_exits_nonzero(self):
        result = subprocess.run(
            [sys.executable, RELINK_ENTRY_SCRIPT], capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
