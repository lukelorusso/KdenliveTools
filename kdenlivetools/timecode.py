"""
Frame/timecode helpers.

Pure functions, no I/O: converts between MLT/Kdenlive's HH:MM:SS.mmm
timecode strings and frame numbers, for a given project framerate.
"""


def make_time_converters(fps):
    """Return (tc_to_frames, frames_to_tc) matching MLT/Kdenlive's HH:MM:SS.mmm format."""

    def tc_to_frames(tc):
        h, m, s = tc.split(":")
        total_seconds = int(h) * 3600 + int(m) * 60 + float(s)
        return round(total_seconds * fps)

    def frames_to_tc(frames):
        total_ms = round(frames / fps * 1000)
        h, rem = divmod(total_ms, 3600000)
        m, rem = divmod(rem, 60000)
        s, ms = divmod(rem, 1000)
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

    return tc_to_frames, frames_to_tc


def parse_smpte_timecode(tc, fps):
    """Parse a user-facing SMPTE-style "HH:MM:SS:FF" timecode (as shown by
    Kdenlive's own playhead/timeline, e.g. "00:19:58:08") into an absolute
    frame number, for a given project framerate. NOT the same format as
    make_time_converters()'s "HH:MM:SS.mmm" (that's the internal MLT/XML
    format; this one is the frame-count format users type/read)."""
    parts = tc.strip().split(":")
    if len(parts) != 4:
        raise ValueError(f"invalid timecode '{tc}': expected HH:MM:SS:FF (e.g. 00:19:58:08)")
    try:
        h, m, s, ff = (int(p) for p in parts)
    except ValueError:
        raise ValueError(f"invalid timecode '{tc}': expected HH:MM:SS:FF (e.g. 00:19:58:08)") from None
    if h < 0 or not (0 <= m <= 59) or not (0 <= s <= 59):
        raise ValueError(f"invalid timecode '{tc}': hours/minutes/seconds out of range")
    fps_int = round(fps)
    if ff < 0 or ff >= fps_int:
        raise ValueError(
            f"invalid timecode '{tc}': frame component {ff} out of range for {fps_int} fps (0-{fps_int - 1})"
        )
    return ((h * 3600 + m * 60 + s) * fps_int) + ff


def frames_to_smpte_timecode(frames, fps):
    """Inverse of parse_smpte_timecode() - frame number -> "HH:MM:SS:FF"."""
    fps_int = round(fps)
    total_seconds, ff = divmod(frames, fps_int)
    h, rem = divmod(total_seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}:{ff:02d}"


def parse_range(begin, end, fps):
    """Parse+validate an optional --begin/--end pair (each either an
    "HH:MM:SS:FF" string or None) into (begin_frame, end_frame), shared
    by kdenlive_concat.py and kdenlive_speech_split.py's ranged modes.
    `begin=None` means "from the start" (frame 0); `end=None` means "to
    the end" (returned as None, so callers can treat it as unbounded).
    Raises ValueError (with a user-facing message) on a malformed
    timecode, a negative --begin, or --end before --begin; callers are
    expected to catch it, print it, and sys.exit(1)."""
    begin_frame = parse_smpte_timecode(begin, fps) if begin is not None else 0
    end_frame = parse_smpte_timecode(end, fps) if end is not None else None
    if begin_frame < 0:
        raise ValueError("--begin cannot be negative.")
    if end_frame is not None and end_frame < begin_frame:
        raise ValueError("--end must not be earlier than --begin.")
    return begin_frame, end_frame


def describe_range(begin_frame, end_frame, fps):
    """Human-readable (begin_desc, end_desc) strings for log messages,
    shared by both tools' ranged modes; `end_frame=None` reads as "end
    of timeline" instead of a bogus timecode."""
    begin_desc = frames_to_smpte_timecode(begin_frame, fps)
    end_desc = frames_to_smpte_timecode(end_frame, fps) if end_frame is not None else "end of timeline"
    return begin_desc, end_desc
