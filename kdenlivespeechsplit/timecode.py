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
