"""
Baked/--contiguous rendering.

Only used when --contiguous is requested: physically extracts each kept
segment (optionally speed-adjusted) with ffmpeg and concatenates them
into one new media file, which then becomes a single new clip on the
timeline. This is the one case where media is actually re-encoded -
without --contiguous, cuts (and even speed changes, via speed.py) stay
fully non-destructive.
"""

import os
import subprocess


def _audio_speed_filter(speed, compensate_pitch):
    if compensate_pitch:
        # atempo only accepts 0.5-2.0 per instance; chain filters for larger changes.
        filters = []
        remaining = speed
        while remaining > 2.0:
            filters.append("atempo=2.0")
            remaining /= 2.0
        while remaining < 0.5:
            filters.append("atempo=0.5")
            remaining /= 0.5
        filters.append(f"atempo={remaining}")
        return ",".join(filters)
    # No pitch compensation: change the playback rate directly (pitch
    # shifts along with speed), then resample back to a standard rate.
    return f"asetrate=48000*{speed},aresample=48000"


def extract_segment(source, start_s, end_s, out_path, speed=1.0, compensate_pitch=True):
    """Extract [start_s, end_s) from `source` into a new file at `out_path`,
    re-encoding (needed for concat + optional speed filters)."""
    # -ss/-t must precede -i (input-side trim of the ORIGINAL, unwarped
    # timeline); putting -to after -i would instead clip the already
    # speed-stretched output timeline, silently undoing the speed change.
    cmd = [
        "ffmpeg", "-y", "-nostdin",
        "-ss", str(start_s), "-t", str(end_s - start_s), "-i", source,
    ]
    if speed != 1.0:
        cmd += [
            "-filter:v", f"setpts=PTS/{speed}",
            "-filter:a", _audio_speed_filter(speed, compensate_pitch),
        ]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", "-b:a", "192k", out_path]
    subprocess.run(
        cmd, check=True, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def probe_frame_count(path, fps):
    """Return the (rounded) frame count of a rendered media file."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", path],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return round(float(out) * fps)


def concat_segments(segment_paths, out_path, list_path):
    """Concatenate previously-extracted (re-encoded, same format) segment
    files into one, via ffmpeg's concat demuxer (fast stream copy)."""
    with open(list_path, "w") as f:
        for path in segment_paths:
            f.write(f"file '{os.path.abspath(path)}'\n")
    cmd = ["ffmpeg", "-y", "-nostdin", "-f", "concat", "-safe", "0", "-i", list_path, "-c", "copy", out_path]
    subprocess.run(
        cmd, check=True, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
