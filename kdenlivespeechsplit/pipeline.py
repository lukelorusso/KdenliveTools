"""
Pipeline: wires the other modules together into the end-to-end workflow.

This is the only module that "knows about" all the other pieces; each
other module stays independent and only talks to plain data (dicts,
ElementTree elements, numpy arrays) so it can be tested/reused on its own.
"""

import os
import sys
import tempfile
import xml.etree.ElementTree as ET

from .audio import extract_mono_audio, read_wave_mono16
from .dependencies import check_dependencies
from .kdenlive_project import (
    find_main_clip,
    get_project_fps,
    patch_durations,
    replace_clip_with_segments,
)
from .timecode import make_time_converters
from .vad import OnnxSileroVAD, get_speech_timestamps


def run(project_path, threshold=0.5, min_speech_ms=400, min_silence_ms=700, pad_ms=200):
    """Run the full split pipeline. Returns the ElementTree ready to be saved,
    or exits the process (sys.exit) on unrecoverable errors, matching the
    original script's behaviour."""

    # Step 1: make sure ffmpeg/ffprobe/numpy/onnxruntime/silero-vad are all
    # present, and grab the model file bundled inside the silero-vad package.
    model_path = check_dependencies()
    if model_path is None:
        sys.exit(1)

    if not os.path.isfile(project_path):
        print(f"ERROR: project file not found: {project_path}", file=sys.stderr)
        sys.exit(1)

    # Step 2: load the project and locate its main clip on the timeline.
    tree = ET.parse(project_path)
    root = tree.getroot()

    fps = get_project_fps(root)
    print(f"Project framerate: {float(fps):.3f} fps")

    try:
        main_clip = find_main_clip(root)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Main clip resource: {main_clip.resource}")
    if not os.path.isfile(main_clip.resource):
        print(f"ERROR: source media file not found on disk: {main_clip.resource}", file=sys.stderr)
        sys.exit(1)

    # Pre-edit total length (for the first playlist processed; used to patch
    # matching tractor 'out' / kdenlive:duration values project-wide).
    tc_to_frames, frames_to_tc = make_time_converters(fps)
    _, (any_playlist, any_entry, _) = next(iter(main_clip.entries_by_chain.items()))
    old_blank_frames = sum(
        tc_to_frames(c.get("length")) for c in any_playlist if c.tag == "blank"
    )
    old_entry_frames = tc_to_frames(any_entry.get("out")) - tc_to_frames(any_entry.get("in")) + 1
    old_total_frames = old_blank_frames + old_entry_frames
    old_out_tc = frames_to_tc(old_total_frames - 1)
    old_duration_tc = frames_to_tc(old_total_frames)

    # Step 3: extract the audio and run speech detection on it.
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "audio.wav")
        print("Extracting audio track...")
        extract_mono_audio(main_clip.resource, wav_path)

        print("Loading Silero VAD model...")
        model = OnnxSileroVAD(model_path)
        audio = read_wave_mono16(wav_path)

        print("Detecting speech segments...")
        segments = get_speech_timestamps(
            audio, model,
            threshold=threshold,
            min_speech_duration_ms=min_speech_ms,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=pad_ms,
        )

    if not segments:
        print("ERROR: no speech detected, nothing to do.", file=sys.stderr)
        sys.exit(1)

    total_speech = sum(s["end"] - s["start"] for s in segments)
    total_audio = len(audio) / 16000
    print(f"Found {len(segments)} talking segment(s), "
          f"{total_speech:.1f}s of {total_audio:.1f}s ({100*total_speech/total_audio:.1f}%).")

    # Step 4: rewrite the timeline entries and fix up the total duration.
    new_total_frames = replace_clip_with_segments(root, main_clip, segments, fps)
    new_out_tc = frames_to_tc(new_total_frames - 1)
    new_duration_tc = frames_to_tc(new_total_frames)

    changed = patch_durations(root, old_out_tc, old_duration_tc, new_out_tc, new_duration_tc)
    print(f"Updated {changed} duration/out reference(s) "
          f"({old_duration_tc} -> {new_duration_tc}).")

    return tree


def save_interactively(tree, project_path):
    """Ask where to save (never overwrite the input file automatically)."""
    default_out = os.path.join(
        os.path.dirname(project_path),
        os.path.splitext(os.path.basename(project_path))[0] + "_speech_only.kdenlive",
    )
    out_path = input(f"Save modified project as [{default_out}]: ").strip() or default_out

    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    print(f"Saved: {out_path}")
    return out_path
