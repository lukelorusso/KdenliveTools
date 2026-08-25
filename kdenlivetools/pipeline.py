"""
Pipeline: wires the other modules together into the end-to-end workflow.

This is the only module that "knows about" all the other pieces; each
other module stays independent and only talks to plain data (dicts,
ElementTree elements, numpy arrays) so it can be tested/reused on its own.

High level flow:
  0. Flatten the timeline: analyze all video/audio tracks into ordered,
     gap-free per-side clip lists, remembering each clip's original
     track (timeline.py).
  1. Check dependencies.
  2. Extract audio for every clip on the flattened timeline and
     concatenate it into one continuous waveform.
  3. Run Silero VAD on that waveform to find "talking" segments.
  4. Map those segments back to real (chain, in/out) cuts, splitting at
     clip boundaries where needed.
  5. Optionally apply --speed (native Kdenlive "Change Speed"/timewarp,
     applied AFTER cutting - see speed.py) and/or --contiguous (bake
     everything into one physical clip via ffmpeg - see render.py).
  6. Write the cut pieces back onto their ORIGINAL tracks (or, for
     --contiguous, the first clip's original track), patch durations,
     and ask where to save.
"""

import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

from .audio import extract_mono_audio, read_wave_mono16
from .dependencies import check_dependencies
from .kdenlive_project import get_project_fps, measure_playlist_frames, patch_durations, register_new_bin_clip
from .render import concat_segments, extract_segment, probe_frame_count
from .speed import apply_speed_to_refs
from .timecode import make_time_converters
from .timeline import ClipRef, FinalEntry, flatten_tracks, map_segments_to_refs, write_track_entries
from .vad import OnnxSileroVAD, get_speech_timestamps


def _format_duration(seconds):
    """Render a second count as e.g. '3m45s' or '12s' for progress display."""
    seconds = max(0, int(round(seconds)))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def _format_size(num_bytes):
    """Render a byte count as e.g. '12.3 MB' for progress display."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _confirm_overwrite(path):
    """If `path` already exists, ask the user (y/n) whether to overwrite it.
    Returns True to proceed, False to abort/skip."""
    if not os.path.exists(path):
        return True
    while True:
        answer = input(f"'{path}' already exists. Overwrite? [y/n]: ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False


def _bake_contiguous(project_path, video_final, audio_final, resource_by_video_chain,
                      speed, compensate_pitch, fps, first_video_playlist, first_audio_playlist):
    """Physically render+concatenate the kept segments into one new media
    file, replacing the many separate clips with a single baked one.
    Assumes each video/audio pair comes from the same underlying source
    file (the common "one clip with embedded audio" case).

    The single resulting clip is placed back on the track the FIRST kept
    clip originally occupied (`first_video_playlist`/`first_audio_playlist`)
    rather than always defaulting to V1/A1: since baking always collapses
    every video/audio track down to exactly one clip each, that track is
    guaranteed to be free for it (every other video/audio playlist gets
    cleared during write-back regardless)."""
    baked_path = os.path.join(
        os.path.dirname(project_path),
        os.path.splitext(os.path.basename(project_path))[0] + "_speechonly_baked.mp4",
    )
    print(f"Baked video will be saved to: {baked_path}")
    if not _confirm_overwrite(baked_path):
        print("Aborted: not overwriting existing file.", file=sys.stderr)
        sys.exit(1)
    with tempfile.TemporaryDirectory() as tmpdir:
        segment_paths = []
        total_segments = len(video_final)
        # Weight progress/ETA by each segment's OUTPUT (post-speed) duration,
        # since that's roughly proportional to encoding work.
        durations = [(v.out_frames + 1 - v.in_frames) / fps / speed for v in video_final]
        total_duration = sum(durations) or 1.0
        done_duration = 0.0
        start_time = time.time()
        for i, v in enumerate(video_final):
            resource = resource_by_video_chain[v.chain_id]
            start_s = v.in_frames / fps
            end_s = (v.out_frames + 1) / fps
            seg_path = os.path.join(tmpdir, f"seg{i}.mp4")
            extract_segment(resource, float(start_s), float(end_s), seg_path, speed, compensate_pitch)
            segment_paths.append(seg_path)

            done_duration += durations[i]
            elapsed = time.time() - start_time
            pct = 100 * done_duration / total_duration
            size_so_far = sum(os.path.getsize(p) for p in segment_paths)
            eta = elapsed * (total_duration - done_duration) / done_duration if done_duration else 0.0
            print(f"  [{i + 1}/{total_segments}] {pct:.1f}% done, "
                  f"{_format_size(size_so_far)} so far, ETA {_format_duration(eta)}")
        list_path = os.path.join(tmpdir, "concat_list.txt")
        print("Concatenating segments...")
        concat_segments(segment_paths, baked_path, list_path)

    new_frames = probe_frame_count(baked_path, float(fps))

    video_chain = ET.Element("chain", {"id": "speechonly_video"})
    audio_chain = ET.Element("chain", {"id": "speechonly_audio"})
    for chain in (video_chain, audio_chain):
        for name, value in [("resource", baked_path), ("mlt_service", "avformat-novalidate")]:
            prop = ET.SubElement(chain, "property", {"name": name})
            prop.text = value

    new_video_final = [FinalEntry("speechonly_video", 0, new_frames - 1, ET.Element("entry"), first_video_playlist)]
    new_audio_final = [FinalEntry("speechonly_audio", 0, new_frames - 1, ET.Element("entry"), first_audio_playlist)]
    return new_video_final, new_audio_final, [video_chain, audio_chain], baked_path


def run(project_path, threshold=0.5, min_speech_ms=400, min_silence_ms=700, pad_ms=200,
        contiguous=False, speed=1.0, compensate_pitch=True):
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

    tree = ET.parse(project_path)
    root = tree.getroot()

    fps = get_project_fps(root)
    print(f"Project framerate: {float(fps):.3f} fps")

    # Step 0: flatten the timeline (merge/align multi-track projects into
    # one video + one audio track, always gap-free from frame 0).
    try:
        flat = flatten_tracks(root, fps)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    for ref in flat.video_refs + flat.audio_refs:
        if not os.path.isfile(ref.resource):
            print(f"ERROR: source media file not found on disk: {ref.resource}", file=sys.stderr)
            sys.exit(1)

    print(f"Flattened timeline: {len(flat.video_refs)} clip(s) across the video/audio tracks.")

    # Pre-edit total length (measured from the playlist/track structure
    # itself, NOT just the sum of real clip durations - see
    # _measure_playlist_frames), used to patch matching tractor 'out' /
    # kdenlive:duration values.
    tc_to_frames, frames_to_tc = make_time_converters(fps)
    old_total_frames = measure_playlist_frames(flat.video_playlists[0], tc_to_frames)
    old_out_tc = frames_to_tc(old_total_frames - 1)
    old_duration_tc = frames_to_tc(old_total_frames)

    # Step 2-3: extract audio for every clip, concatenate, run VAD once
    # over the whole flattened timeline.
    print("Extracting audio track(s)...")
    audio_chunks = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, ref in enumerate(flat.audio_refs):
            wav_path = os.path.join(tmpdir, f"audio{i}.wav")
            start_s = ref.in_frames / fps
            duration_s = (ref.out_frames - ref.in_frames + 1) / fps
            extract_mono_audio(ref.resource, wav_path, start_s=float(start_s), duration_s=float(duration_s))
            audio_chunks.append(read_wave_mono16(wav_path))
    audio = np.concatenate(audio_chunks) if len(audio_chunks) > 1 else audio_chunks[0]

    print("Loading Silero VAD model...")
    model = OnnxSileroVAD(model_path)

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

    # Step 4: map speech segments back to real cuts.
    video_final, audio_final = map_segments_to_refs(flat.video_refs, flat.audio_refs, segments, fps)
    if not video_final:
        print("ERROR: no valid speech segments computed - aborting without modifying anything.", file=sys.stderr)
        sys.exit(1)

    new_chains = []
    resource_by_video_chain = {r.chain_id: r.resource for r in flat.video_refs}
    resource_by_audio_chain = {r.chain_id: r.resource for r in flat.audio_refs}

    # Step 5: --contiguous (baked, re-encoded) and/or --speed (native,
    # non-destructive "Change Speed", unless baking already re-encodes).
    if contiguous:
        print("Baking kept segments into one continuous clip (this re-encodes video)...")
        video_final, audio_final, new_chains, baked_path = _bake_contiguous(
            project_path, video_final, audio_final, resource_by_video_chain, speed, compensate_pitch, fps,
            flat.video_refs[0].source_playlist, flat.audio_refs[0].source_playlist,
        )
        print(f"Baked media: {baked_path}")
    elif speed != 1.0:
        print(f"Applying {speed}x speed ({'with' if compensate_pitch else 'without'} pitch compensation)...")
        video_refs_for_speed = [
            ClipRef(fe.chain_id, resource_by_video_chain[fe.chain_id], fe.in_frames, fe.out_frames,
                    fe.template_entry, fe.source_playlist)
            for fe in video_final
        ]
        audio_refs_for_speed = [
            ClipRef(fe.chain_id, resource_by_audio_chain[fe.chain_id], fe.in_frames, fe.out_frames,
                    fe.template_entry, fe.source_playlist)
            for fe in audio_final
        ]
        apply_speed_to_refs(root, video_refs_for_speed, speed, compensate_pitch, fps)
        apply_speed_to_refs(root, audio_refs_for_speed, speed, compensate_pitch, fps)
        video_final = [
            FinalEntry(r.chain_id, r.in_frames, r.out_frames, r.template_entry, r.source_playlist)
            for r in video_refs_for_speed
        ]
        audio_final = [
            FinalEntry(r.chain_id, r.in_frames, r.out_frames, r.template_entry, r.source_playlist)
            for r in audio_refs_for_speed
        ]

    # Step 6: write the cut (+ speed/baked) result back onto each clip's
    # ORIGINAL track, patch durations, and insert any new producer/chain
    # elements.
    write_track_entries(flat.video_playlists, video_final, fps)
    write_track_entries(flat.audio_playlists, audio_final, fps)

    insert_at = next((i for i, el in enumerate(root) if el.tag == "playlist"), len(list(root)))
    for chain in new_chains:
        root.insert(insert_at, chain)
        insert_at += 1
        register_new_bin_clip(root, chain)

    new_total_frames = sum(fe.out_frames - fe.in_frames + 1 for fe in video_final)
    new_out_tc = frames_to_tc(new_total_frames - 1)
    new_duration_tc = frames_to_tc(new_total_frames)

    changed = patch_durations(root, old_out_tc, old_duration_tc, new_out_tc, new_duration_tc)
    print(f"Updated {changed} duration/out reference(s) "
          f"({old_duration_tc} -> {new_duration_tc}).")

    return tree


def save_interactively(tree, project_path, suffix="_speech_only"):
    """Ask where to save (never overwrite the input file automatically).

    `suffix` is appended to the original file's stem to build the
    suggested output filename (e.g. "_speech_only" -> "project_speech_only.kdenlive"),
    so this can be reused as-is by other entry points (see kdenlive_concat.py).
    """
    default_out = os.path.join(
        os.path.dirname(project_path),
        os.path.splitext(os.path.basename(project_path))[0] + f"{suffix}.kdenlive",
    )
    while True:
        out_path = input(f"Save modified project as [{default_out}]: ").strip() or default_out
        if _confirm_overwrite(out_path):
            break
        default_out = out_path

    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    print(f"Saved: {out_path}")
    return out_path
