# KdenliveTools

A small collection of standalone command-line scripts for editing
`.kdenlive` (MLT XML) projects, all sharing a common `kdenlivetools/`
package so the timeline-editing logic (parsing, flattening tracks,
writing clips back, patching durations) is written once and reused
across tools rather than duplicated:

- **`kdenlive_speech_split.py`** — splits clips, keeping only the parts
  where someone is talking (documented below).
- **`kdenlive_concat.py`** — concatenates every clip on every track
  back-to-back, removing blanks, with the sole goal of a never-empty
  timeline (see its own section below).

## kdenlive_speech_split.py

Splits the single video/audio clip of a Kdenlive project into many small
clips, keeping only the parts where someone is talking, placed back-to-back
on the timeline (silence removed, "ripple" style).

It uses [Silero VAD](https://github.com/snakers4/silero-vad) (a small
neural voice-activity-detection model) to tell speech apart from
background noise (wind, engine, music, etc.), which is much more reliable
than simple volume/silence detection for noisy outdoor footage. The
model itself is run through a small torch-free reimplementation using
`onnxruntime` directly (see "Why does this need torch?" below).

## What it does

1. Reads your `.kdenlive` project (MLT XML). **Step 0**: if the timeline
   has multiple video/audio tracks, they're first flattened (aligned,
   blanks removed) into one single video track + one single audio track,
   in timeline order — same as manually merging tracks in Kdenlive first.
2. Extracts the audio for every clip on that flattened timeline with
   `ffmpeg` (fast, no video decoding involved).
3. Runs Silero VAD once over all of it to find "talking" segments.
4. Rewrites the timeline so only the talking segments remain, placed
   back-to-back with **no blank/silence ever left**, not even before the
   very first clip, and fixes up the total project duration.
5. Optionally speeds the kept segments up/down (`--speed`) and/or bakes
   them into one physical file (`--contiguous`) — see below.
6. Asks you where to save the result — it **never overwrites your
   original project file**.

## Requirements

- `ffmpeg` / `ffprobe` in `PATH`
- Python 3.9+
- Python packages: `numpy`, `onnxruntime`, `silero-vad` (pinned to
  `6.2.1`, the exact version this script's hand-written ONNX inference
  code was built and tested against)

Install everything with:

```bash
# CPU-only torch/torchaudio first (~200MB), so the next command doesn't
# pull the much larger default CUDA build (~4GB) - see below.
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install numpy onnxruntime silero-vad==6.2.1
```

The script checks all of the above on startup (by trying to `import
silero_vad`) and prints a clear warning (instead of crashing) pointing
back to this section if anything is missing.

### Why does this need torch?

The script's own VAD code only uses `onnxruntime` + `numpy` — it never
imports `torch`. However, the `silero-vad` pip package (which we only use
to locate its bundled `silero_vad.onnx` model file, via
`silero_vad.__file__`) unconditionally depends on `torch`/`torchaudio`,
even though we don't need them. Installing the CPU-only build first (as
shown above) keeps this to ~200MB instead of the ~4GB default CUDA build.


## Usage

```bash
python3 kdenlive_speech_split.py /path/to/project.kdenlive
```

It will print progress, a summary of how much of the audio was detected as
speech, and finally prompt for where to save the new project (defaults to
`<project>_speech_only.kdenlive` next to the original).

### Tuning options

| Flag | Default | Meaning |
|---|---|---|
| `--threshold` | `0.5` | Speech probability above which a chunk counts as speech (0-1). Lower = more sensitive (more gets kept). |
| `--min-speech-ms` | `400` | Speech segments shorter than this are discarded (likely noise blips). |
| `--min-silence-ms` | `700` | Minimum silence duration before a cut is made. Lower = more, shorter cuts. |
| `--pad-ms` | `200` | Padding added before/after each kept segment, so words aren't clipped. |

Example, more aggressive cutting:

```bash
python3 kdenlive_speech_split.py --min-silence-ms 400 --pad-ms 150 project.kdenlive
```

### Speed, pitch and contiguous output

| Flag | Default | Meaning |
|---|---|---|
| `--speed` | `1.0` | Speed multiplier applied to the kept segments, **after** cutting (e.g. `1.2` = 20% faster, `0.8` = 20% slower). |
| `--compensate-pitch` / `--no-compensate-pitch` | compensate (on) | Whether pitch is kept constant while speed changes, exactly like Kdenlive's own "Change Speed" dialog checkbox. |
| `--contiguous` | off | Bake the kept segments into **one single re-encoded clip** per track (via `ffmpeg`), instead of leaving them as separate back-to-back clip entries. |

Without `--contiguous`, `--speed` is applied non-destructively using
Kdenlive's own native "Change Speed" mechanism (an MLT `timewarp`
producer) — the exact same thing you'd get by right-clicking a clip and
choosing "Change Speed" in the UI, just automated. No re-encoding, no
quality loss, and it's still editable/reversible from within Kdenlive
afterwards.

With `--contiguous`, the kept segments are physically re-encoded and
concatenated into one new media file (so `--speed`, in that case, is
baked into the file via `ffmpeg` filters rather than a `timewarp`
producer). This is slower and lossy (re-encode), but gives you a single
clip instead of many.

```bash
# 20% faster, pitch-compensated (like Kdenlive's UI), non-destructive
python3 kdenlive_speech_split.py --speed 1.2 project.kdenlive

# Bake everything into one continuous, slightly slowed-down clip
python3 kdenlive_speech_split.py --contiguous --speed 0.9 project.kdenlive
```

## Project structure

`kdenlive_speech_split.py` and `kdenlive_concat.py` at the repo root are
thin entry points; the actual implementation lives in the shared
`kdenlivetools/` package, split into small, single-purpose modules:

| Module                 | Responsibility                                   |
|-------------------------|---------------------------------------------------|
| `dependencies.py`       | Checks required tools/libraries are installed     |
| `timecode.py`           | Frame <-> `HH:MM:SS.mmm` timecode conversions      |
| `kdenlive_project.py`   | Shared MLT XML helpers (fps, duration patching)   |
| `timeline.py`           | Flattens tracks, maps VAD segments to real cuts   |
| `speed.py`              | Native Kdenlive "Change Speed" (MLT timewarp)     |
| `render.py`             | `--contiguous` baking via `ffmpeg` (re-encode)    |
| `audio.py`              | ffmpeg audio extraction + wav loading             |
| `vad.py`                | Silero VAD inference (onnxruntime, torch-free)    |
| `pipeline.py`           | Wires the above into `kdenlive_speech_split.py`'s workflow |
| `cli.py`                | `kdenlive_speech_split.py` argument parsing/entry point |
| `concat.py`             | Wires `timeline.py`/`kdenlive_project.py` into `kdenlive_concat.py`'s workflow (no VAD/ffmpeg needed) |
| `concat_cli.py`         | `kdenlive_concat.py` argument parsing/entry point |

`timeline.py` and `kdenlive_project.py` are shared by both tools; only
`pipeline.py`/`concat.py` depend on more than one of the other modules,
so each piece (e.g. the XML editing, or the VAD code) can be read,
tested, or reused on its own — including by future scripts.

## kdenlive_concat.py

Concatenates every clip on every track of a Kdenlive project back-to-back
(blanks removed), keeping clips in their original order and on their
original track. Its sole goal is a **never-empty timeline** — no speech
detection, no re-encoding, no `ffmpeg`/VAD dependencies involved, just XML
surgery reusing the same track-flattening and write-back logic as
`kdenlive_speech_split.py`'s "step 0"/"step 6" (see `timeline.py`).

### Usage

```bash
python3 kdenlive_concat.py /path/to/project.kdenlive
```

It prints the number of flattened clips, then prompts for where to save
the new project (defaults to `<project>_concat.kdenlive` next to the
original — the input file is never overwritten automatically).

### Limitations

- Same track-sync requirement as `kdenlive_speech_split.py`: video and
  audio tracks must be cut identically once flattened (see below).
- Since blanks are removed and clips are pulled together, deliberate
  gaps you placed on the timeline (e.g. for pacing) are lost — only use
  this when the goal really is "no empty timeline at all".

## Limitations (kdenlive_speech_split.py)

- Assumes video and audio tracks are cut identically (same number of
  clips, same durations on each side) once flattened — this is how a
  single clip with embedded audio normally looks in Kdenlive. If video
  and audio have been edited independently the script aborts with an
  explanation rather than guessing.
- `--contiguous` re-encodes by reading each kept segment from the
  **video track's** source file, assuming it also contains the correct
  audio (true for ordinary single-file clips with embedded sound; not
  the case if your video and audio tracks reference genuinely different
  source files).
- Always review the result in Kdenlive before deleting the original
  project or the source media.

## Managing this repo in VS Code

This is a plain git repository, no special VS Code project setup is
required.

- **Open it**: `File > Open Folder...` and pick this folder (or
  `code /fillMe/Projects/KdenliveTools` from a terminal).
- **Source Control view** (`Ctrl+Shift+G`): shows changed/untracked files;
  stage and commit from there instead of the CLI if you prefer a GUI.
- **`.gitignore`**: keeps `silero_vad.onnx` (the VAD model binary) out of
  git history since it can always be re-fetched (see above) — no need to
  bloat the repo with it.
- **Python environment**: if you use the VS Code Python extension, select
  the interpreter that has `numpy`/`onnxruntime` installed
  (`Ctrl+Shift+P` > `Python: Select Interpreter`) so linting/IntelliSense
  resolve the imports correctly.
- **Running/debugging**: use a simple `launch.json` (Run and Debug view)
  with `"program": "${workspaceFolder}/kdenlive_speech_split.py"` (or
  `.../kdenlive_concat.py`) and `"args": ["/path/to/project.kdenlive"]`
  if you want to step through it in the debugger.
