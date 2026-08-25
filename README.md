# Kdenlive Speech Split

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

1. Reads your `.kdenlive` project (MLT XML) and finds the main clip on the
   timeline (the video, with its paired audio copy — that's how Kdenlive
   stores a single clip that has both video and audio).
2. Extracts just the audio track from the source video file with `ffmpeg`
   (fast, no video decoding involved).
3. Runs Silero VAD on that audio to find "talking" segments.
4. Rewrites the timeline so the one long clip becomes many short clips,
   one per talking segment, placed back-to-back, and fixes up the total
   project duration.
5. Asks you where to save the result — it **never overwrites your original
   project file**.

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

## Project structure

`kdenlive_speech_split.py` at the repo root is just a thin, backward
compatible entry point (`python3 kdenlive_speech_split.py ...` still works
exactly as before). The actual implementation lives in the
`kdenlivespeechsplit/` package, split into small, single-purpose modules:

| Module                 | Responsibility                                   |
|-------------------------|---------------------------------------------------|
| `dependencies.py`       | Checks required tools/libraries are installed     |
| `timecode.py`           | Frame <-> `HH:MM:SS.mmm` timecode conversions      |
| `kdenlive_project.py`   | Kdenlive/MLT XML domain model + editing           |
| `audio.py`              | ffmpeg audio extraction + wav loading             |
| `vad.py`                | Silero VAD inference (onnxruntime, torch-free)    |
| `pipeline.py`           | Wires the above into the end-to-end workflow      |
| `cli.py`                | Argument parsing + program entry point            |

Only `pipeline.py` depends on more than one of the other modules, so each
piece (e.g. the XML editing, or the VAD code) can be read, tested, or
reused on its own.

## Limitations

- Only supports the common "one clip on the timeline" project layout
  (a single video+audio clip, optionally with a leading blank/offset). If
  the project has multiple distinct clips on the timeline, the script
  aborts with an explanation rather than guessing.
- Always review the result in Kdenlive before deleting the original
  project or the source media.

## Managing this repo in VS Code

This is a plain git repository, no special VS Code project setup is
required.

- **Open it**: `File > Open Folder...` and pick this folder (or
  `code /fillMe/Projects/KdenliveSpeechSplit` from a terminal).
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
  with `"program": "${workspaceFolder}/kdenlive_speech_split.py"` and
  `"args": ["/path/to/project.kdenlive"]` if you want to step through it
  in the debugger.
