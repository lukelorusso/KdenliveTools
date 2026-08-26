# KdenliveTools

A small collection of standalone command-line scripts for editing
`.kdenlive` (MLT XML) projects, all sharing a common `kdenlivetools/`
package so the timeline-editing logic (parsing, flattening tracks,
writing clips back, patching durations, ranged `--begin`/`--end`
editing) is written once and reused across tools rather than
duplicated:

- **[`kdenlive_speech_split.py`](#kdenlive_speech_splitpy)** — splits
  clips, keeping only the parts where someone is talking (voice
  activity detection).
- **[`kdenlive_concat.py`](#kdenlive_concatpy)** — concatenates every
  clip on every track back-to-back, removing blanks, with the sole
  goal of a never-empty timeline.
- **[`kdenlive_av_relink.py`](#kdenlive_av_relinkpy)** — re-links video
  and audio clips that sit at the same spot on the timeline but have
  lost Kdenlive's "link" between them (see
  [Shared: video/audio link preservation](#shared-videoaudio-link-preservation)
  below).

All three tools:

- read/write plain `.kdenlive` (MLT XML) project files and **never
  overwrite your original file** — they always prompt for a new output
  path (`<project>_speech_only.kdenlive` / `<project>_concat.kdenlive` /
  `<project>_relinked.kdenlive` by default).
- support the same `--begin`/`--end` ranged-editing flags, in the same
  `HH:MM:SS:FF` timecode format Kdenlive's own playhead shows (see
  [Shared: --begin / --end](#shared---begin----end-ranged-editing)
  below).
- are thin `argparse` entry points at the repo root over a shared
  `kdenlivetools/` package (see [Project structure](#project-structure)).

## Requirements

- `ffmpeg` / `ffprobe` in `PATH` — required by
  `kdenlive_speech_split.py` (audio extraction, `--contiguous` baking);
  **not** required by `kdenlive_concat.py` or `kdenlive_av_relink.py`
  (both are pure XML surgery, no media decoding at all).
- Python 3.9+
- Python packages (only needed for `kdenlive_speech_split.py`):
  `numpy`, `onnxruntime`, `silero-vad` (pinned to `6.2.1`, the exact
  version this script's hand-written ONNX inference code was built and
  tested against).

Install everything with:

```bash
# CPU-only torch/torchaudio first (~200MB), so the next command doesn't
# pull the much larger default CUDA build (~4GB) - see below.
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install numpy onnxruntime silero-vad==6.2.1
```

`kdenlive_speech_split.py` checks all of the above on startup (by
trying to `import silero_vad`) and prints a clear warning (instead of
crashing) pointing back to this section if anything is missing.
`kdenlive_concat.py` has no such dependencies to check.

### Why does kdenlive_speech_split.py need torch?

Its own VAD code only uses `onnxruntime` + `numpy` — it never imports
`torch`. However, the `silero-vad` pip package (which we only use to
locate its bundled `silero_vad.onnx` model file, via
`silero_vad.__file__`) unconditionally depends on `torch`/`torchaudio`,
even though we don't need them. Installing the CPU-only build first (as
shown above) keeps this to ~200MB instead of the ~4GB default CUDA build.

## Shared: --begin / --end (ranged editing)

Both tools accept the same pair of optional flags, in the SMPTE-style
`HH:MM:SS:FF` timecode format Kdenlive's own playhead/timeline
ruler shows (e.g. `00:19:58:08`):

```bash
python3 kdenlive_speech_split.py project.kdenlive --begin 00:19:58:08
python3 kdenlive_concat.py       project.kdenlive --begin 00:19:58:08 --end 00:24:10:00
python3 kdenlive_av_relink.py    project.kdenlive --begin 00:19:58:08 --end 00:24:10:00
```

The idea is the same for all three tools: restrict the edit to just the
clips overlapping `[--begin, --end]` (both inclusive), leaving
everything outside that window untouched:

- Omitting `--begin` means "from the very start"; omitting `--end`
  means "through the end of the timeline". Passing an `--end` beyond
  the timeline's actual length (or into otherwise-empty trailing
  space) behaves exactly like omitting `--end` — nothing needs to
  clamp against it, since nothing can ever be "after" a point beyond
  all existing content.
- Content entirely **before** `--begin` is left byte-for-byte
  untouched, at its original position.
- Content entirely **after** `--end` is left untouched **in content**,
  but shifts earlier in the timeline by exactly the total amount of
  blank/silence space removed from within the range (a scoped "ripple
  delete") — so nothing after the range ever gets a random gap
  inserted where the range used to be. (`kdenlive_av_relink.py` never
  removes anything, so this doesn't apply to it — see its own section.)
- If no clip at all overlaps the given range, all three tools treat it
  as a no-op rather than an error (still applying any blank-space
  trimming that touches the range's edges, for the two tools where
  that applies).

**What counts as "the edit" differs per tool**, since they do
fundamentally different things to begin with:

- For `kdenlive_concat.py`, the only "edit" is removing blank gaps —
  clips themselves are never touched, so ranged mode only affects
  which gaps get removed (see its own section below for the exact
  trim/keep rules and a worked example).
- For `kdenlive_speech_split.py`, "the edit" is the *entire* per-clip
  pipeline — VAD/cutting **and** `--speed`/`--contiguous`/
  `--compensate-pitch` are all scoped to just the in-range clips; clips
  outside the range are not re-cut, sped up, or re-encoded at all (see
  its own section below). A single clip that straddles `--begin`/
  `--end` (e.g. one long, never-cut recording spanning most of the
  timeline) is physically **split at the boundary**: the outside
  portion(s) are kept byte-for-byte identical (same producer, just a
  shorter `in`/`out` window), and only the inside portion is fed
  through VAD.
- For `kdenlive_av_relink.py`, "the edit" is only adding a missing
  video/audio link — it never removes gaps, moves, or re-encodes
  anything, so ranged mode just limits which clip pairs it's allowed
  to link (see its own section below).

Internally this is implemented once, in `timeline.py`/
`kdenlive_project.py`, and reused by all three tools' pipelines (see
[Project structure](#project-structure)) — see `timecode.py`'s
`parse_range()`/`describe_range()` for the shared parsing/validation,
and `kdenlive_project.py`'s `apply_duration_patch()` for the shared
"patch the project's overall duration" tail end.

## Shared: video/audio link preservation

Kdenlive lets you "link" a clip's video and audio pieces together (the
little chain icon shown between them on the timeline), so that moving
or trimming one also moves or trims the other. Internally, Kdenlive
stores that link as a plain "track + position" reference — not
anything tied to the clip itself — so any tool that moves clips around
(removing blank gaps, cutting for speech) can silently break the link
for every clip that ends up at a different position. Without a fix, a
clip could reopen in Kdenlive with its video/audio link gone, with no
warning at all.

`kdenlive_speech_split.py` and `kdenlive_concat.py` both guard against
this automatically: after every run, they

1. drop any pre-existing link that no longer points at a real clip
   (its position moved, or that clip no longer exists), then
2. re-link any video/audio clip pair that ends up starting at the same
   timeline position, as long as neither clip is already part of some
   other group and the match is unambiguous (exactly one video clip and
   one audio clip share that position — a position with more than one
   candidate on either side is left alone rather than guessed at).

See `kdenlivetools/groups.py` for the implementation.

If a project already has unlinked video/audio clips — for example from
manual editing in Kdenlive, or from a project edited by an older
version of these tools, before this fix existed — running
`kdenlive_av_relink.py` (below) will find and re-link them, without
touching anything else in the project.

## kdenlive_speech_split.py

Splits the single video/audio clip of a Kdenlive project into many small
clips, keeping only the parts where someone is talking, placed back-to-back
on the timeline (silence removed, "ripple" style).

It uses [Silero VAD](https://github.com/snakers4/silero-vad) (a small
neural voice-activity-detection model) to tell speech apart from
background noise (wind, engine, music, etc.), which is much more reliable
than simple volume/silence detection for noisy outdoor footage. The
model itself is run through a small torch-free reimplementation using
`onnxruntime` directly (see "Why does this need torch?" above).

### What it does

1. Reads your `.kdenlive` project (MLT XML). **Step 0**: if the timeline
   has multiple video/audio tracks, they're first flattened (aligned,
   blanks removed) into one single video track + one single audio track,
   in timeline order — same as manually merging tracks in Kdenlive first.
   With `--begin`/`--end`, only the clips overlapping that range are fed
   into the steps below; everything outside it is set aside untouched
   (see [Shared: --begin / --end](#shared---begin----end-ranged-editing)).
2. Extracts the audio for every (in-range) clip with `ffmpeg` (fast, no
   video decoding involved).
3. Runs Silero VAD once over all of it to find "talking" segments.
4. Rewrites the timeline so only the talking segments remain, placed
   back-to-back with **no blank/silence ever left** within the
   processed range, and fixes up the total project duration.
5. Optionally speeds the kept segments up/down (`--speed`) and/or bakes
   them into one physical file (`--contiguous`) — see below.
6. Asks you where to save the result — it **never overwrites your
   original project file**.

### Usage

```bash
python3 kdenlive_speech_split.py /path/to/project.kdenlive

# Only cut/speed/bake clips between two points on the timeline (see the
# shared --begin/--end section above); clips outside stay untouched.
python3 kdenlive_speech_split.py project.kdenlive --begin 00:19:58:08 --end 00:24:10:00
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
| `--begin` / `--end` | none (whole timeline) | Restrict VAD/`--speed`/`--contiguous` to clips overlapping this range — see [Shared: --begin / --end](#shared---begin----end-ranged-editing). |

Example, more aggressive cutting:

```bash
python3 kdenlive_speech_split.py --min-silence-ms 400 --pad-ms 150 project.kdenlive
```

### Speed, pitch and contiguous output

| Flag | Default | Meaning |
|---|---|---|
| `--speed` | `1.0` | Speed multiplier applied to the kept segments, **after** cutting (e.g. `1.2` = 20% faster, `0.8` = 20% slower). `0.0` is a sentinel for "no speed change" (same as omitting the flag). |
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

With `--begin`/`--end`, both of these apply **only to the in-range
clips**: clips before/after the range are never re-cut, sped up, or
re-encoded, regardless of `--speed`/`--contiguous`.

```bash
# 20% faster, pitch-compensated (like Kdenlive's UI), non-destructive
python3 kdenlive_speech_split.py --speed 1.2 project.kdenlive

# Bake everything into one continuous, slightly slowed-down clip
python3 kdenlive_speech_split.py --contiguous --speed 0.9 project.kdenlive

# Only speed up the clips between two timeline points; everything else
# (before/after) is left completely untouched.
python3 kdenlive_speech_split.py --speed 1.5 --begin 00:01:00:00 --end 00:02:30:00 project.kdenlive
```

### Limitations

- Assumes video and audio tracks are cut identically (same number of
  clips, same durations *and* playback speed on each side) once
  flattened — this is how a single clip with embedded audio normally
  looks in Kdenlive. If video and audio have been edited independently,
  or use different speeds, the script aborts with an explanation rather
  than guessing.
- `--contiguous` re-encodes by reading each kept segment from the
  **video track's** source file, assuming it also contains the correct
  audio (true for ordinary single-file clips with embedded sound; not
  the case if your video and audio tracks reference genuinely different
  source files).
- Clips already speed-changed (an MLT `timewarp` producer, e.g. from
  Kdenlive's own "Change Speed" or from a previous `--speed` run of this
  script) are fully supported for re-cutting/re-baking: the tool reads
  the real underlying speed factor and correctly re-derives the actual
  source audio window before running VAD, so speech detection stays
  aligned regardless of the clip's playback speed.
- However, applying a **new** `--speed` (non-`--contiguous`) on top of a
  clip that's *already* speed-changed isn't supported yet — the script
  aborts with an explanation instead of silently producing an
  incorrectly composed speed. Use `--contiguous` in that case (it
  re-encodes from the real source and composes speeds correctly), or
  re-run without `--speed`.
- Always review the result in Kdenlive before deleting the original
  project or the source media.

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

# Only remove blank space between two points on the timeline (see the
# shared --begin/--end section above); clips are never touched either way.
python3 kdenlive_concat.py project.kdenlive --begin 00:19:58:08
python3 kdenlive_concat.py project.kdenlive --begin 00:19:58:08 --end 00:24:10:00
python3 kdenlive_concat.py project.kdenlive --end 00:24:10:00
```

It prints the number of flattened clips (or, in ranged mode, how many
blank frames were removed), then prompts for where to save the new
project (defaults to `<project>_concat.kdenlive` next to the original —
the input file is never overwritten automatically).

### --begin / --end for this tool, specifically

Since this tool's only "edit" is removing blank gaps (clips are never
trimmed, split, or reordered), ranged mode here is simpler than in
`kdenlive_speech_split.py`: it only decides which **gaps** get removed.

- Only blank space between `--begin` and `--end` (both inclusive) is
  removed. A gap straddling one edge of the range is trimmed down to
  just its outside portion.
- Example: a 30-frame gap sits at timeline position 150-179. Running
  with `--begin 00:00:02:40` (frame 160) trims that gap down to just its
  first 10 frames (150-159); running with `--begin 00:00:02:30` (frame
  150, exactly the gap's start) removes the entire gap, since the whole
  gap is at/after `--begin`.
- Each track is processed **independently**, using its own real
  (pre-edit) timeline position (as you'd see scrubbing Kdenlive's
  playhead) — not reassembled into one single serialized sequence the
  way the unbounded/default mode does. For the common case of one V+A
  track pair, both modes produce the same result; only unusual
  multi-video-track projects can tell them apart.
- If different tracks lose different amounts of blank space within the
  range, the project's overall duration bookkeeping (`kdenlive:duration`
  properties, tractor/track `out` attributes) follows the **first**
  track only — a documented simplification.

### Limitations

- Same track-sync requirement as `kdenlive_speech_split.py`: video and
  audio tracks must be cut identically once flattened — this only
  applies to the **default** (unbounded) mode; `--begin`/`--end` mode
  processes every track independently and has no such requirement.
- Since blanks are removed and clips are pulled together, deliberate
  gaps you placed on the timeline (e.g. for pacing) are lost — only use
  this when the goal really is "no empty timeline at all" (or scope it
  down with `--begin`/`--end`).

## kdenlive_av_relink.py

Standalone tool that scans a project for video and audio clips that sit
at the exact same position on the timeline but aren't linked together
— see [Shared: video/audio link preservation](#shared-videoaudio-link-preservation)
above for what that link is and how a project can end up with it
missing — and re-establishes that link where it finds a clear match.
It is **purely additive**: it never moves, cuts, re-encodes, or removes
any clip, and it never touches or overrides a clip that's already part
of some group (even a manual/non-standard one).

### Usage

```bash
python3 kdenlive_av_relink.py /path/to/project.kdenlive

# Only look for unlinked pairs starting within a timeline window (see
# the shared --begin/--end section above) - useful on a large project
# where you only noticed broken links in one area.
python3 kdenlive_av_relink.py project.kdenlive --begin 00:19:58:08
python3 kdenlive_av_relink.py project.kdenlive --begin 00:19:58:08 --end 00:24:10:00
python3 kdenlive_av_relink.py project.kdenlive --end 00:24:10:00
```

It prints how many pairs it linked (or that none were found), then
prompts for where to save the new project (defaults to
`<project>_relinked.kdenlive` next to the original — the input file is
never overwritten automatically).

### Limitations

- Only links a video clip and an audio clip that both start at the
  *exact* same frame position. If more than one candidate clip shares
  that position on either side, the match is ambiguous and that
  position is skipped entirely, rather than guessed at.
- Doesn't attempt to detect or fix any other kind of project issue
  (missing media, mismatched durations, etc.) — it only adds links.

## Project structure

`kdenlive_speech_split.py`, `kdenlive_concat.py`, and
`kdenlive_av_relink.py` at the repo root are thin entry points; the
actual implementation lives in the shared `kdenlivetools/` package,
split into small, single-purpose modules:

| Module                 | Responsibility                                   |
|-------------------------|---------------------------------------------------|
| `dependencies.py`       | Checks required tools/libraries are installed (speech-split only) |
| `timecode.py`           | Frame <-> timecode conversions: MLT's internal `HH:MM:SS.mmm` format, user-facing SMPTE `HH:MM:SS:FF` (`--begin`/`--end`), and the shared `parse_range()`/`describe_range()` helpers |
| `kdenlive_project.py`   | Shared MLT XML helpers (fps, duration measuring/patching) |
| `timeline.py`           | Flattens tracks, maps VAD segments to real cuts, and the shared `--begin`/`--end` splitting/write-back (`split_playlist_by_range()`, `write_track_entries_ranged()`) |
| `groups.py`             | Keeps Kdenlive's video/audio clip "link" data in sync after an edit (see [Shared: video/audio link preservation](#shared-videoaudio-link-preservation)) |
| `speed.py`              | Native Kdenlive "Change Speed" (MLT timewarp) — speech-split only |
| `render.py`             | `--contiguous` baking via `ffmpeg` (re-encode) — speech-split only |
| `audio.py`              | ffmpeg audio extraction + wav loading — speech-split only |
| `vad.py`                | Silero VAD inference (onnxruntime, torch-free) — speech-split only |
| `pipeline.py`           | Wires the above into `kdenlive_speech_split.py`'s workflow |
| `cli.py`                | `kdenlive_speech_split.py` argument parsing/entry point |
| `concat.py`             | Wires `timeline.py`/`kdenlive_project.py` into `kdenlive_concat.py`'s workflow (no VAD/ffmpeg needed) |
| `concat_cli.py`         | `kdenlive_concat.py` argument parsing/entry point |
| `relink.py`             | Wires `groups.py` into `kdenlive_av_relink.py`'s workflow (no VAD/ffmpeg needed) |
| `relink_cli.py`         | `kdenlive_av_relink.py` argument parsing/entry point |

`timeline.py` and `kdenlive_project.py` are shared by both tools; only
`pipeline.py`/`concat.py` depend on more than one of the other modules,
so each piece (e.g. the XML editing, or the VAD code) can be read,
tested, or reused on its own — including by future scripts.

## Running the tests

Unit tests for all three tools live in `test/`, alongside a real short
sample clip (`test/testvideo_540p60.mp4`) and shared fixture-building
helpers (`test/helpers.py`) that synthesize throwaway `.kdenlive`
projects. They use only the standard library's `unittest` (no extra
test dependency).

```sh
python3 -m unittest discover -s test -v
```

- `test_kdenlive_speech_split.py` runs the real pipeline (VAD included)
  end-to-end — no mocking. It exercises every float-typed CLI option
  (`--speed`, `--threshold`) with negative, `0.0`, and positive values —
  including the `--speed 0.0` "no speed change" sentinel — plus
  `--contiguous`, `--compensate-pitch`/`--no-compensate-pitch`, the
  millisecond options, `--begin`/`--end` ranged mode (before/in-range/
  after zones, boundary inclusivity, interaction with `--speed`, no-op
  ranges, invalid input), and a few full subprocess invocations of the
  script itself. Needs the same runtime dependencies as the script
  (ffmpeg/ffprobe, numpy, onnxruntime, silero-vad — see Requirements
  above) **and** the real test video — it's the only file that needs
  either.
- `test_kdenlive_concat.py` builds synthetic multi-track/multi-clip
  projects (clips + blanks, several V/A track pairs, timewarp-sped
  clips) and checks blank removal, per-track clip ordering, video/audio
  mirroring, `--begin`/`--end` ranged mode, and the error paths
  (mismatched tracks, no media, missing project file). Pure XML surgery
  (no VAD/ffmpeg, no real video needed), so it's fast.
- `test_kdenlive_groups.py` covers the video/audio link preservation fix
  (`groups.py`): dangling-link pruning, re-linking co-located clips,
  ambiguous-position safety, and full end-to-end runs of both
  `kdenlive_concat.py` and `kdenlive_speech_split.py`. Only its one
  `kdenlive_speech_split.py` end-to-end test needs the real video/VAD
  dependencies (skipped on its own if unavailable) — the rest are pure
  XML surgery.
- `test_kdenlive_av_relink.py` covers `kdenlive_av_relink.py`: linking
  unlinked co-located pairs, leaving already-grouped/ambiguous/
  deliberately-mismatched clips alone, `--begin`/`--end` scoping, error
  paths, and full CLI subprocess invocations. Pure XML surgery, no real
  video needed.

Only `test_kdenlive_speech_split.py` and one test in
`test_kdenlive_groups.py` need `test/testvideo_540p60.mp4` (real VAD
decoding can't be faked without mocking away the exact logic under
test); every other test uses a synthetic placeholder resource/fps
instead and runs fine even without that file present.

Any files either suite generates (baked clips, `*_speech_only.kdenlive`/
`*_concat.kdenlive`/`*_relinked.kdenlive` outputs) are created in
temporary directories or removed after each test, so nothing is left
behind in `test/`.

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
