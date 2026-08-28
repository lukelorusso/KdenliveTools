# 🎬 KdenliveTools

Small command-line helpers that edit your [Kdenlive](https://kdenlive.org/)
video projects for you, so you don't have to do the boring, repetitive
editing by hand. They all share one common toolbox (`kdenlivetools/`),
so the tricky timeline logic is written once and reused everywhere —
not copy-pasted for every tool.

- 🗣️ **`kdenlive_speech_split.py`** — automatically cuts out silence,
  keeping only the parts where someone is actually talking.
- 🧵 **`kdenlive_concat.py`** — snaps every clip back-to-back on every
  track, so your timeline is never empty.
- 🔗 **`kdenlive_av_relink.py`** — re-links video/audio clips that lost
  their "chain icon" link.

**Every tool here:**

- 🛡️ **Never touches your original file.** It always asks where to save
  the result, suggesting a new filename (like `project_speech_only.kdenlive`)
  next to your original.
- ✂️ Supports the same `--begin`/`--end` flags, so you can edit just
  *part* of a long timeline instead of the whole thing (see below).
- 🧩 Is a thin command-line wrapper over the shared `kdenlivetools/`
  package. Curious how it's all built? Check out **[LEARN.md](LEARN.md)**.


## 📦 Requirements & install

- 🎞️ `ffmpeg` / `ffprobe` in your `PATH` — needed by
  `kdenlive_speech_split.py` only (audio extraction, `--contiguous`
  baking). `kdenlive_concat.py` and `kdenlive_av_relink.py` don't touch
  media at all — pure XML surgery, no extra tools needed.
- 🐍 Python 3.9+
- 📚 Python packages (only needed for `kdenlive_speech_split.py`):
  `numpy`, `onnxruntime`, `silero-vad` (pinned to `6.2.1` — the exact
  version this script was built and tested against).

Install everything with:

```bash
# CPU-only torch/torchaudio first (~200MB), so the next command doesn't
# pull the much larger default CUDA build (~4GB) - see below.
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install numpy onnxruntime silero-vad==6.2.1
```

Don't worry if you forget something: `kdenlive_speech_split.py` checks
all of the above on startup and prints a clear warning (not a crash)
pointing back here. `kdenlive_concat.py` has nothing to check at all.

### 🤔 Why does kdenlive_speech_split.py need torch?

Good question! Its own VAD code only uses `onnxruntime` + `numpy` — it
never imports `torch` directly. But the `silero-vad` pip package (which
we only use to locate its bundled `silero_vad.onnx` model file)
unconditionally depends on `torch`/`torchaudio`, even though we don't
need them. Installing the CPU-only build first (as shown above) keeps
this to ~200MB instead of the ~4GB default CUDA build.

## ✂️ Editing just part of the timeline (`--begin` / `--end`)

Every tool here accepts the same pair of optional flags, using the same
`HH:MM:SS:FF` timecode format Kdenlive's own playhead/timeline ruler
shows (e.g. `00:19:58:08`):

```bash
python3 kdenlive_speech_split.py project.kdenlive --begin 00:19:58:08
python3 kdenlive_concat.py       project.kdenlive --begin 00:19:58:08 --end 00:24:10:00
python3 kdenlive_av_relink.py    project.kdenlive --begin 00:19:58:08 --end 00:24:10:00
```

The idea is the same everywhere: only touch clips inside
`[--begin, --end]` (both inclusive); leave everything outside that
window alone. 🙅

- Skip `--begin` to mean "from the very start"; skip `--end` to mean
  "through the end". An `--end` beyond the timeline's actual length
  behaves exactly like skipping it.
- Content entirely **before** `--begin` is left byte-for-byte
  untouched, at its original spot.
- Content entirely **after** `--end` keeps its content, but slides
  earlier by however much blank/silence space got removed inside the
  range — so nothing after the range is ever left with a random gap
  where the range used to be. (`kdenlive_av_relink.py` never removes
  anything, so this doesn't apply to it.)
- No clip at all in your range? No problem — that's a no-op, not an
  error.

**What counts as "the edit" differs per tool**, since they each do a
genuinely different thing:

- 🧵 `kdenlive_concat.py`'s only "edit" is removing blank gaps — clips
  themselves are never touched (see its own section for a worked
  example).
- 🗣️ `kdenlive_speech_split.py`'s "edit" is the *whole* per-clip
  pipeline — VAD/cutting **and** `--speed`/`--contiguous`/
  `--compensate-pitch`, all scoped to just the in-range clips. A clip
  straddling `--begin`/`--end` (e.g. one long, never-cut recording) is
  physically **split at the boundary**: the outside part(s) stay
  byte-for-byte identical, and only the inside part goes through VAD.
- 🔗 `kdenlive_av_relink.py`'s "edit" is only adding a missing link — it
  never removes, moves, or re-encodes anything, so ranged mode just
  limits which clip pairs it's allowed to link.

Curious how this is implemented under the hood, once, for every
tool? See **[LEARN.md](LEARN.md)**.

## 🔗 Keeping video & audio linked

Kdenlive lets you "link" a clip's video and audio pieces together (the
little chain icon shown between them on the timeline), so that moving
or trimming one also moves or trims the other. Internally, Kdenlive
stores that link as a plain "track + position" reference — not
anything tied to the clip itself — so any tool that moves clips around
(removing blank gaps, cutting for speech) can silently break the link
for every clip that ends up at a different position. Without a fix, a
clip could reopen in Kdenlive with its video/audio link gone, with no
warning at all. 😬

`kdenlive_speech_split.py` and `kdenlive_concat.py` both guard against
this automatically: after every run, they

1. drop any pre-existing link that no longer points at a real clip
   (its position moved, or that clip no longer exists), then
2. re-link any video/audio clip pair that ends up starting at the same
   timeline position, as long as neither clip is already part of some
   other group and the match is unambiguous (exactly one video clip and
   one audio clip share that position — a position with more than one
   candidate on either side is left alone rather than guessed at).

See [LEARN.md](LEARN.md) for how this is implemented.

If a project already has unlinked video/audio clips — for example from
manual editing in Kdenlive, or from a project edited by an older
version of these tools, before this fix existed — running
`kdenlive_av_relink.py` (below) will find and re-link them, without
touching anything else in the project.

## 🗣️ kdenlive_speech_split.py — cut out the silence

Splits your Kdenlive project's clip into many small ones, keeping only
the bits where someone is talking, snapped back-to-back on the
timeline (silence removed, ripple-style). 🎙️➡️✂️

It uses [Silero VAD](https://github.com/snakers4/silero-vad) (a small
neural voice-activity-detection model) to tell speech apart from
background noise (wind, engine, music...) — much more reliable than
simple volume/silence detection for noisy outdoor footage. The model
runs through a small torch-free reimplementation using `onnxruntime`
directly (see "Why does this need torch?" above).

### 🔍 What it does

1. Reads your `.kdenlive` project. If the timeline has multiple
   video/audio tracks, they're first flattened into one video track +
   one audio track, in order — same as merging tracks in Kdenlive
   yourself. With `--begin`/`--end`, only the clips in that range get
   processed below; everything else is set aside untouched (see above).
2. Extracts the audio for every clip with `ffmpeg` — fast, no video
   decoding involved.
3. Runs Silero VAD once over all of it to find the "talking" bits.
4. Rewrites the timeline so only the talking parts remain, back-to-back
   with **zero silence left**, and fixes up the project's total length.
5. Optionally speeds the kept parts up/down (`--speed`) and/or bakes
   them into one file (`--contiguous`) — see below.
6. Asks you where to save — **your original project is always safe**.

### 🚀 Usage

```bash
python3 kdenlive_speech_split.py /path/to/project.kdenlive

# Only cut/speed/bake clips between two points on the timeline (see above);
# clips outside stay untouched.
python3 kdenlive_speech_split.py project.kdenlive --begin 00:19:58:08 --end 00:24:10:00
```

You'll see progress as it runs, a summary of how much audio was
detected as speech, and finally a prompt for where to save the new
project (defaults to `<project>_speech_only.kdenlive` next to the
original).

### 🎚️ Tuning options

| Flag | Default | Meaning |
|---|---|---|
| `--threshold` | `0.5` | Speech probability above which a chunk counts as speech (0-1). Lower = more sensitive (more gets kept). |
| `--min-speech-ms` | `400` | Speech segments shorter than this are discarded (likely noise blips). |
| `--min-silence-ms` | `700` | Minimum silence duration before a cut is made. Lower = more, shorter cuts. |
| `--pad-ms` | `200` | Padding added before/after each kept segment, so words aren't clipped. |
| `--begin` / `--end` | none (whole timeline) | Restrict VAD/`--speed`/`--contiguous` to clips overlapping this range — see above. |

Example, more aggressive cutting:

```bash
python3 kdenlive_speech_split.py --min-silence-ms 400 --pad-ms 150 project.kdenlive
```

### ⏩ Speed, pitch and contiguous output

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

### ⚠️ Limitations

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
  project or the source media. 🧐

## 🧵 kdenlive_concat.py — squash the gaps

Snaps every clip on every track back-to-back (blanks removed), keeping
clips in their original order and on their original track. Its one and
only goal: a **timeline that's never empty**. No speech detection, no
re-encoding, no `ffmpeg`/VAD dependencies — just XML surgery, reusing
the same track-flattening and write-back logic as
`kdenlive_speech_split.py`'s step 0/step 6.

### 🚀 Usage

```bash
python3 kdenlive_concat.py /path/to/project.kdenlive

# Only remove blank space between two points on the timeline (see
# above); clips are never touched either way.
python3 kdenlive_concat.py project.kdenlive --begin 00:19:58:08
python3 kdenlive_concat.py project.kdenlive --begin 00:19:58:08 --end 00:24:10:00
python3 kdenlive_concat.py project.kdenlive --end 00:24:10:00
```

It prints the number of flattened clips (or, in ranged mode, how many
blank frames were removed), then asks where to save the new project
(defaults to `<project>_concat.kdenlive` next to the original — your
original file is never touched).

### 🎯 --begin / --end for this tool, specifically

This tool's only "edit" is removing blank gaps (clips are never
trimmed, split, or reordered), so ranged mode here is simpler than in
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

### ⚠️ Limitations

- Same track-sync requirement as `kdenlive_speech_split.py`: video and
  audio tracks must be cut identically once flattened — this only
  applies to the **default** (unbounded) mode; `--begin`/`--end` mode
  processes every track independently and has no such requirement.
- Since blanks are removed and clips are pulled together, deliberate
  gaps you placed on the timeline (e.g. for pacing) are lost — only use
  this when the goal really is "no empty timeline at all" (or scope it
  down with `--begin`/`--end`).

## 🔗 kdenlive_av_relink.py — fix broken AV links

Scans a project for video and audio clips that sit at the exact same
position on the timeline but aren't linked together (see above for
what that link is and how a project can end up with it missing), and
re-establishes that link where it finds a clear match. It's **purely
additive**: it never moves, cuts, re-encodes, or removes any clip, and
it never touches or overrides a clip that's already part of some group
(even a manual/non-standard one). 🛡️

### 🚀 Usage

```bash
python3 kdenlive_av_relink.py /path/to/project.kdenlive

# Only look for unlinked pairs starting within a timeline window (see
# above) - handy on a large project where you only noticed broken
# links in one area.
python3 kdenlive_av_relink.py project.kdenlive --begin 00:19:58:08
python3 kdenlive_av_relink.py project.kdenlive --begin 00:19:58:08 --end 00:24:10:00
python3 kdenlive_av_relink.py project.kdenlive --end 00:24:10:00
```

It prints how many pairs it linked (or that none were found), then asks
where to save the new project (defaults to `<project>_relinked.kdenlive`
next to the original — your original file is never touched).

### ⚠️ Limitations

- Only links a video clip and an audio clip that both start at the
  *exact* same frame position. If more than one candidate clip shares
  that position on either side, the match is ambiguous and that
  position is skipped entirely, rather than guessed at.
- Doesn't attempt to detect or fix any other kind of project issue
  (missing media, mismatched durations, etc.) — it only adds links.

## 🗂️ Project structure

`kdenlive_speech_split.py`, `kdenlive_concat.py`, and
`kdenlive_av_relink.py` at the repo root are thin entry points; the
actual implementation lives in the shared `kdenlivetools/` package,
split into small, single-purpose modules. For a full walkthrough of
how the package is organized, how each module works, and the Python
concepts behind them, see **[LEARN.md](LEARN.md)**. 📖

## 🧪 Running the tests

Unit tests for every tool here live in `test/`, alongside a real short
sample clip (`test/testvideo_540p60.mp4`) and shared fixture-building
helpers (`test/helpers.py`) that synthesize throwaway `.kdenlive`
projects. They use only the standard library's `unittest` — no extra
test dependency to install.

```sh
python3 -m unittest discover -s test -v
```

Only `test_kdenlive_speech_split.py` and one test in
`test_kdenlive_groups.py` need `test/testvideo_540p60.mp4` and the real
runtime dependencies (ffmpeg/ffprobe, numpy, onnxruntime, silero-vad —
see Requirements above); every other test is pure XML surgery against
synthetic fixtures and runs fine without either. Any files a test run
generates are created in temporary directories or removed afterward, so
nothing is left behind in `test/`. 🧹

See [LEARN.md](LEARN.md) for what each test file covers and how the
fixture helpers work.

## 🛠️ Managing this repo in VS Code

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

## 📖 Learn more

Curious how this actually works under the hood — the `.kdenlive`/MLT
XML data model, how the shared `kdenlivetools/` package is organized,
and the Python features it uses? Check out **[LEARN.md](LEARN.md)**,
a from-scratch, file-by-file walkthrough. No prior Python knowledge
needed. 🐣
