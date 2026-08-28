# Learning KdenliveTools (and a bit of Python along the way)

This guide is for readers who know how to program but **don't know
Python** and want to understand how this project is actually built —
not just how to run it (see [README.md](README.md) for that). It walks
through the codebase file by file, in the order that makes the most
sense to learn it, introducing each Python language feature at the
point where the code actually uses it.

## Table of contents

1. [The big picture](#1-the-big-picture)
2. [The simplest entry point: `kdenlive_concat.py`](#2-the-simplest-entry-point-kdenlive_concatpy)
3. [Argument parsing: `concat_cli.py`](#3-argument-parsing-concat_clipy)
4. [The data model: `.kdenlive` is MLT XML (`kdenlive_project.py`)](#4-the-data-model-kdenlive-is-mlt-xml-kdenlive_projectpy)
5. [The core engine: `timeline.py`](#5-the-core-engine-timelinepy)
6. [Orchestration: `concat.py`](#6-orchestration-concatpy)
7. [Keeping video/audio links in sync: `groups.py`](#7-keeping-videoaudio-links-in-sync-groupspy)
8. [The full speech-split engine: `pipeline.py` + `cli.py`](#8-the-full-speech-split-engine-pipelinepy--clipy)
9. [Composing another tool: `kdenlive_av_relink.py` / `relink.py`](#9-composing-another-tool-kdenlive_av_relinkpy--relinkpy)
10. [The test suite](#10-the-test-suite)
11. [Glossary of Python concepts introduced here](#11-glossary-of-python-concepts-introduced-here)

---

## 1. The big picture

This repo is a toolbox of **standalone scripts** that edit
`.kdenlive` project files (Kdenlive being a video editor; its project
file format is plain text/XML under the hood).

```
kdenlive_concat.py       ┐
kdenlive_speech_split.py ├─ "entry points" — files you run directly
kdenlive_av_relink.py    ┘
kdenlivetools/           ─ shared code, imported by all of the above (a "package")
```

**Modules & packages:** any `.py` file is a *module*. A folder
containing an `__init__.py` file (even an empty one) is a *package* —
Python lets you `import` code from it. So `kdenlivetools/` is one big
toolbox of modules; the root scripts are thin wrappers that just call
into it. This matters for how you should read the codebase: the root
scripts tell you *what* each tool does at a glance, while all the real
logic — and all the interesting reuse between tools — lives in the
package.

## 2. The simplest entry point: `kdenlive_concat.py`

It's a tiny wrapper:

```python
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kdenlivetools.concat_cli import main  # noqa: E402

if __name__ == "__main__":
    main()
```

- `sys.path.insert(...)` — tells Python "also look for packages in this
  script's own folder", so it works no matter what directory you run it
  from.
- `from kdenlivetools.concat_cli import main` — reach into the package,
  grab one function called `main`.
- `if __name__ == "__main__":` — a Python idiom meaning "only run this
  if the file was executed directly, not imported by something else."
  `main()` is what actually starts the program.

All root scripts follow this exact same shape, just pointing at a
different `<tool>_cli.py`.

## 3. Argument parsing: `concat_cli.py`

**`argparse`** is the standard library's tool for turning command-line
words into a structured object:

```python
parser = argparse.ArgumentParser(description=_DESCRIPTION)
parser.add_argument("project", help="Path to the .kdenlive project file")
parser.add_argument("--begin", metavar="HH:MM:SS:FF", default=None, help="...")
```

- `parser.add_argument("project", ...)` (no `--`) declares a
  **positional**, required argument.
- `parser.add_argument("--begin", ...)` declares an **optional flag**;
  after parsing, `args.begin` holds whatever the user typed, or
  `None` if omitted.

`main()` in this file is dead simple: parse args → call `run(project,
begin, end)` (the actual work, lives in `concat.py`) → call
`save_interactively(tree, ...)` to write the result. Keep CLI parsing
"dumb" and separate from logic — that's the pattern every entry point
follows.

**Never overwriting your original file:** `save_interactively()` (in
`pipeline.py`, shared by every tool) always prompts for an output
path, defaulting to `<project>_concat.kdenlive` etc. — never the
original filename.

## 4. The data model: `.kdenlive` is MLT XML (`kdenlive_project.py`)

A `.kdenlive` file is actually an **MLT** (the multimedia framework
Kdenlive is built on) XML document. Simplified example:

```xml
<mlt>
  <profile frame_rate_num="30000" frame_rate_den="1001"/>   <!-- fps as a fraction -->

  <chain id="prod0">                          <!-- one media source (a video/audio file) -->
    <property name="resource">clip.mp4</property>
  </chain>

  <playlist id="video0">                      <!-- one TRACK's clip list, in time order -->
    <entry producer="prod0" in="00:00:00.000" out="00:00:05.000"/>  <!-- a clip -->
    <blank length="00:00:02.000"/>                                  <!-- a GAP -->
    <entry producer="prod0" in="00:00:07.000" out="00:00:10.000"/>
  </playlist>
  <playlist id="audio0">...</playlist>        <!-- matching audio track -->

  <tractor id="tractor0" out="00:00:15.000">  <!-- the timeline/sequence itself -->
    <track producer="video0" hide="audio"/>   <!-- "hide=audio" = this is a video-only track -->
    <track producer="audio0" hide="video"/>
  </tractor>
</mlt>
```

Key facts:

- Video and audio for one clip live in **separate parallel tracks**
  (`hide="audio"` vs `hide="video"`), kept in sync only *by convention*
  (same in/out points, same position) — never structurally linked,
  except via the "groups" JSON blob covered in section 7.
- Gaps are explicit `<blank>` elements, not implicit.

`kdenlive_project.py` is small utility functions over this tree:

- `get_project_fps` — reads the fraction. **`fractions.Fraction`**
  keeps `30000/1001` exact instead of a lossy float (`Fraction(30000,
  1001)` ≈ 29.97 fps), which matters since timecode math must be
  frame-accurate.
- `measure_playlist_frames` — walks one playlist's children (iterating
  an `Element` iterates its direct children) and sums up total frame
  length.
- `patch_durations`/`apply_duration_patch` — after clips are removed,
  the timeline is shorter than before; this finds every place the OLD
  total-length string appears (`tractor@out`, `track@out`,
  `kdenlive:duration` property) and rewrites it to the new value.
- `register_new_bin_clip` — mints a new "bin clip" (Kdenlive's
  project-media-pool entry) so a newly created file/producer shows up
  properly in Kdenlive, not as an orphan.

## 5. The core engine: `timeline.py`

This is the biggest and most important module. It
generalizes "a project can have several video/audio tracks, each with
several clips and blanks" down to one ordered, gap-free clip list per
side (video/audio).

**`@dataclass`** — a decorator that auto-generates `__init__`,
`__repr__`, `__eq__` from just a field list:

```python
@dataclass
class ClipRef:
    chain_id: str            # producer id to reuse when rebuilding entries
    resource: str             # absolute path to the source media file
    in_frames: int             # first frame used (inclusive)
    out_frames: int             # last frame used (inclusive)
    template_entry: ET.Element   # original <entry>, for copying its child properties
    source_playlist: ET.Element  # the <playlist> (track) this clip originally came from
    speed: float = 1.0             # default value
```
No manual `__init__` boilerplate needed. `ClipRef` = "one clip
occurrence on the timeline." `FinalEntry` is the same shape, used for
the *output* side after cutting.

**The algorithm, in order:**

1. **`_collect_side_playlists(root, hide_value)`** — finds every
   `<track hide="audio">` (→ *video* tracks, since hiding audio means
   only picture plays) or `hide="video"` (→ *audio* tracks).
2. **`_producer_media_info`** — resolves a producer id to its real file
   path + playback speed. Handles Kdenlive's "Change Speed" wrapping
   (`mlt_service="timewarp"`, `resource="1.5:/path/clip.mp4"`, speed
   baked into the string) via a compiled **regex**:
   `_TIMEWARP_RESOURCE_RE = re.compile(r"^(-?\d+(?:\.\d+)?):(.+)$")`.
3. **`flatten_tracks`** — collects all video refs and all audio refs
   using a **nested list comprehension**
   (`[x for a in b for x in a]` flattens "all entries across all
   playlists" in one line), then **`validate_matched_refs`** enforces
   video/audio pair up 1:1 with equal duration and speed — raising
   `RuntimeError` (an explicit, loud error) rather than guessing.
4. **`map_segments_to_refs`** — converts "keep 12.3s–15.1s" (real
   seconds over the whole concatenated audio) back into real per-clip
   frame ranges, using **`bisect.bisect_right`** (binary search into a
   sorted offset list) to find which clip a segment starts in.
5. **`write_track_entries`** — clears every playlist, then rewrites cut
   clips back onto their *original* track:
   ```python
   for child in list(playlist):
       playlist.remove(child)
   ```
   **Important Python gotcha:** you can't safely mutate a
   list/collection while iterating it directly — items get skipped.
   `list(playlist)` makes a snapshot copy first, so removing from
   `playlist` while iterating the copy is safe. This pattern shows up
   several times in this codebase whenever a playlist is rebuilt.
6. **`split_playlist_by_range`/`_clone_entry_range`** — implements
   `--begin`/`--end` clip-splitting: a clip straddling a range boundary
   is physically split into up to 3 pieces via `copy.deepcopy()`
   clones (never sharing one `Element` as a child of two parents — not
   supported by ElementTree).

## 6. Orchestration: `concat.py`

`run()` is the top-level entry: parse the file, get fps, then branch
into one of two paths depending on whether `--begin`/`--end` were
given.

**Mode 1 — `_run_full()` (default, whole project):** reuses
`flatten_tracks()`, then does a trivial 1:1 conversion of every
`ClipRef` into a `FinalEntry` using a **list comprehension**:
```python
video_final = [
    FinalEntry(r.chain_id, r.in_frames, r.out_frames, r.template_entry, r.source_playlist, r.speed)
    for r in flat.video_refs
]
```
`[expr for x in iterable]` builds a new list in one line — equivalent
to a `for` loop that appends each time, just terser.

**Mode 2 — `_run_ranged()`:** does **NOT** call `flatten_tracks()` at
all — a deliberately different strategy. Since `kdenlive_concat.py`
only ever removes blanks (never touches clip content), each track can
be edited **independently**, in its own original position space, via
`_remove_blanks_in_range()` — no cross-referencing video against
audio, no splitting needed.

This is a good lesson in itself: two features that sound similar
("ranged editing") can warrant genuinely different implementations
when their underlying invariants differ — `kdenlive_speech_split.py`'s
ranged mode *must* split clips (frames get physically cut), so it
reuses the heavier `timeline.py` machinery; `concat.py`'s ranged mode
only ever trims `<blank>` elements, so a simpler, independent-per-track
loop suffices.

## 7. Keeping video/audio links in sync: `groups.py`

Kdenlive lets you visually "link" a clip's video and audio pieces (the
chain icon in the timeline). It stores that link as a JSON blob keyed
by **bare `"track:position"` coordinates**, not by clip identity — so
any tool that shifts clips around (removing blanks, cutting for
speech) silently invalidates every affected link unless it's patched
up afterward. `groups.py` fixes this.

New Python concepts here:

- **Generator functions (`yield`)** —
  `_sequence_track_playlists` uses `yield` instead of `return`: each
  call produces a lazy sequence of `(position, playlist)` pairs one at
  a time, rather than building a whole list upfront:
  ```python
  for track in tractor.findall("track"):
      ...
      yield position, playlist
  ```
  Callers just do `for pos, pl in _sequence_track_playlists(...)`.
- **Set/dict comprehensions** — `{el.get("id") for el in ... if ...}`
  builds a *set* (unique, unordered values) in one line.
- **The `json` module** — `json.loads`/`json.dumps` convert between
  the JSON text stored in the XML property and native Python
  `list`/`dict` structures, so the group tree can be manipulated as
  plain nested dicts/lists.
- **The walrus operator `:=`** (Python 3.8+):
  ```python
  kids = [kept for child in node.get("children", []) if (kept := prune(child)) is not None]
  ```
  This assigns `prune(child)`'s result to `kept` *and* tests it in the
  same expression, avoiding calling `prune(child)` twice.
- **Recursion + closures** — `prune()` and `walk()` are functions
  *defined inside* another function, calling themselves, to walk the
  arbitrarily-nested group tree (a group can contain sub-groups) —
  idiomatic Python for tree recursion where the helper is only ever
  needed locally.

**The two-step fix (`finalize_av_links`):** (1)
`prune_dangling_groups` — drop any group leaf whose `(track,
position)` no longer matches a real clip; (2)
`relink_colocated_av_clips` — re-link any video/audio pair now sharing
a start position, but only if the match is unambiguous and neither
clip is already grouped.

## 8. The full speech-split engine: `pipeline.py` + `cli.py`

This is the "everything" pipeline — every step is visible right in
`run()`:

**0. Flatten** — same `flatten_tracks()` from section 5, plus a
real-world safety check: it verifies every clip's source media file
actually exists on disk before doing anything.

**`--begin`/`--end` (ranged mode)** — `split_playlist_by_range()`
splits each playlist into `before`/`in_range`/`after`; only `in_range`
pieces get turned into fresh `ClipRef`s. An empty result is a
**graceful no-op**, not an error — it still writes back the untouched
before/after content.

**2-3. Extract audio + run VAD** — every clip's real (speed-corrected)
audio window is extracted via `ffmpeg` and concatenated into one
waveform, fed once to Silero VAD (`vad.py`, an ONNX neural network).

**4. Map segments → cuts** — `map_segments_to_refs()` from section 5.

**5. `--contiguous` / `--speed`** — `--contiguous` re-encodes
everything into one file via `ffmpeg` (`render.py`); `--speed` instead
does a **non-destructive** XML-only change using MLT's native
`timewarp` producer (`speed.py`) — exactly what Kdenlive's own "Change
Speed" dialog produces, so it's fully editable later in the GUI. There
is an explicit guard refusing to compose a *new* `--speed` on top of an
*already* speed-changed clip, aborting with an explanation rather than
silently producing a wrong result.

**6. Write-back** — same `write_track_entries`/
`write_track_entries_ranged` from section 5, then `finalize_av_links` +
`apply_duration_patch`.

**`cli.py`, new concept — `argparse.BooleanOptionalAction`:**
```python
parser.add_argument(
    "--compensate-pitch", action=argparse.BooleanOptionalAction, default=True, ...
)
```
Auto-generates both `--compensate-pitch` and `--no-compensate-pitch`
from one call (Python 3.9+ feature) — cleaner than manually adding two
flags.

## 9. Composing another tool: `kdenlive_av_relink.py` / `relink.py`

This tool needs almost no new explanation, because it's built entirely
from pieces you already know:

```
kdenlive_av_relink.py → relink_cli.py (argparse, identical shape to concat_cli.py)
                       → relink.py:run() → groups.py's relink_colocated_av_clips() (section 7)
```

`relink.py`'s `run()` is short: parse file → get fps →
`parse_range()` → call the *exact same* `relink_colocated_av_clips()`
function that `concat.py`/`pipeline.py` call at the end of their own
edits. The only difference: this tool calls it **standalone**, as a
repair pass over a project that lost links some other way (manual
editing, or an older version of these scripts). It's "purely
additive" — never moves/cuts/removes a clip, only ever *adds* a
missing link.

This is a good example of "extend the shared core, don't duplicate":
adding this whole extra tool required **zero** new core logic — just
wiring existing pieces together differently.

## 10. The test suite

The test suite is run via `python3 -m unittest discover -s test -v`
(stdlib `unittest`, no `pytest`). Structure:

- **`helpers.py`** — builds *synthetic* `.kdenlive` projects as plain
  Python data, e.g. `build_multi_track_project(path, layout)` where
  `layout` is just a list like
  `[("clip", 0, 99), ("blank", 20), ("clip", 120, 199)]` per track —
  far easier to read/write than hand-authoring XML for every test
  case.
- One test file per tool (`test_kdenlive_concat.py`,
  `test_kdenlive_av_relink.py`, `test_kdenlive_groups.py`,
  `test_kdenlive_speech_split.py`).
- **`unittest.TestCase`** — each test is a method starting with
  `test_` inside a class inheriting `TestCase`; `setUp`/`tearDown` run
  automatically before/after *each* test method (here: create/clean up
  a throwaway temp directory). Assertions use `self.assertEqual(...)`,
  etc.
- Tests call the pipeline functions **directly** (`concat_run(...)`)
  for speed, plus a few "end-to-end" tests that invoke the CLI script
  as a real subprocess, to verify the command-line behaves correctly
  too.
- Only `test_kdenlive_speech_split.py` (+ one `groups` test) run the
  *real* ffmpeg/VAD pipeline against a real short test video;
  everything else is pure XML assertions, so it runs fast with no
  external dependencies.

## 11. Glossary of Python concepts introduced here

A quick index of every language feature covered above, in case you
want to jump straight to a specific one:

| Concept | What it means | Where introduced |
|---|---|---|
| Modules & packages | A `.py` file is a module; a folder with `__init__.py` is a package you can `import` from | §1 |
| `if __name__ == "__main__":` | "Only run this block if the file was executed directly" | §2 |
| `argparse` | Standard-library command-line argument parser | §3 |
| `argparse.BooleanOptionalAction` | Auto-generates a `--flag`/`--no-flag` pair | §8 |
| `fractions.Fraction` | Exact rational-number arithmetic (avoids float rounding) | §4 |
| `@dataclass` | Auto-generates `__init__`/`__repr__`/`__eq__` from a field list | §5 |
| Regular expressions (`re`) | Pattern matching on strings | §5 |
| List/set/dict comprehensions | `[expr for x in y]` / `{expr for x in y}` — build a collection in one line | §5, §6, §7 |
| `bisect` module | Binary search into a sorted list | §5 |
| Mutate-while-iterating gotcha | Snapshot a collection with `list(x)` before removing items from `x` during iteration | §5 |
| Generator functions (`yield`) | A function that lazily produces a sequence of values, one at a time | §7 |
| `json` module | Convert between JSON text and Python `list`/`dict` | §7 |
| Walrus operator (`:=`) | Assign and use a value in the same expression | §7 |
| Recursion + closures | A function defined inside another, calling itself, to walk a tree structure | §7 |
| `unittest.TestCase` | Standard-library test-case base class; `test_*` methods, `setUp`/`tearDown` | §10 |

---

For installation, command-line usage, and per-tool options, see
[README.md](README.md).
