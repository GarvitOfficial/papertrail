# The film

The paper as a seven-minute film, rendered from the analysis rather than drawn by hand. Every
number on screen is read out of `results_final.json` or `pattern.json` at render time, so
rerunning the analysis and rerendering moves the film with it. Nothing is typed into a scene.

## What is in this folder

- `film.py` — the renderer: nineteen scenes, the motion kit, the camera, and the driver.
- `stats.py` — reads the two json files and exposes one dict `S` in the shape the scenes want.
- `results_final.json` — the analysis output (corpus, models, decomposition, leakage, within-event detail).
- `pattern.json` — the within-event pattern block: eight ranked measures, winner against the rest,
  with each measure's size and the share of events it held in.
- `narration6.py` — the narration for all nineteen scenes, generated from the same numbers.
- `narration_all.txt` — the same narration as plain text, one scene per block.
- `music.py` — the score. Synthesised here, so it carries no third-party rights.
- `join2.py` — the cut: hard cuts between sections, short crossfades inside the pattern, then the
  score under the voice with a sidechain duck.
- `check_values.py` — renders each pattern scene's final frame and reads back every string it
  draws, then compares it with `pattern.json`. Run it after any change to the pattern.
- `pilot.json` — kept because `stats.py` loads it; nothing on screen draws from it.

## What it needs

Python 3 with `numpy`, `pandas` and `matplotlib`, and `ffmpeg`/`ffprobe` on the PATH. The fonts
are DejaVu Serif and DejaVu Sans, which ship with matplotlib.

## How to run it end to end

1. Put the narration clips in `audio/`, one wav per scene, named by scene:

   `open corpus ladder tags story team video images repo quant live model worth leak actions ceiling close`
   plus `decomp.wav` and `inside.wav`.

   `film.py` maps each scene name to its clip in the `CLIPS` dict, so a scene can be reordered or
   rewritten without renaming a recording.

2. `python3 film.py audio` — pads each clip to its scene length, writes `seg/aNN.wav` and
   `seg/manifest.json`. The manifest is the cut's timeline; every later step reads it.

3. `python3 film.py video 1 19` — renders the segments into `seg/seg-NN.mp4`. Ranges work, so
   `python3 film.py video 4 12` re-renders only the pattern. About 20 minutes for the whole film.

4. `python3 music.py` — writes `seg/music.wav`, with section gains read from the manifest.

5. `python3 join2.py` — builds `film.mp4`. It runs in three steps if you want them separately:
   `join2.py v` (video runs and crossfades), `join2.py a` (audio runs), `join2.py mux` (concat
   and mix with the score). `FADE_AFTER` in that file decides which cuts dissolve and which cut hard.

6. `python3 check_values.py` — prints OK or MISS per pattern scene and exits with the count of bad ones.

## Checking a single frame

    python3 film.py still 7 12.0 26.4     # scene number, seconds into the scene, scene length

writes `film-NN.png` for inspection.

## Rules the renderer keeps

- No institution, society, department, fest or author line appears anywhere, on screen or in narration.
- The corpus is described as a published, openly licensed collection relabelled by us. Nothing was
  scraped from a competition site.
- A model that looks near-perfect is reported as leakage, not as a result, and the columns behind it
  are named and excluded.
- If a scene's numbers are missing from the analysis, the scene is dropped rather than drawn empty
  (`SCENE_NEEDS` and `have()` in `film.py`).
