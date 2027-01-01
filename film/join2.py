"""Cut the scenes together: hard cuts between sections, short crossfades inside the pattern,
then the score under the voice with a duck.

    python3 join2.py
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.join(HERE, "seg")
FADE = 0.35
# A crossfade only where two scenes share a layout: inside the pattern, where the ladder and
# the stage stay put. Everywhere else the camera is already carrying the move, so cut hard.
FADE_AFTER = {4, 5, 11}          # only where the stage has the same shape either side


def runs_of(rows):
    out, cur = [], [rows[0]]
    for prev, nxt in zip(rows, rows[1:]):
        if prev["i"] in FADE_AFTER:
            cur.append(nxt)
        else:
            out.append(cur)
            cur = [nxt]
    out.append(cur)
    return out


def probe(path):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                 "-of", "csv=p=0", path], capture_output=True,
                                text=True).stdout.strip())


def run(items, kind):
    """One run: consecutive scenes, crossfaded when there is more than one."""
    if len(items) == 1:
        src = (os.path.join(SEG, f"seg-{items[0]['i']:02d}.mp4") if kind == "v"
               else os.path.join(SEG, f"a{items[0]['i']:02d}.wav"))
        return src
    if kind == "v":
        ins = []
        for x in items:
            ins += ["-i", os.path.join(SEG, f"seg-{x['i']:02d}.mp4")]
        parts, prev, off = [], "0:v", 0.0
        for k in range(1, len(items)):
            off += items[k - 1]["total"] - FADE
            out = f"v{k}"
            parts.append(f"[{prev}][{k}:v]xfade=transition=fade:duration={FADE}:offset={off:.3f}[{out}]")
            prev = out
        dst = os.path.join(SEG, f"run-{items[0]['i']:02d}.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error"] + ins + [
            "-filter_complex", ";".join(parts), "-map", f"[{prev}]",
            "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-r", "30", "-s", "1920x1080", dst], check=True)
        return dst
    ins = []
    for x in items:
        ins += ["-i", os.path.join(SEG, f"a{x['i']:02d}.wav")]
    parts, prev = [], "0:a"
    for k in range(1, len(items)):
        out = f"a{k}"
        parts.append(f"[{prev}][{k}:a]acrossfade=d={FADE}:c1=tri:c2=tri[{out}]")
        prev = out
    dst = os.path.join(SEG, f"run-{items[0]['i']:02d}.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error"] + ins + [
        "-filter_complex", ";".join(parts), "-map", f"[{prev}]", "-ar", "44100", "-ac", "2",
        dst], check=True)
    return dst


def main():
    man = json.load(open(os.path.join(SEG, "manifest.json")))
    rows = man["scenes"]
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    groups = runs_of(rows)
    def path_of(g, kind):
        stem = (f"run-{g[0]['i']:02d}" if len(g) > 1 else
                (f"seg-{g[0]['i']:02d}" if kind == "v" else f"a{g[0]['i']:02d}"))
        return os.path.join(SEG, stem + (".mp4" if kind == "v" else ".wav"))
    vids = [path_of(g, "v") for g in groups]
    wavs = [path_of(g, "a") for g in groups]
    if what in ("all", "v"):
        for g in groups:
            run(g, "v")
    if what in ("all", "a"):
        for g in groups:
            run(g, "a")
    if what == "v" or what == "a":
        return
    open(os.path.join(SEG, "v.txt"), "w").write("".join(f"file '{os.path.abspath(v)}'\n" for v in vids))
    open(os.path.join(SEG, "a.txt"), "w").write("".join(f"file '{os.path.abspath(w)}'\n" for w in wavs))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", os.path.join(SEG, "v.txt"), "-c", "copy",
                    os.path.join(SEG, "video-only.mp4")], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", os.path.join(SEG, "a.txt"), "-c", "copy",
                    os.path.join(SEG, "narration.wav")], check=True)
    out = os.path.join(HERE, "film.mp4")
    music = os.path.join(SEG, "music.wav")
    have_music = os.path.exists(music)
    if have_music:
        fc = ("[2:a]volume=0.42[m];[m][1:a]sidechaincompress=threshold=0.035:ratio=8:"
              "attack=20:release=420[duck];[1:a][duck]amix=inputs=2:duration=first:"
              "weights=1 1.0:normalize=0[a]")
        cmd = ["ffmpeg", "-y", "-loglevel", "error",
               "-i", os.path.join(SEG, "video-only.mp4"),
               "-i", os.path.join(SEG, "narration.wav"),
               "-i", music,
               "-filter_complex", fc, "-map", "0:v", "-map", "[a]",
               "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
               "-movflags", "+faststart", out]
    else:
        cmd = ["ffmpeg", "-y", "-loglevel", "error",
               "-i", os.path.join(SEG, "video-only.mp4"),
               "-i", os.path.join(SEG, "narration.wav"),
               "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
               "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
    print("wrote", out, f"{probe(out):.1f}s", "with score" if have_music else "no score")


if __name__ == "__main__":
    main()
