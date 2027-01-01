"""Read back every number a pattern scene has on screen in its final frame, and compare it
with pattern.json. Proves the settled values, not the animation on the way there."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import film  # noqa: E402
from stats import S  # noqa: E402

P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pattern.json")))
ROW = {r["key"]: r for r in P["rows"]}
SCENE_KEY = {"tags": "num_tech_tags", "story": "story_len", "team": "team_size",
             "video": "video", "images": "n_img", "repo": "repo_link",
             "quant": "quant_claim", "live": "live_link"}


def texts_at(name, fn, dur):
    fig, ax = film.new_fig()
    fn(fig, ax, max(dur - 0.04, 0), dur)
    out = [t.get_text() for t in ax.texts if t.get_text().strip()]
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out


def want_count(r):
    return [f"{r['w']:,.0f}", f"{r['l']:,.0f}", f"{r['events']*100:.0f}%", f"{r['d']:.2f}"]


def want_flag(r):
    return [f"{r['w']*100:.1f}%", f"{r['l']*100:.1f}%", f"{r['events']*100:.0f}%",
            f"{r['or']:.2f}"]


man = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "seg",
                                  "manifest.json")))
DUR = {r["name"]: r["total"] for r in man["scenes"]}

bad = 0
for name, fn in film.SCENES:
    if name not in SCENE_KEY and name != "model":
        continue
    got = texts_at(name, fn, DUR[name])
    if name == "model":
        r = P["model_named"]
        want = [f"{r['w']*100:.1f}%", f"{r['l']*100:.1f}%", f"{r['within_or']:.2f}"]
    else:
        r = ROW[SCENE_KEY[name]]
        want = want_count(r) if r["kind"] == "count" else want_flag(r)
    blob = " | ".join(got)
    gaps = [w for w in want if w not in blob]
    status = "OK  " if not gaps else "MISS"
    if gaps:
        bad += 1
    print(f"{status} {name:8s} want {want}  missing {gaps}")
    if gaps:
        print("      on screen:", got)
print("\nBAD SCENES:", bad)
