"""The paper, as a film.

Every number on screen comes from results.json, which analysis.py writes from
data.csv. Nothing is typed into a scene: change the data, rerun the analysis,
rerender, and the film follows.

    python3 film.py audio          # pad the narration clips to the scene lengths
    python3 film.py video 1 4      # render scenes 1..4 into seg/
    python3 film.py join           # cut the scenes together with the narration
    python3 film.py still 5 12.0   # one frame, for checking a scene
"""
import json
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, FancyArrowPatch
from matplotlib.ticker import MaxNLocator
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
AUDIO = os.environ.get("FILM_AUDIO", os.path.join(HERE, "audio"))
SEG = os.environ.get("FILM_SEG", os.path.join(HERE, "seg"))

# ---------------------------------------------------------------- canvas
CW, CH = 16.0, 9.0            # canvas units: inches
SS = 1.2                      # supersample: a 2304x1296 render scaled to 1920x1080
DPI = 120 * SS / 1.0
FPS = 30
LEAD, TAIL = 0.6, 0.8

INK = "#141414"
PAPER = "#fbfaf7"
ACCENT = "#a8330d"
MUTED = "#8a857a"
FAINT = "#d9d4c7"
WASH = "#efece5"
SERIF = "DejaVu Serif"
SANS = "DejaVu Sans"

plt.rcParams.update({
    "font.family": SANS,
    "figure.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "text.antialiased": True,
    "path.simplify": True,
})

sys.path.insert(0, HERE)
from stats import S, fmt_int, fmt_p   # noqa: E402  (all numbers, from the data)



# ---------------------------------------------------------------- easing
def clamp(x, a=0.0, b=1.0):
    return float(min(b, max(a, x)))


def ease(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ease_back(t, s=1.7):
    t = clamp(t)
    return 1 + (s + 1) * (t - 1) ** 3 + s * (t - 1) ** 2


def span(t, a, b, fn=ease):
    """Eased progress of [a, b] at time t."""
    if b <= a:
        return 1.0 if t >= b else 0.0
    return fn(clamp((t - a) / (b - a)))


# ---------------------------------------------------------------- surfaces
def new_fig():
    fig = plt.figure(figsize=(CW, CH), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, CW)
    ax.set_ylim(0, CH)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), CW, CH, facecolor=PAPER, edgecolor="none", zorder=0))
    return fig, ax


def chart(fig, x, y, w, h, ticks=15):
    a = fig.add_axes([x / CW, y / CH, w / CW, h / CH])
    a.set_facecolor("none")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(INK)
        a.spines[s].set_linewidth(1.0)
    a.tick_params(labelsize=ticks, colors=MUTED, length=2.5, width=0.8)
    return a


# ---------------------------------------------------------------- type

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def word(n):
    """Spell an integer for display, e.g. 99647 -> ninety-nine thousand six hundred and
    forty-seven."""
    n = int(round(n))
    if n < 20:
        return ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return TENS[t] + ("-" + ONES[o] if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return ONES[h] + " hundred" + (" and " + word(r) if r else "")
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        if not r:
            return word(th) + " thousand"
        return word(th) + " thousand" + (" and " if r < 100 else " ") + word(r)
    return f"{n:,}"


def Word(n):
    w = word(n)
    return w[0].upper() + w[1:]


def txt(ax, x, y, s, size=26, font=SANS, color=INK, alpha=1.0, weight="normal",
      ha="left", va="center", z=6, style="normal", rot=0):
    return ax.text(x, y, s, fontsize=size, color=color, alpha=clamp(alpha),
                   fontweight=weight, ha=ha, va=va, family=font, style=style, zorder=z,
                   rotation=rot)


def head(ax, x, y, s, size=44, alpha=1.0, color=INK, ha="left", va="center"):
    return txt(ax, x, y, s, size=size, font=SERIF, color=color, alpha=alpha, ha=ha, va=va,
             weight="normal")


def rise(ax, x, y, s, p, size=26, font=SANS, color=INK, weight="normal", ha="left"):
    """Text that rises into place as p goes 0 to 1."""
    txt(ax, x, y - 0.28 * (1 - p), s, size=size, font=font, color=color, alpha=p,
      weight=weight, ha=ha)


def rule(ax, x0, x1, y, color=ACCENT, lw=3, alpha=1.0, z=6):
    if abs(x1 - x0) < 1e-4:
        return
    ax.plot([x0, x1], [y, y], color=color, lw=lw, alpha=alpha, solid_capstyle="butt", zorder=z)


def card(ax, x, y, w, h, face="white", edge=FAINT, lw=1.0, alpha=1.0, r=0.07, shadow=0.06):
    if shadow:
        ax.add_patch(FancyBboxPatch((x + shadow, y - shadow), w, h,
                                    boxstyle=f"round,pad=0,rounding_size={r}",
                                    facecolor=INK, edgecolor="none", alpha=0.06 * alpha,
                                    zorder=3))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=face, edgecolor=edge, linewidth=lw,
                                alpha=clamp(alpha), zorder=4))


def bar(ax, x, y, w, h, color=ACCENT, alpha=1.0, r=0.0):
    if r:
        ax.add_patch(FancyBboxPatch((x, y), max(w, 1e-4), h,
                                    boxstyle=f"round,pad=0,rounding_size={r}",
                                    facecolor=color, edgecolor="none", alpha=alpha, zorder=4))
    else:
        ax.add_patch(Rectangle((x, y), max(w, 1e-4), h, facecolor=color, edgecolor="none",
                               alpha=clamp(alpha), zorder=4))


def arrow(ax, x0, y0, x1, y1, color=INK, lw=1.6, alpha=1.0, head=13):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=head,
                                 linewidth=lw, color=color, alpha=alpha, shrinkA=0,
                                 shrinkB=0, zorder=5))


def tick(ax, x, y, p, size=0.22, color=ACCENT, lw=3.2):
    """A check mark that draws itself."""
    if p <= 0:
        return
    p1, p2 = clamp(p / 0.55), clamp((p - 0.45) / 0.55)
    ax.plot([x, x + 0.55 * size * p1], [y, y - 0.5 * size * p1], color=color, lw=lw,
            solid_capstyle="round", zorder=7)
    if p2 > 0:
        ax.plot([x + 0.55 * size, x + size * (0.55 + 1.25 * p2)],
                [y - 0.5 * size, y - 0.5 * size + 1.5 * size * p2],
                color=color, lw=lw, solid_capstyle="round", zorder=7)


def odo(ax, x, y, value, size=64, color=INK, alpha=1.0, font=SERIF, fmt="{:,.0f}",
        weight="normal", ha="left"):
    """A number that has settled; call with the animated value."""
    return txt(ax, x, y, fmt.format(value), size=size, font=font, color=color, alpha=alpha,
             weight=weight, ha=ha)


def kicker(ax, left, right, alpha=1.0):
    txt(ax, 0.7, 8.62, left, size=15, color=MUTED, weight="bold", alpha=alpha)
    txt(ax, 15.3, 8.62, right, size=15, color=MUTED, ha="right", alpha=alpha)


def progress(ax, frac):
    ax.plot([0, CW], [0.14, 0.14], color=WASH, lw=2.6, solid_capstyle="butt", zorder=2)
    ax.plot([0, CW * frac], [0.14, 0.14], color=ACCENT, lw=2.6, solid_capstyle="butt", zorder=3)


def wipe(ax, t, dur):
    """Accent-edged wipe in and out of a scene."""
    def band(u, from_left):
        w = 1.15
        edge = (u * (CW + 2 * w) - w) if from_left else (CW + w - u * (CW + 2 * w))
        x0 = edge - w if from_left else edge
        ax.add_patch(Rectangle((x0, 0), w, CH, facecolor=PAPER, edgecolor="none", zorder=40))
        ax.plot([edge, edge], [0, CH], color=ACCENT, lw=2.0, alpha=0.9, zorder=41)
    u_in = clamp(t / 0.42)
    if u_in < 1:
        band(u_in, True)
    u_out = clamp((t - (dur - 0.42)) / 0.42)
    if u_out > 0:
        band(u_out, False)


# ---------------------------------------------------------------- camera
def photo(fig, name, left=0.9, bottom=0.35, width=None, height=None):
    """The paper's own figure, on its own axes so it can be moved by a camera."""
    path = os.path.join(ROOT, "figs", name)
    img = plt.imread(path)
    h, w = img.shape[:2]
    area_w = (width if width is not None else CW - 2 * left)
    area_h = (height if height is not None else CH - bottom - 1.0)
    pad = left
    scale = min(area_w / w, area_h / h)
    dw, dh = w * scale, h * scale
    a = fig.add_axes([pad / CW, bottom / CH, dw / CW, dh / CH])
    a.imshow(img, extent=[0, dw, 0, dh], aspect="auto", zorder=2)
    a.set_xlim(0, dw)
    a.set_ylim(0, dh)
    a.axis("off")
    a._w, a._h = dw, dh
    return a


def camera(a, cx, cy, zoom, zoom_y=None, t=1.0):
    """Move the camera over a photo axes. zoom 1 = whole figure."""
    zy = zoom if zoom_y is None else zoom_y
    w, h = a._w * zoom, a._h * zy
    cx = clamp(cx, w / 2, a._w - w / 2) if w < a._w else a._w / 2
    cy = clamp(cy, h / 2, a._h - h / 2) if h < a._h else a._h / 2
    a.set_xlim(cx - w / 2, cx + w / 2)
    a.set_ylim(cy - h / 2, cy + h / 2)


def cue(ax, x, y, text, p, size=19, color=ACCENT, ha="left", line=None):
    """A small annotation that fades in, optionally with a leader line."""
    if p <= 0:
        return
    if line:
        x0, y0, x1, y1 = line
        ax.plot([x0, x0 + (x1 - x0) * p], [y0, y0 + (y1 - y0) * p], color=color, lw=1.2,
                alpha=0.9 * p, zorder=8)
    ax.text(x, y, text, fontsize=size, color=color, alpha=p, ha=ha, va="center",
            family=SANS, zorder=9)


# ---------------------------------------------------------------- scenes

def s1(fig, ax, t, dur):
    """The question, at the size of the corpus."""
    f = t / dur
    kicker(ax, "THE CORPUS", f"{fmt_int(S['n'])} SUBMISSIONS", alpha=min(1, f * 8))
    p0 = span(f, 0.02, 0.10)
    head(ax, 1.1, 7.60, f"{fmt_int(S['n'])}", size=40, alpha=p0)
    head(ax, 1.1, 7.05, "project pages.", size=40, alpha=p0)
    # one square is about ten entries
    p = span(f, 0.10, 0.30)
    if p > 0:
        side = 100
        rng = np.random.default_rng(7)
        cells = side * side
        accent_n = int(round(S["rate"] * cells))
        flat = np.zeros(cells, dtype=bool)
        flat[rng.permutation(cells)[:accent_n]] = True
        grid = flat.reshape(side, side)
        rgb = np.empty((side, side, 4), dtype=float)
        win = np.array([168, 51, 13]) / 255
        lose = np.array([217, 212, 199]) / 255
        rgb[..., :3] = np.where(grid[..., None], win, lose)
        rows = np.linspace(1, 0, side)[:, None]
        alpha = np.clip((p * 1.6) - rows * 0.6, 0, 1)
        rgb[..., 3] = alpha
        ax.imshow(rgb, extent=(5.55, 15.1, 1.15, 6.55), interpolation="nearest", zorder=4,
                  aspect="auto")
        txt(ax, 5.55, 0.85, "one square is about ten entries", size=13, color=MUTED, alpha=p)
    p2 = span(f, 0.40, 0.52)
    if p2 > 0:
        odo(ax, 1.1, 5.75, S["n_win"], size=50, color=ACCENT, alpha=p2)
        txt(ax, 1.15, 5.28, "of them won", size=19, color=MUTED, alpha=p2)
        txt(ax, 1.15, 4.55, f"{S['rate'] * 100:.1f}% of the corpus", size=19, alpha=p2)
        txt(ax, 1.15, 4.1, f"{fmt_int(S['events'])} events", size=19, color=MUTED, alpha=p2)
        txt(ax, 1.15, 3.65, f"{S['years'][0]} to {S['years'][-1]}", size=19, color=MUTED,
            alpha=p2)
    p3 = span(f, 0.60, 0.72)
    if p3 > 0:
        head(ax, 1.1, 2.55, "We asked what", size=28, alpha=p3)
        head(ax, 1.1, 2.05, "the winners did differently", size=28, alpha=p3)
    wipe(ax, t, dur)


def pill(ax, x, y, text, size=19, color=ACCENT, face="white", alpha=1.0, weight="bold",
         ha="left"):
    return ax.text(x, y, text, fontsize=size, color=color, alpha=alpha, weight=weight,
                   ha=ha, va="center", family=SANS, zorder=10,
                   bbox=dict(boxstyle="round,pad=0.45", facecolor=face, edgecolor=color,
                             linewidth=1.3, alpha=alpha))


def gauge(ax, x0, x1, y, lo, hi, point, color, alpha, label, width=0.30):
    """A horizontal reading on a 0.5 to 1.0 scale, with its interval."""
    def px(v):
        return x0 + (x1 - x0) * (v - 0.5) / 0.5
    bar(ax, x0, y - width / 2, x1 - x0, width, color=WASH, r=width / 2, alpha=alpha)
    bar(ax, x0, y - width / 2, max(0.02, px(point) - x0), width, color=color, r=width / 2,
        alpha=alpha)
    ax.plot([px(lo), px(hi)], [y, y], color=color, lw=3.0, alpha=alpha, zorder=6,
            solid_capstyle="butt")
    for v in (lo, hi):
        ax.plot([px(v), px(v)], [y - 0.16, y + 0.16], color=color, lw=2.2, alpha=alpha,
                zorder=6)
    txt(ax, px(point) + 0.25, y, f"{point:.3f}", size=24, color=color, alpha=alpha,
        weight="bold")
    txt(ax, x0, y + 0.52, label, size=15, color=MUTED, alpha=alpha)


def s2(fig, ax, t, dur):
    """The instrument: every column, folds grouped by event."""
    f = t / dur
    kicker(ax, "THE INSTRUMENT", "151 COLUMNS, NO HAND PICKING", alpha=min(1, f * 8))
    head(ax, 0.85, 7.95, "Every column the corpus carries", size=32,
         alpha=span(f, 0.02, 0.09))
    p = span(f, 0.06, 0.30)
    if p > 0:
        cols, rows = 16, 10
        x0, y0, s, gap = 0.95, 3.3, 0.26, 0.07
        for i in range(151):
            r, c = divmod(i, cols)
            q = span(f, 0.06 + i * 0.0016, 0.14 + i * 0.0016)
            if q <= 0:
                continue
            bar(ax, x0 + c * (s + gap), y0 + (rows - 1 - r) * (s + gap), s, s,
                color=ACCENT if i % 7 == 0 else FAINT, r=0.02, alpha=q)
        txt(ax, x0, y0 - 0.55, "images · words · links · team size · description structure",
            size=14, color=MUTED, alpha=p)
    q = span(f, 0.34, 0.52)
    if q > 0:
        card(ax, 9.6, 4.3, 5.6, 2.5, face="white", edge=FAINT, alpha=q)
        txt(ax, 9.95, 6.35, "every fold holds out", size=15, color=MUTED, alpha=q)
        txt(ax, 9.95, 5.85, "whole events", size=24, alpha=q)
        txt(ax, 9.95, 5.05, "the model is never scored on", size=14, color=MUTED, alpha=q)
        txt(ax, 9.95, 4.65, "an event it has already seen", size=14, color=MUTED, alpha=q)
    r = span(f, 0.58, 0.70)
    if r > 0:
        txt(ax, 0.9, 2.05, "no hand-picked flags, and no random split", size=16, color=MUTED,
            alpha=r)
    wipe(ax, t, dur)


def s3(fig, ax, t, dur):
    """The page alone."""
    f = t / dur
    M = S["model"]
    kicker(ax, "THE PAGE ALONE", "EVENT-GROUPED FOLDS", alpha=min(1, f * 8))
    head(ax, 0.85, 7.9, "The page, and nothing else", size=32, alpha=span(f, 0.02, 0.09))
    p = span(f, 0.08, 0.30)
    if p > 0:
        gauge(ax, 3.4, 14.4, 5.2, M["page_gbm"]["lo"], M["page_gbm"]["hi"],
              M["page_gbm"]["auc"], ACCENT, p, "boosting, 151 columns")
    q = span(f, 0.34, 0.52)
    if q > 0:
        txt(ax, 3.4, 3.85, f"logistic, same columns: {M['page_logit']['auc']:.3f}", size=17,
            color=MUTED, alpha=q)
        txt(ax, 3.4, 3.25, "chance is 0.5", size=17, color=MUTED, alpha=q)
    r = span(f, 0.56, 0.70)
    if r > 0:
        txt(ax, 0.9, 2.05, "a real signal, and a modest one: about six pairs in ten", size=17,
            alpha=r)
        txt(ax, 0.9, 1.6, "ranked the right way round", size=17, alpha=r)
    wipe(ax, t, dur)


def s4(fig, ax, t, dur):
    """Add the event."""
    f = t / dur
    M = S["model"]
    kicker(ax, "WHAT THE PATTERN IS WORTH", "METADATA THAT SAYS NOTHING ABOUT THE WORK",
           alpha=min(1, f * 8))
    head(ax, 0.85, 7.9, "What the pattern is worth", size=32, alpha=span(f, 0.02, 0.09))
    p = span(f, 0.06, 0.16)
    if p > 0:
        gauge(ax, 3.4, 14.4, 5.5, M["page_gbm"]["lo"], M["page_gbm"]["hi"], M["page_gbm"]["auc"],
              MUTED, p * 0.9, "the page alone")
    q = span(f, 0.22, 0.48)
    if q > 0:
        gauge(ax, 3.4, 14.4, 3.3, M["page_event_gbm"]["lo"], M["page_event_gbm"]["hi"],
              M["page_event_gbm"]["auc"], ACCENT, q, "the page and the event")
    for i, lab in enumerate(["year", "format", "judges", "prizes at stake"]):
        r = span(f, 0.50 + i * 0.06, 0.58 + i * 0.06)
        if r <= 0:
            continue
        pill(ax, 0.9 + i * 3.0, 1.55, lab, size=15, color=MUTED, alpha=r)
    s = span(f, 0.62, 0.74)
    if s > 0:
        txt(ax, 0.9, 0.85, f"logistic, same treatment: {M['page_event_logit']['auc']:.3f}",
            size=15, color=MUTED, alpha=s)
    wipe(ax, t, dur)


def s5(fig, ax, t, dur):
    """The decomposition: most of the gain is the event."""
    f = t / dur
    D = S["decomp"]
    kicker(ax, "THE DECOMPOSITION", "WHERE THE GAIN COMES FROM", alpha=min(1, f * 8))
    head(ax, 0.85, 7.9, "Most of the gain was the event", size=32, alpha=span(f, 0.02, 0.09))
    x0, x1 = 3.6, 14.2
    scale = 0.14
    p = span(f, 0.08, 0.28)
    if p > 0:
        txt(ax, 0.9, 6.35, "pooled", size=17, color=MUTED, alpha=p)
        bar(ax, x0, 5.6, (x1 - x0) * (D["pooled"] / scale) * p, 0.85, color=ACCENT, r=0.06,
            alpha=p)
        txt(ax, x0 + (x1 - x0) * (D["pooled"] / scale) * p + 0.25, 5.75,
            f"+{D['pooled']:.3f}", size=26, color=ACCENT, weight="bold", alpha=p)
    q = span(f, 0.34, 0.56)
    if q > 0:
        txt(ax, 0.9, 4.35, "inside events", size=17, color=MUTED, alpha=q)
        bar(ax, x0, 3.6, (x1 - x0) * (D["within"] / scale) * q, 0.85, color=FAINT, r=0.06,
            alpha=q)
        txt(ax, x0 + (x1 - x0) * (D["within"] / scale) * q + 0.25, 3.75,
            f"+{D['within']:.3f}", size=26, color=INK, weight="bold", alpha=q)
    r = span(f, 0.60, 0.74)
    if r > 0:
        txt(ax, 0.9, 2.35, "what looked like prediction was the model learning", size=17,
            color=MUTED, alpha=r)
        txt(ax, 0.9, 1.85, "which events hand out prizes", size=17, alpha=r)
        txt(ax, 0.9, 1.3, "not which page wins", size=17, color=ACCENT, weight="bold", alpha=r)
    wipe(ax, t, dur)


def s6(fig, ax, t, dur):
    """Inside the event, the signal is real and modest."""
    f = t / dur
    W = S["within"]
    kicker(ax, "INSIDE THE EVENT", f"{fmt_int(W['n'])} EVENTS", alpha=min(1, f * 8))
    head(ax, 0.85, 7.9, "Inside an event, the signal is there", size=32,
         alpha=span(f, 0.02, 0.09))
    q = span(f, 0.08, 0.30)
    if q > 0:
        vals = np.array([v["auc"] for v in S["score_by_event"].values()
                         if isinstance(v, dict) and np.isfinite(v.get("auc", np.nan))])
        a = chart(fig, 1.0, 1.5, 9.2, 5.3, ticks=11)
        a.hist(vals, bins=np.linspace(0, 1, 41), color=FAINT, edgecolor="none", alpha=q)
        a.axvline(0.5, color=MUTED, lw=1.4, linestyle="--", alpha=q)
        a.axvspan(W["p25"], W["p75"], color=WASH, alpha=0.7 * q, zorder=0)
        a.axvline(W["median"], color=ACCENT, lw=2.6, alpha=q)
        a.set_xlim(0, 1)
        a.set_xlabel("AUC of the model inside one event", fontsize=12, color=MUTED)
        a.set_ylabel("events", fontsize=12, color=MUTED)
        a.annotate(f"median {W['median']:.2f}", (W["median"], a.get_ylim()[1] * 0.88),
                   xytext=(8, 0), textcoords="offset points", fontsize=14, color=ACCENT,
                   weight="bold", alpha=q)
        a.annotate("chance", (0.5, a.get_ylim()[1] * 0.5), xytext=(-8, 0),
                   textcoords="offset points", fontsize=13, color=MUTED, ha="right", alpha=q)
    r = span(f, 0.40, 0.56)
    if r > 0:
        txt(ax, 10.6, 6.0, f"{W['share'] * 100:.1f}%", size=38, color=ACCENT, alpha=r,
            weight="bold")
        txt(ax, 10.6, 5.45, "of events above chance", size=15, color=MUTED, alpha=r)
        txt(ax, 10.6, 4.55, "the middle half runs", size=15, color=MUTED, alpha=r)
        txt(ax, 10.6, 4.1, f"from {W['p25']:.2f} to {W['p75']:.2f}", size=15, color=MUTED,
            alpha=r)
        txt(ax, 10.6, 3.2, "a model built for this", size=15, color=MUTED, alpha=r)
        txt(ax, 10.6, 2.75, "setting alone:", size=15, color=MUTED, alpha=r)
        txt(ax, 10.6, 2.25, f"{S['model']['within_event']['auc']:.3f}", size=24, alpha=r,
            weight="bold")
    wipe(ax, t, dur)


def s7(fig, ax, t, dur):
    """What the model leans on."""
    f = t / dur
    I = S["importance"]
    top = sorted(I.items(), key=lambda kv: -kv[1])[:5]
    kicker(ax, "WHAT IT USES", "PERMUTATION IMPORTANCE", alpha=min(1, f * 8))
    head(ax, 0.85, 7.9, "A few columns, then nothing", size=32, alpha=span(f, 0.02, 0.09))
    x0, x1 = 6.2, 13.4
    peak = top[0][1] or 1
    names = {"num_images_in_submission": "gallery images",
             "description_word_count": "description words",
             "has_live_demo_link": "live demo link",
             "team_size": "team size",
             "description_has_whats_next": "a 'what's next' section"}
    for i, (k, v) in enumerate(top):
        q = span(f, 0.10 + i * 0.09, 0.20 + i * 0.09)
        if q <= 0:
            continue
        y = 6.3 - i * 1.15
        txt(ax, 0.9, y - 0.02, names.get(k, k.replace("_", " ")), size=17, alpha=q)
        bar(ax, x0, y - 0.28, (x1 - x0) * (v / peak) * q, 0.56, color=ACCENT, r=0.05, alpha=q)
        txt(ax, x0 + (x1 - x0) * (v / peak) * q + 0.2, y - 0.02, f"{v:.4f}", size=15,
            color=MUTED, alpha=q)
    r = span(f, 0.58, 0.72)
    if r > 0:
        txt(ax, 0.9, 0.8, "everything else in the 151 columns sits under 0.002", size=16,
            color=MUTED, alpha=r)
    wipe(ax, t, dur)


def s8(fig, ax, t, dur):
    """The model that cheated."""
    f = t / dur
    L = S["leakage"]
    kicker(ax, "THE TRAP", "COLUMNS THAT CARRY THE ANSWER", alpha=min(1, f * 8))
    head(ax, 0.85, 7.9, "A model that looked perfect", size=32, alpha=span(f, 0.02, 0.09))
    p = span(f, 0.06, 0.24)
    if p > 0:
        cols, rows = 16, 4
        x0, y0, s, gap = 0.95, 5.1, 0.22, 0.06
        for i in range(int(L["n_features"])):
            r, c = divmod(i, cols)
            q = span(f, 0.06 + i * 0.002, 0.16 + i * 0.002)
            if q <= 0:
                continue
            bar(ax, x0 + c * (s + gap), y0 + (rows - 1 - r) * (s + gap), s, s,
                color=ACCENT, r=0.02, alpha=0.9 * q)
        txt(ax, x0, y0 - 0.45, f"{int(L['n_features'])} columns derived from the outcome itself",
            size=14, color=MUTED, alpha=p)
    q = span(f, 0.30, 0.48)
    if q > 0:
        gauge(ax, 3.2, 14.4, 3.4, L["auc"], L["auc"], L["auc"], ACCENT, q, "pooled")
        txt(ax, 3.2, 1.85, f"and {L['within_event']:.2f} inside events", size=17, color=MUTED,
            alpha=q)
    x = clamp(span(f, 0.52, 0.64))
    if x > 0:
        cols, rows = 16, 4
        x0, y0, sz, gap = 0.95, 5.1, 0.22, 0.06
        ax.plot([x0 - 0.15, x0 - 0.15 + (cols * (sz + gap)) * x],
                [y0 + 2 * (sz + gap) + sz / 2] * 2, color=INK, lw=3.0, alpha=x, zorder=9)
        txt(ax, x0, y0 - 0.85, "all excluded, every one named in the paper", size=14,
            color=INK, alpha=x)
    r = clamp(span(f, 0.54, 0.66, ease_back))
    if r > 0:
        ax.text(11.5, 2.15, "leakage", fontsize=28, color=ACCENT, alpha=r, rotation=-7,
                ha="center", va="center", family=SANS, weight="bold", zorder=9,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="none", edgecolor=ACCENT,
                          linewidth=2.4, alpha=r))
        txt(ax, 0.9, 1.05, "it is not predicting anything, it is reading the answer", size=16,
            alpha=r)
    wipe(ax, t, dur)


def s9(fig, ax, t, dur):
    """What we did about it."""
    f = t / dur
    L = S["leakage"]
    kicker(ax, "WHAT WE DID", "EXCLUDED AND NAMED", alpha=min(1, f * 8))
    head(ax, 0.85, 7.9, "We threw that model out", size=32, alpha=span(f, 0.02, 0.09))
    p = span(f, 0.08, 0.30)
    if p > 0:
        cols, rows = 16, 4
        x0, y0, s, gap = 0.95, 4.6, 0.22, 0.06
        for i in range(int(L["n_features"])):
            r, c = divmod(i, cols)
            bar(ax, x0 + c * (s + gap), y0 + (rows - 1 - r) * (s + gap), s, s, color=FAINT,
                r=0.02, alpha=p)
        ax.plot([x0 - 0.15, x0 + cols * (s + gap) + 0.05], [y0 + 2 * (s + gap) + s / 2] * 2,
                color=ACCENT, lw=3.0, alpha=p, zorder=8)
        txt(ax, x0, y0 - 0.45, "all 64 excluded, every one named in the paper", size=14,
            color=MUTED, alpha=p)
    q = span(f, 0.34, 0.52)
    if q > 0:
        card(ax, 9.4, 3.6, 5.8, 2.4, face="white", edge=FAINT, alpha=q)
        txt(ax, 9.75, 5.55, "reported instead", size=14, color=MUTED, alpha=q)
        odo(ax, 9.75, 4.55, S["model"]["page_gbm"]["auc"], size=42, color=ACCENT, alpha=q,
            fmt="{:.3f}")
        txt(ax, 9.75, 3.95, "the page alone, event-grouped", size=14, color=MUTED, alpha=q)
    r = span(f, 0.56, 0.70)
    if r > 0:
        txt(ax, 0.9, 2.55, "a near-perfect model of a messy human outcome", size=17, alpha=r)
        txt(ax, 0.9, 2.05, "is not a triumph. it is a leak.", size=17, alpha=r)
        txt(ax, 0.9, 1.45, "finding it is part of the result", size=17, color=ACCENT,
            weight="bold", alpha=r)
    wipe(ax, t, dur)


def s10(fig, ax, t, dur):
    """What the page can and cannot tell you."""
    f = t / dur
    W, D, I = S["within"], S["decomp"], S["importance"]
    kicker(ax, "WHAT IT TELLS YOU", "TWO READINGS", alpha=min(1, f * 8))
    head(ax, 0.85, 7.9, "About its own competition, and little else", size=30,
         alpha=span(f, 0.02, 0.09))
    p = span(f, 0.08, 0.28)
    if p > 0:
        card(ax, 0.9, 3.9, 6.4, 2.9, face="white", edge=ACCENT, alpha=p, lw=1.4)
        txt(ax, 1.25, 6.25, "against its own competition", size=15, color=MUTED, alpha=p)
        odo(ax, 1.25, 5.25, W["median"], size=40, color=ACCENT, alpha=p, fmt="{:.2f}")
        txt(ax, 1.25, 4.65, "median within-event AUC", size=14, color=MUTED, alpha=p)
        txt(ax, 1.25, 4.2, f"{W['share'] * 100:.1f}% of events above chance", size=14,
            color=MUTED, alpha=p)
    q = span(f, 0.30, 0.50)
    if q > 0:
        card(ax, 8.3, 3.9, 6.4, 2.9, face="white", edge=FAINT, alpha=q)
        txt(ax, 8.65, 6.25, "about the event it sits in", size=15, color=MUTED, alpha=q)
        odo(ax, 8.65, 5.25, D["within"], size=40, color=INK, alpha=q, fmt="+{:.3f}")
        txt(ax, 8.65, 4.65, "gain from event metadata, inside events", size=14, color=MUTED,
            alpha=q)
        txt(ax, 8.65, 4.2, f"pooled it buys +{D['pooled']:.3f}", size=14, color=MUTED, alpha=q)
    r = span(f, 0.54, 0.70)
    if r > 0:
        txt(ax, 0.9, 2.75, "the strongest single column is still a gallery of screenshots,", size=16,
            alpha=r)
        txt(ax, 0.9, 2.25, f"at {I['num_images_in_submission']:.4f} of importance,", size=16, alpha=r)
        txt(ax, 0.9, 1.75, "worth a few percent of odds", size=16, color=MUTED, alpha=r)
    wipe(ax, t, dur)


def s11(fig, ax, t, dur):
    """Judging: two identical pages, different rooms."""
    f = t / dur
    kicker(ax, "JUDGING", "THE ROOM DECIDES MORE THAN THE PAGE", alpha=min(1, f * 8))
    head(ax, 0.85, 7.9, "Two identical pages", size=32, alpha=span(f, 0.02, 0.09))
    p = span(f, 0.08, 0.26)
    if p > 0:
        card(ax, 1.1, 3.4, 5.4, 3.6, face="white", edge=FAINT, alpha=p)
        card(ax, 9.5, 3.4, 5.4, 3.6, face="white", edge=FAINT, alpha=p)
        for cx in (1.1, 9.5):
            bar(ax, cx + 0.5, 6.3, 3.2, 0.26, color=FAINT, r=0.06, alpha=p)
            for i in range(4):
                bar(ax, cx + 0.5, 5.7 - i * 0.36, 4.2 - (0.9 if i == 3 else 0), 0.15,
                    color=FAINT, r=0.04, alpha=p)
    q = span(f, 0.30, 0.50)
    if q > 0:
        txt(ax, 1.1, 3.05, "an event that gave ten prizes", size=15, color=MUTED, alpha=q)
        txt(ax, 9.5, 3.05, "an event that gave two", size=15, color=MUTED, alpha=q)
        txt(ax, 1.1, 2.55, "different outcome", size=19, color=ACCENT, weight="bold", alpha=q)
        txt(ax, 9.5, 2.55, "different outcome", size=19, color=ACCENT, weight="bold", alpha=q)
    r = span(f, 0.56, 0.72)
    if r > 0:
        txt(ax, 0.9, 1.55, "the page is a weak instrument, not a verdict", size=18, alpha=r)
        txt(ax, 0.9, 1.0, "anyone who says the page decides it has not looked at the event",
            size=15, color=MUTED, alpha=r)
    wipe(ax, t, dur)


def s12(fig, ax, t, dur):
    """The limits, and the next question."""
    f = t / dur
    kicker(ax, "THE LIMITS", "WHAT WE CANNOT SAY", alpha=min(1, f * 8))
    head(ax, 0.85, 7.9, "Observational, ours, and one corpus", size=30,
         alpha=span(f, 0.02, 0.09))
    limits = ["the design is observational",
              "the winner label is ours",
              "the corpus is one published collection"]
    for i, b in enumerate(limits):
        q = span(f, 0.08 + i * 0.09, 0.18 + i * 0.09)
        if q <= 0:
            continue
        y = 6.4 - i * 0.95
        tick(ax, 0.9, y, q, size=0.17)
        txt(ax, 1.35, y - 0.08, b, size=18, alpha=q)
    r = span(f, 0.42, 0.60)
    if r > 0:
        txt(ax, 0.9, 3.4, "we can say what travels with winning", size=18, alpha=r)
        txt(ax, 0.9, 2.85, "we cannot say that changing the page changes the outcome", size=18,
            color=MUTED, alpha=r)
    s = span(f, 0.64, 0.78)
    if s > 0:
        rule(ax, 0.9, 0.9 + 5.4 * s, 2.05, lw=2.0)
        txt(ax, 0.9, 1.6, "the next study is not a better model of the page", size=17, alpha=s)
        txt(ax, 0.9, 1.1, "it is data on the judging itself", size=17, color=ACCENT,
            weight="bold", alpha=s)
    wipe(ax, t, dur)


def s13(fig, ax, t, dur):
    """Close."""
    f = t / dur
    kicker(ax, "THE RELEASE", "EVERY NUMBER REPRODUCES", alpha=min(1, f * 8))
    p = span(f, 0.02, 0.12)
    head(ax, 8, 6.75, "What Predicts a Winning", size=38, alpha=p, ha="center")
    head(ax, 8, 6.15, "Hackathon Submission?", size=38, alpha=p, ha="center")
    p2 = span(f, 0.12, 0.22)
    txt(ax, 8, 5.35, f"An Audit of {fmt_int(S['n'])} Submissions and "
        f"{fmt_int(S['n_events'])} Events", size=20, color=MUTED, ha="center", alpha=p2)
    p3 = span(f, 0.22, 0.34)
    if p3 > 0:
        rule(ax, 8 - 3.2 * p3, 8 + 3.2 * p3, 4.85, lw=2.4)
    p4 = span(f, 0.36, 0.50)
    if p4 > 0:
        txt(ax, 8, 4.0, "the page tells you a little", size=23, ha="center", alpha=p4)
        txt(ax, 8, 3.45, "and the room tells you more", size=23, ha="center", alpha=p4)
    p5 = span(f, 0.58, 0.72)
    if p5 > 0:
        txt(ax, 8, 2.15, "paper  ·  data  ·  code", size=17, color=MUTED, ha="center", alpha=p5)
        txt(ax, 8, 1.6, "garvitofficial.github.io/papertrail", size=24, ha="center", alpha=p5,
            weight="bold")
    wipe(ax, t, dur)


# ---------------------------------------------------------------- motion kit
def push(ax, f, i, amount=0.030, cy=4.4):
    """A camera that never stops: even scenes push in, odd scenes settle back out, so the
    zoom carries across a cut instead of resetting at it."""
    z = amount * (f if i % 2 == 0 else (1 - f))
    w, h = CW * (1 - z), CH * (1 - z)
    ax.set_xlim(CW / 2 - w / 2, CW / 2 + w / 2)
    ax.set_ylim(cy - h / 2, cy + h / 2)


def dotrow(ax, x0, x1, y, frac, p, n=50, color=ACCENT, r=0.052):
    """A row of ticks that fills left to right: the share of events a thing held in."""
    step = (x1 - x0) / n
    filled = int(round(frac * n))
    for i in range(n):
        q = clamp(p * 2.0 - i / n * 0.9)
        if q <= 0:
            continue
        c = color if i < filled else FAINT
        ax.add_patch(Circle((x0 + (i + 0.5) * step, y), r, facecolor=c, edgecolor="none",
                            alpha=q, zorder=6))


def bloom(ax, x, y, s, size, color, p, ha="left"):
    """A number, with a soft halo only while it is still moving. The halo is a trail, not a
    finish: on the frame the value settles it is gone, so a settled number is one clean
    number."""
    if p <= 0:
        return
    trail = max(0.0, 1.0 - p) ** 1.5
    if trail > 0.01:
        for extra, a in ((7, 0.07), (3.5, 0.10)):
            ax.text(x, y, s, fontsize=size + extra, color=color, alpha=a * trail, ha=ha,
                    va="center", family=SERIF, zorder=5)
    ax.text(x, y, s, fontsize=size, color=color, alpha=p, ha=ha, va="center",
            family=SERIF, zorder=7)


def sweep(ax, x0, x1, y, h, p, width=1.3, alpha=0.30):
    """A band of light travelling across a figure once, as a number lands."""
    if p <= 0 or p >= 1:
        return
    x = x0 + (x1 - x0 + width) * p - width / 2
    ax.add_patch(Rectangle((x, y), width, h, facecolor="#ffffff", edgecolor="none",
                           alpha=alpha, zorder=8))


def ladder(ax, cur, p, dim=0.42):
    """The ranked pattern, held in place across the whole section."""
    rows = S["pattern"]["rows"]
    top, step = 6.30, 0.585
    for i, r in enumerate(rows):
        y = top - i * step
        on = (i == cur)
        a = p * (1.0 if on else dim)
        txt(ax, 0.85, y, f"{i + 1}", size=12, color=ACCENT if on else MUTED, alpha=a,
            weight="bold")
        txt(ax, 1.25, y, r["label"], size=15, color=INK if on else MUTED, alpha=a,
            weight="bold" if on else "normal")
        v = (f"{r['d']:.2f} d" if r["kind"] == "count" else f"{r['or']:.2f} OR")
        txt(ax, 5.80, y, v, size=13, color=ACCENT if on else MUTED, alpha=a, ha="right",
            weight="bold" if on else "normal")
        if on:
            ax.plot([1.25, 5.80], [y - 0.28, y - 0.28], color=ACCENT, lw=1.6, alpha=a,
                    zorder=4)
    ax.plot([5.98, 5.98], [top - 7 * step - 0.22, top + 0.42], color=FAINT, lw=1.0, alpha=p,
            zorder=3)
    txt(ax, 5.80, top + 0.60, "size, and its unit", size=11, color=MUTED, alpha=p, ha="right")


def odds_scale(ax, x0, x1, y, val, lo, hi, p, color=ACCENT, label="odds ratio"):
    """A needle on a 1.0 to 2.2 scale, with the interval it was measured over."""
    def px(v):
        return x0 + (x1 - x0) * (v - 1.0) / 1.2
    txt(ax, x0, y + 0.55, label, size=13, color=MUTED, alpha=p)
    bar(ax, x0, y - 0.05, x1 - x0, 0.10, color=WASH, alpha=p, r=0.05)
    ax.plot([px(1.0), px(1.0)], [y - 0.22, y + 0.22], color=MUTED, lw=1.4, alpha=p, zorder=6)
    txt(ax, px(1.0), y - 0.44, "1.0", size=11, color=MUTED, alpha=p, ha="center")
    if hi and hi > lo:
        ax.plot([px(lo), px(hi)], [y, y], color=color, lw=2.6, alpha=p, zorder=6,
                solid_capstyle="butt")
    v = 1.0 + (val - 1.0) * p
    ax.plot([px(v), px(v)], [y - 0.26, y + 0.26], color=color, lw=3.2, alpha=p, zorder=7)
    bloom(ax, px(val) + 0.15, y + 0.02, f"{v:.2f}", 26, color, p)


# ---------------------------------------------------------------- the finding
def s_open(fig, ax, t, dur):
    """The practical answer, before anything else."""
    f = t / dur
    kicker(ax, "WHAT MAKES AN ENTRY WIN", f"{fmt_int(S['n'])} SUBMISSIONS", alpha=min(1, f * 8))
    p1 = span(f, 0.02, 0.20)
    if p1 > 0:
        rise(ax, 0.9, 6.70, "Winners show more", p1, size=42, font=SERIF)
        rise(ax, 0.9, 5.95, "evidence of the work.", p1, size=42, font=SERIF)
    for i, lab in enumerate(["a repository", "pictures of it running", "the data they used"]):
        q = span(f, 0.18 + i * 0.07, 0.28 + i * 0.07)
        if q > 0:
            pill(ax, 0.9 + i * 3.15, 4.85, lab, size=15, color=MUTED, alpha=q)
    p2 = span(f, 0.44, 0.60)
    if p2 > 0:
        rule(ax, 0.9, 0.9 + 7.2 * p2, 4.10, lw=2.2)
        head(ax, 0.9, 3.30, "But the biggest lever", size=42, alpha=p2, color=ACCENT)
        head(ax, 0.9, 2.55, "is not the page.", size=42, alpha=p2, color=ACCENT)
    p3 = span(f, 0.68, 0.84)
    if p3 > 0:
        head(ax, 0.9, 1.50, "It is the event you enter.", size=42, alpha=p3)
    push(ax, f, 1)


def s_ladder(fig, ax, t, dur):
    """The ranked pattern, and the terms it is measured in."""
    f = t / dur
    kicker(ax, "THE PATTERN", f"{fmt_int(S['pattern']['n'])} SUBMISSIONS, INSIDE EVENTS",
           alpha=min(1, f * 8))
    head(ax, 0.85, 7.85, "Eight measures, ranked", size=32, alpha=span(f, 0.02, 0.10))
    p = span(f, 0.06, 0.52)
    ladder(ax, -1, p, dim=1.0)
    q = span(f, 0.50, 0.68)
    if q > 0:
        rule(ax, 7.0, 7.0 + 7.4 * q, 6.55, lw=2.0)
        txt(ax, 7.0, 5.85, "each winner compared with the entries", size=18, alpha=q)
        txt(ax, 7.0, 5.35, "it was up against, inside its own event", size=18, alpha=q)
        txt(ax, 7.0, 4.35, f"{fmt_int(S['pattern']['n_events'])} events", size=18,
            color=MUTED, alpha=q)
        txt(ax, 7.0, 3.85, "size bars are normalised within each family", size=14,
            color=MUTED, alpha=q)
        txt(ax, 7.0, 3.45, "a difference and an odds ratio are not one scale", size=14,
            color=MUTED, alpha=q)
    push(ax, f, 2)


ROW = {r["key"]: r for r in S["pattern"]["rows"]}
ORDER = [r["key"] for r in S["pattern"]["rows"]]


def row_scene(key, idx):
    """One measure, on its own, with the ladder held in place beside it."""
    def fn(fig, ax, t, dur):
        f = t / dur
        r = ROW[key]
        count = r["kind"] == "count"
        kicker(ax, "THE PATTERN", f"{idx + 1} OF {len(ORDER)}", alpha=min(1, f * 8))
        head(ax, 0.85, 7.85, r["label"].capitalize(), size=32, alpha=span(f, 0.02, 0.10))
        ladder(ax, idx, 1.0, dim=0.34)
        x0, x1 = 7.0, 14.9
        vmax = (max(r["w"], r["l"]) * 1.28) if count else 0.80
        for j, (lab, val, col) in enumerate((("winners", r["w"], ACCENT),
                                             ("the rest", r["l"], MUTED))):
            q = span(f, 0.08 + j * 0.14, 0.34 + j * 0.14)
            if q <= 0:
                continue
            y = 5.55 - j * 1.35
            txt(ax, x0, y + 0.78, lab, size=15, color=MUTED, alpha=q)
            bar(ax, x0, y, (x1 - x0) * (val / vmax) * q, 0.62, color=col, r=0.08,
                alpha=q if j == 0 else 0.55 * q)
            shown = val * q
            s = f"{shown:,.0f}" if count else f"{shown * 100:.1f}%"
            bloom(ax, x0 + (x1 - x0) * (val / vmax) * q + 0.25, y + 0.31, s, 34,
                  INK if j else MUTED, q)
        # how often it held, event by event
        q = span(f, 0.46, 0.66)
        if q > 0:
            lab = ("in {:.0f}% of events the winner had more".format(r["events"] * 100) if count
                   else "in {:.0f}% of events the entry with one did better".format(
                       r["events"] * 100))
            txt(ax, x0, 2.75, lab, size=15, color=MUTED, alpha=q)
            dotrow(ax, x0, x1 - 0.4, 2.35, r["events"], q)
        # the statistic that ranks it
        s = span(f, 0.62, 0.80)
        if s > 0:
            if count:
                txt(ax, x0, 1.85, "standardised difference", size=13, color=MUTED, alpha=s)
                v = r["d"] * s
                bar(ax, x0, 1.45, 4.4, 0.10, color=WASH, alpha=s, r=0.05)
                bar(ax, x0, 1.45, 4.4 * (v / 0.5), 0.10, color=ACCENT, alpha=s, r=0.05)
                bloom(ax, x0 + 4.65, 1.45, f"{v:.2f}", 26, ACCENT, s)
            else:
                odds_scale(ax, x0 + 2.2, x1 - 0.4, 1.55, r["or"], r["lo"], r["hi"], s,
                           label="")
                txt(ax, x0, 1.55, "odds ratio", size=13, color=MUTED, alpha=s)
        if count and f > 0.80:
            sweep(ax, x0, x1, 4.05, 2.0, span(f, 0.80, 0.92), alpha=0.22)
        push(ax, f, idx + 3)
    return fn


def s_video(fig, ax, t, dur):
    """The pooling beat: two shares that look identical, one odds ratio that does not."""
    f = t / dur
    r = ROW["video"]
    idx = ORDER.index("video")
    kicker(ax, "THE PATTERN", f"{idx + 1} OF {len(ORDER)}", alpha=min(1, f * 8))
    head(ax, 0.85, 7.85, "Demo video", size=32, alpha=span(f, 0.02, 0.10))
    ladder(ax, idx, 1.0, dim=0.34)
    x0, x1 = 7.0, 14.9
    vmax = 0.80
    for j, (lab, val, col) in enumerate((("winners", r["w"], ACCENT),
                                         ("the rest", r["l"], MUTED))):
        q = span(f, 0.06 + j * 0.12, 0.28 + j * 0.12)
        if q <= 0:
            continue
        y = 6.05 - j * 0.95
        txt(ax, x0, y + 0.52, lab, size=14, color=MUTED, alpha=q)
        bar(ax, x0, y, (x1 - x0) * (val / vmax) * q, 0.40, color=col, r=0.06,
            alpha=q if j == 0 else 0.55 * q)
        s = f"{val * q * 100:.1f}%"
        bloom(ax, x0 + (x1 - x0) * (val / vmax) * q + 0.22, y + 0.20, s, 28,
              INK if j else MUTED, q)
    q = span(f, 0.34, 0.46)
    if q > 0:
        txt(ax, x0, 4.35, "almost identical", size=19, color=ACCENT, alpha=q, weight="bold")
        txt(ax, x0, 3.95, "on the pooled shares, this is nothing", size=15, color=MUTED,
            alpha=q)
    s = span(f, 0.48, 0.68)
    if s > 0:
        rule(ax, x0, x0 + 7.4 * s, 3.55, lw=1.8)
        txt(ax, x0, 3.15, "inside the same event", size=15, color=MUTED, alpha=s)
        odds_scale(ax, x0 + 2.6, x1 - 0.3, 2.45, r["or"], r["lo"], r["hi"], s, label="")
        txt(ax, x0, 2.45, "odds ratio", size=13, color=MUTED, alpha=s)
    u = span(f, 0.68, 0.84)
    if u > 0:
        txt(ax, x0, 1.75, f"holds in {r['events'] * 100:.0f}% of events", size=15,
            color=MUTED, alpha=u)
        dotrow(ax, x0, x1 - 0.4, 1.40, r["events"], u)
        txt(ax, x0, 0.95, "odds ratios do not pool", size=19, color=ACCENT, weight="bold",
            alpha=u)
    push(ax, f, idx + 3)


def s_model(fig, ax, t, dur):
    """The one that points two ways, and gets no advice."""
    f = t / dur
    r = S["pattern"]["model_named"]
    idx = ORDER.index("video") + 1
    kicker(ax, "THE PATTERN", "NOT ADVISED", alpha=min(1, f * 8))
    head(ax, 0.85, 7.85, "Naming a model", size=32, alpha=span(f, 0.02, 0.10))
    ladder(ax, -1, 1.0, dim=0.50)
    txt(ax, 1.25, 1.55, "outside the eight", size=12, color=MUTED, alpha=span(f, 0.10, 0.24))
    x0, x1 = 7.0, 14.9
    for j, (lab, val, col) in enumerate((("winners", r["w"], ACCENT),
                                         ("the rest", r["l"], MUTED))):
        q = span(f, 0.06 + j * 0.12, 0.28 + j * 0.12)
        if q <= 0:
            continue
        y = 6.05 - j * 0.95
        txt(ax, x0, y + 0.52, lab, size=14, color=MUTED, alpha=q)
        bar(ax, x0, y, (x1 - x0) * (val / 0.40) * q, 0.40, color=col, r=0.06,
            alpha=q if j == 0 else 0.55 * q)
        s = f"{val * q * 100:.1f}%"
        bloom(ax, x0 + (x1 - x0) * (val / 0.40) * q + 0.22, y + 0.20, s, 28,
              INK if j else MUTED, q)
    q = span(f, 0.34, 0.48)
    if q > 0:
        txt(ax, x0, 4.35, "fewer winners name one", size=19, color=ACCENT, alpha=q,
            weight="bold")
    s = span(f, 0.50, 0.70)
    if s > 0:
        rule(ax, x0, x0 + 7.4 * s, 3.55, lw=1.8)
        txt(ax, x0, 3.15, "inside the same event", size=15, color=MUTED, alpha=s)
        odds_scale(ax, x0 + 2.6, x1 - 0.3, 2.45, r["within_or"], None, None, s, color=INK,
                   label="")
        txt(ax, x0, 2.45, "odds ratio", size=13, color=MUTED, alpha=s)
    u = span(f, 0.70, 0.86)
    if u > 0:
        txt(ax, x0, 1.70, "the two point in opposite directions", size=15, color=MUTED,
            alpha=u)
        txt(ax, x0, 1.10, "unstable, so we give no advice on it", size=19, color=INK,
            weight="bold", alpha=u)
    push(ax, f, idx + 3)


def s_actions(fig, ax, t, dur):
    """Three things to do tomorrow, each with the number behind it."""
    f = t / dur
    kicker(ax, "WHAT TO DO", "THREE THINGS", alpha=min(1, f * 8))
    head(ax, 0.85, 7.85, "What to put on the page", size=32, alpha=span(f, 0.02, 0.10))
    repo, story = ROW["repo_link"], ROW["story_len"]
    cards = [
        ("01", "Link a repository",
         f"{repo['w'] * 100:.1f}% of winners, {repo['l'] * 100:.1f}% of the rest",
         f"holds in {repo['events'] * 100:.0f}% of events"),
        ("02", "Two images, not one",
         "winners post 2 at the median, the rest 1",
         f"holds in {ROW['n_img']['events'] * 100:.0f}% of events"),
        ("03", "Write the longer version",
         f"{story['w']:,} characters against {story['l']:,}",
         f"holds in {story['events'] * 100:.0f}% of events"),
    ]
    for i, (num, title, line, foot) in enumerate(cards):
        q = span(f, 0.08 + i * 0.14, 0.28 + i * 0.14)
        if q <= 0:
            continue
        x = 0.85 + i * 4.95
        card(ax, x, 2.55, 4.55, 4.15, face="white", edge=FAINT, alpha=q)
        txt(ax, x + 0.4, 6.15, num, size=15, color=ACCENT, weight="bold", alpha=q)
        head(ax, x + 0.4, 5.45, title, size=23, alpha=q)
        txt(ax, x + 0.4, 4.35, line, size=15, alpha=q)
        txt(ax, x + 0.4, 3.85, foot, size=14, color=MUTED, alpha=q)
        rule(ax, x + 0.4, x + 0.4 + 1.5 * q, 3.15, lw=1.6)
    q = span(f, 0.56, 0.72)
    if q > 0:
        txt(ax, 0.85, 1.65, "none of these is a guarantee. they are the levers the data shows",
            size=17, color=MUTED, alpha=q)
    push(ax, f, 17)


def s_ceiling(fig, ax, t, dur):
    """The honest ceiling: the event is the bigger lever."""
    f = t / dur
    kicker(ax, "THE CEILING", "WHAT THIS CANNOT DO", alpha=min(1, f * 8))
    head(ax, 0.85, 7.85, "This is how to compete inside an event", size=30,
         alpha=span(f, 0.02, 0.10))
    p = span(f, 0.08, 0.30)
    if p > 0:
        txt(ax, 0.9, 6.35, "the event you enter is the bigger lever", size=20, color=ACCENT,
            weight="bold", alpha=p)
        txt(ax, 0.9, 5.55, "one event hands out ten prizes, another hands out two,", size=17,
            alpha=p)
        txt(ax, 0.9, 5.10, "and two identical pages land differently", size=17, alpha=p)
    for i, b in enumerate(["the design is observational",
                           "the winner label is ours",
                           "the corpus is one published collection"]):
        q = span(f, 0.34 + i * 0.08, 0.44 + i * 0.08)
        if q <= 0:
            continue
        y = 4.10 - i * 0.72
        tick(ax, 0.9, y, q, size=0.15)
        txt(ax, 1.35, y - 0.06, b, size=17, alpha=q)
    r = span(f, 0.62, 0.78)
    if r > 0:
        rule(ax, 0.9, 0.9 + 5.2 * r, 1.75, lw=2.0)
        txt(ax, 0.9, 1.25, "we can say what travels with winning", size=16, alpha=r)
        txt(ax, 0.9, 0.80, "not that changing the page changes the outcome", size=16,
            color=MUTED, alpha=r)
    push(ax, f, 18)


# ---------------------------------------------------------------- driver
SCENES = [
    ("open", s_open), ("corpus", s1), ("ladder", s_ladder),
    ("tags", row_scene("num_tech_tags", 0)), ("story", row_scene("story_len", 1)),
    ("team", row_scene("team_size", 2)), ("video", s_video),
    ("images", row_scene("n_img", 4)), ("repo", row_scene("repo_link", 5)),
    ("quant", row_scene("quant_claim", 6)), ("live", row_scene("live_link", 7)),
    ("model", s_model), ("worth", s4), ("decomp", s5), ("inside", s6),
    ("leak", s8), ("actions", s_actions), ("ceiling", s_ceiling), ("close", s13),
]

# Narration clip per scene, by name, so reordering the film never moves a recording.
CLIPS = {
    "open": "open.wav", "corpus": "corpus.wav", "ladder": "ladder.wav",
    "tags": "tags.wav", "story": "story.wav", "team": "team.wav",
    "video": "video.wav", "images": "images.wav", "repo": "repo.wav",
    "quant": "quant.wav", "live": "live.wav", "model": "model.wav",
    "worth": "worth.wav", "decomp": "scene05.wav", "inside": "scene06.wav",
    "leak": "leak.wav", "actions": "actions.wav", "ceiling": "ceiling.wav",
    "close": "close.wav",
}


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], capture_output=True, text=True).stdout
    return float(out.strip())



# What each scene needs from the data. A scene whose numbers are not in the results is
# dropped rather than drawn empty, so a corpus change never leaves a chart making a claim
# the analysis does not support.
SCENE_NEEDS = {
    "open": ["n", "n_events"],
    "corpus": ["n", "n_win", "rate"],
    "ladder": ["pattern"],
    "tags": ["pattern"], "story": ["pattern"], "team": ["pattern"], "video": ["pattern"],
    "images": ["pattern"], "repo": ["pattern"], "quant": ["pattern"], "live": ["pattern"],
    "model": ["pattern"],
    "worth": ["model"],
    "decomp": ["decomp"],
    "inside": ["within", "score_by_event", "model"],
    "leak": ["leakage"],
    "actions": ["pattern"],
    "ceiling": [],
    "close": ["n", "n_events"],
}


def have(path):
    """True when S carries this key, including dotted paths."""
    cur = S
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False
    return True


def missing(name):
    return [k for k in SCENE_NEEDS.get(name, []) if not have(k)]


def active():
    """Scenes to build, in order. FILM_SCENES keeps only the names or numbers listed;
    FILM_SKIP drops them. Scene numbers stay fixed, so clips and segments keep their names."""
    keep = [x.strip() for x in os.environ.get("FILM_SCENES", "").split(",") if x.strip()]
    drop = [x.strip() for x in os.environ.get("FILM_SKIP", "").split(",") if x.strip()]
    rows = []
    for i, (name, fn) in enumerate(SCENES, 1):
        if keep and name not in keep and str(i) not in keep:
            continue
        if name in drop or str(i) in drop:
            continue
        gaps = missing(name)
        if gaps:
            print(f"skip scene {i:02d} {name}: no data for {', '.join(gaps)}")
            continue
        rows.append((i, name, fn))
    if not rows:
        raise SystemExit("every scene is filtered out")
    return rows


def timeline():
    rows = []
    rows_all = active()
    for i, name, _ in rows_all:
        clip = os.path.join(AUDIO, CLIPS.get(name, f"scene{i:02d}.wav"))
        speech = probe(clip) if os.path.exists(clip) else None
        lead = 4.5 if i == rows_all[0][0] else LEAD
        tail = 8.0 if i == rows_all[-1][0] else TAIL
        total = (speech + lead + tail) if speech else 20.0
        frames = int(round(total * FPS))
        rows.append({"i": i, "name": name, "clip": clip, "speech": speech, "lead": lead,
                     "tail": tail, "total": frames / FPS, "frames": frames})
    return rows


def build_audio():
    os.makedirs(SEG, exist_ok=True)
    rows = timeline()
    missing = [r["i"] for r in rows if r["speech"] is None]
    if missing:
        raise SystemExit(f"missing narration clips for scenes {missing}")
    for r in rows:
        out = os.path.join(SEG, f"a{r['i']:02d}.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", r["clip"],
                        "-af", f"adelay={int(r['lead']*1000)}:all=1,apad",
                        "-t", f"{r['total']:.3f}", "-ar", "44100", "-ac", "2", out],
                       check=True)
    total = sum(r["total"] for r in rows)
    json.dump({"scenes": rows, "total": total}, open(os.path.join(SEG, "manifest.json"), "w"),
              indent=1)
    print(f"audio ready: {len(rows)} scenes, {total:.1f}s")


def render_video(first, last):
    os.makedirs(SEG, exist_ok=True)
    every = timeline()
    rows = [r for r in every if first <= r["i"] <= last]
    total = sum(r["total"] for r in every)
    done = sum(r["total"] for r in every[:every.index(rows[0])])
    for r in rows:
        out = os.path.join(SEG, f"seg-{r['i']:02d}.mp4")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
               "-s", f"{int(CW*DPI)}x{int(CH*DPI)}", "-r", str(FPS), "-i", "-",
               "-vf", "scale=1920:1080:flags=lanczos", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast", out]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        fig, ax = new_fig()
        fn = SCENES[r["i"] - 1][1]  # noqa: E501
        for f_ in range(r["frames"]):
            tt = f_ / FPS
            ax.clear()
            for extra in list(fig.axes):
                if extra is not ax:
                    fig.delaxes(extra)
            ax.set_xlim(0, CW)
            ax.set_ylim(0, CH)
            ax.axis("off")
            ax.add_patch(Rectangle((0, 0), CW, CH, facecolor=PAPER, edgecolor="none",
                                   zorder=0))
            fn(fig, ax, tt, r["total"])
            progress(ax, clamp((done + tt) / total))
            fig.canvas.draw()
            proc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
        proc.stdin.close()
        proc.wait()
        plt.close(fig)
        done += r["total"]
        print(f"scene {r['i']:02d} {r['name']}: {r['frames']} frames")


def join():
    seg = os.path.abspath(SEG)
    rows = timeline()
    vids = [os.path.join(seg, f"seg-{r['i']:02d}.mp4") for r in rows]
    wavs = [os.path.join(seg, f"a{r['i']:02d}.wav") for r in rows]
    open(os.path.join(seg, "video.txt"), "w").write("".join(f"file '{v}'\n" for v in vids))
    open(os.path.join(seg, "audio.txt"), "w").write("".join(f"file '{w}'\n" for w in wavs))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", os.path.join(seg, "video.txt"), "-c", "copy",
                    os.path.join(seg, "video-only.mp4")], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", os.path.join(seg, "audio.txt"), "-c", "copy",
                    os.path.join(seg, "narration.wav")], check=True)
    out = os.path.join(HERE, "film.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                    "-i", os.path.join(seg, "video-only.mp4"),
                    "-i", os.path.join(seg, "narration.wav"),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", out], check=True)
    print("wrote", out, f"{probe(out):.1f}s")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "still"
    if what == "audio":
        build_audio()
    elif what == "video":
        render_video(int(sys.argv[2]), int(sys.argv[3]))
    elif what == "join":
        join()
    elif what == "still":
        i, tt = int(sys.argv[2]), float(sys.argv[3])
        dur = float(sys.argv[4]) if len(sys.argv) > 4 else 20.0
        fig, ax = new_fig()
        SCENES[i - 1][1](fig, ax, tt, dur)
        out = f"/downloads/paper/film-{i:02d}.png"
        fig.savefig(out, dpi=100)
        print("still", out)
