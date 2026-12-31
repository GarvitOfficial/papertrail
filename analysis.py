"""Analysis for "Winning AI Hackathon Submissions: A 47-Entry Audit".

Reads data.csv and writes results.json plus every figure in figs/.
All statistics in the paper come from this script; nothing is hand-entered.

    python3 analysis.py
"""

import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

RED = "#a8330d"
GREY = "#b9b3a4"
INK = "#1b1b1b"
PALE = "#efece5"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

COUNT_FEATURES = [
    ("n_img", "Gallery images"),
    ("story_len", "Story length (characters)"),
    ("n_head", "Sections"),
    ("live_links", "Outbound links"),
]
BINARY_FEATURES = [
    ("repo", "Links a repository"),
    ("model", "Names a model"),
    ("quant", "Quantitative claim"),
    ("dataset", "Mentions a dataset"),
    ("limits", "States limitations"),
    ("video", "Demo video link"),
]
ALL_FEATURES = [k for k, _ in COUNT_FEATURES] + [k for k, _ in BINARY_FEATURES]
LABELS = dict(COUNT_FEATURES + BINARY_FEATURES)

df = pd.read_csv("data.csv")
df["evidence"] = (
    (df.n_img >= 6).astype(int)
    + (df.story_len >= 8000).astype(int)
    + (df.n_head >= 10).astype(int)
    + df.model.astype(int)
    + df.repo.astype(int)
)
W = df[df.winner == 1]
L = df[df.winner == 0]
res = {}

# ---------------------------------------------------------------- descriptives

res["n"] = int(len(df))
res["n_win"] = int(len(W))
res["n_lose"] = int(len(L))
res["events"] = {
    str(e): {
        "n": int(len(g)),
        "n_win": int(g.winner.sum()),
        "rate": float(g.winner.mean()),
    }
    for e, g in df.groupby("event")
}
res["duplicate_slugs"] = int(df.slug.duplicated().sum())

desc = {}
pvals = {}
for k in [c for c, _ in COUNT_FEATURES]:
    u, p = stats.mannwhitneyu(W[k], L[k], alternative="two-sided")
    pvals[k] = p
    desc[k] = {
        "kind": "count",
        "med_w": float(W[k].median()),
        "med_l": float(L[k].median()),
        "q1_w": float(W[k].quantile(0.25)),
        "q3_w": float(W[k].quantile(0.75)),
        "q1_l": float(L[k].quantile(0.25)),
        "q3_l": float(L[k].quantile(0.75)),
        "mean_w": float(W[k].mean()),
        "mean_l": float(L[k].mean()),
        "max": float(df[k].max()),
        "u_stat": float(u),
        "p": float(p),
    }
for k in [c for c, _ in BINARY_FEATURES]:
    tab = [[int(W[k].sum()), int(len(W) - W[k].sum())],
           [int(L[k].sum()), int(len(L) - L[k].sum())]]
    odds, p = stats.fisher_exact(tab)
    # Haldane-Anscombe correction keeps the odds ratio finite when a cell is 0
    a, b, c, d = tab[0][0] + 0.5, tab[0][1] + 0.5, tab[1][0] + 0.5, tab[1][1] + 0.5
    or_ha = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    pvals[k] = p
    desc[k] = {
        "kind": "binary",
        "prop_w": float(W[k].mean()),
        "prop_l": float(L[k].mean()),
        "n_w": int(W[k].sum()),
        "n_l": int(L[k].sum()),
        "or_haldane": float(or_ha),
        "or_lo": float(np.exp(np.log(or_ha) - 1.96 * se)),
        "or_hi": float(np.exp(np.log(or_ha) + 1.96 * se)),
        "p": float(p),
    }

# Holm correction over the family of ten tests
order = sorted(pvals, key=lambda k: pvals[k])
m = len(order)
adj, running = {}, 0.0
for i, k in enumerate(order):
    running = max(running, min(1.0, (m - i) * pvals[k]))
    adj[k] = running
for k in desc:
    desc[k]["p_holm"] = float(adj[k])
res["desc"] = desc
res["pvals"] = {k: float(v) for k, v in pvals.items()}
res["holm"] = {k: float(v) for k, v in adj.items()}
res["n_tests"] = m
res["n_survive"] = int(sum(v < 0.05 for v in adj.values()))
res["survive"] = [k for k in adj if adj[k] < 0.05]


# ------------------------------------------------------------- effect sizes

def cliffs_delta(x, y):
    """P(X>Y) - P(X<Y) with the standard normalisation over all pairs."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    gt = sum((xi > y).sum() for xi in x)
    lt = sum((xi < y).sum() for xi in x)
    return (gt - lt) / (len(x) * len(y))


def rank_biserial(x, y):
    u, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return 2 * u / (len(x) * len(y)) - 1


rng = np.random.default_rng(20261231)
B = 5000
effects = {}
for k in [c for c, _ in COUNT_FEATURES]:
    d = cliffs_delta(W[k].values, L[k].values)
    boot = []
    for _ in range(B):
        bw = rng.choice(W[k].values, len(W), replace=True)
        bl = rng.choice(L[k].values, len(L), replace=True)
        boot.append(cliffs_delta(bw, bl))
    effects[k] = {
        "kind": "count",
        "cliffs_delta": float(d),
        "rb": float(rank_biserial(W[k].values, L[k].values)),
        "lo": float(np.percentile(boot, 2.5)),
        "hi": float(np.percentile(boot, 97.5)),
        "ratio_med": float(W[k].median() / L[k].median()) if L[k].median() else None,
    }
for k in [c for c, _ in BINARY_FEATURES]:
    d = desc[k]
    effects[k] = {
        "kind": "binary",
        "or": d["or_haldane"],
        "lo": d["or_lo"],
        "hi": d["or_hi"],
        "diff_pp": float((d["prop_w"] - d["prop_l"]) * 100),
    }
res["effects"] = effects

# ------------------------------------------------------------- joint model


def logit_fit(X, y, iters=200):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        w = np.clip(p * (1 - p), 1e-9, None)
        H = X.T @ (X * w[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = 1 / (1 + np.exp(-X @ beta))
    w = np.clip(p * (1 - p), 1e-9, None)
    cov = np.linalg.inv(X.T @ (X * w[:, None]) + 1e-6 * np.eye(X.shape[1]))
    return beta, np.sqrt(np.diag(cov))


def auc(x, y):
    """Rank-based AUC; x are scores, y binary labels."""
    x = np.asarray(x, float)
    y = np.asarray(y, int)
    r = stats.rankdata(x)
    n1, n0 = y.sum(), len(y) - y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def design(frame):
    X = [np.ones(len(frame))]
    for k in ["n_img", "story_len", "n_head"]:
        X.append((frame[k].values - df[k].mean()) / df[k].std())
    X.append(frame.model.values.astype(float))
    X.append(frame.repo.values.astype(float))
    X.append((frame.event == "evA").values.astype(float))
    return np.column_stack(X)


names = ["intercept", "images", "story length", "sections",
         "model named", "repo linked", "event (A)"]
beta, se = logit_fit(design(df), df.winner.values.astype(float))
res["logit"] = [
    {
        "name": n,
        "beta": float(b),
        "se": float(s),
        "or": float(np.exp(b)),
        "lo": float(np.exp(b - 1.96 * s)),
        "hi": float(np.exp(b + 1.96 * s)),
        "p": float(2 * (1 - stats.norm.cdf(abs(b / s)))),
    }
    for n, b, s in zip(names, beta, se)
]
p_hat = 1 / (1 + np.exp(-(design(df) @ beta)))
res["logit_auc"] = float(auc(p_hat, df.winner.values))

# leave-one-out cross-validated AUC for the same specification
loo = np.zeros(len(df))
for i in range(len(df)):
    train = df.drop(df.index[i])
    b, _ = logit_fit(design(train), train.winner.values.astype(float))
    loo[i] = 1 / (1 + np.exp(-(design(df.iloc[[i]]) @ b)[0]))
res["logit_loo_auc"] = float(auc(loo, df.winner.values))

# ------------------------------------------------------------- evidence score

res["evidence_mean_w"] = float(W.evidence.mean())
res["evidence_mean_l"] = float(L.evidence.mean())
res["evidence_med_w"] = float(W.evidence.median())
res["evidence_med_l"] = float(L.evidence.median())
u, p = stats.mannwhitneyu(W.evidence, L.evidence, alternative="two-sided")
res["evidence_p"] = float(p)
res["evidence_cliffs"] = float(cliffs_delta(W.evidence.values, L.evidence.values))
res["auc"] = float(auc(df.evidence.values, df.winner.values))
res["auc_logit"] = res["logit_auc"]

boot_auc = []
for _ in range(B):
    idx = rng.integers(0, len(df), len(df))
    s = df.evidence.values[idx]
    y = df.winner.values[idx]
    if 0 < y.sum() < len(y):
        boot_auc.append(auc(s, y))
res["auc_lo"] = float(np.percentile(boot_auc, 2.5))
res["auc_hi"] = float(np.percentile(boot_auc, 97.5))
res["auc_boot_sd"] = float(np.std(boot_auc))

perm = 0
P = 10000
for _ in range(P):
    y = rng.permutation(df.winner.values)
    if auc(df.evidence.values, y) >= res["auc"] - 1e-12:
        perm += 1
res["auc_perm_p"] = float((perm + 1) / (P + 1))

# score by event
res["score_by_event"] = {
    str(e): {
        "mean_w": float(g[g.winner == 1].evidence.mean()) if (g.winner == 1).any() else None,
        "mean_l": float(g[g.winner == 0].evidence.mean()) if (g.winner == 0).any() else None,
        "auc": float(auc(g.evidence.values, g.winner.values)),
        "n": int(len(g)),
    }
    for e, g in df.groupby("event")
}

# ------------------------------------------------------------- ablations

ablations = {}
items = {
    "images": lambda f: (f.n_img >= 6).astype(int),
    "story": lambda f: (f.story_len >= 8000).astype(int),
    "sections": lambda f: (f.n_head >= 10).astype(int),
    "model": lambda f: f.model.astype(int),
    "repo": lambda f: f.repo.astype(int),
}
for drop in items:
    s = sum(v(df) for k, v in items.items() if k != drop)
    ablations["without " + drop] = float(auc(s.values, df.winner.values))
for k, v in items.items():
    ablations["only " + k] = float(auc(v(df).values, df.winner.values))
# unthresholded alternative: mean of the five standardised features
z = sum(
    (df[c] - df[c].mean()) / df[c].std()
    for c in ["n_img", "story_len", "n_head", "model", "repo"]
) / 5
ablations["standardised mean (no thresholds)"] = float(auc(z.values, df.winner.values))
# equal weights over the three features that survive correction
z3 = sum((df[c] - df[c].mean()) / df[c].std() for c in ["n_img", "story_len", "model"]) / 3
ablations["three surviving features only"] = float(auc(z3.values, df.winner.values))
res["ablations"] = ablations

# threshold sensitivity: move each threshold over a plausible grid
grid = {
    "images": ("n_img", [4, 5, 6, 7, 8, 10]),
    "story": ("story_len", [6000, 7000, 8000, 9000, 10000, 12000]),
    "sections": ("n_head", [8, 9, 10, 11, 12, 14]),
}
sens = {}
for label, (col, values) in grid.items():
    rows = []
    for t in values:
        s = (df.evidence
             - ((df[col] >= {"images": 6, "story": 8000, "sections": 10}[label]).astype(int))
             + ((df[col] >= t).astype(int)))
        rows.append({"threshold": t, "auc": float(auc(s.values, df.winner.values))})
    sens[label] = rows
res["threshold_sensitivity"] = sens
all_aucs = [r["auc"] for rows in sens.values() for r in rows]
res["threshold_auc_min"] = float(min(all_aucs))
res["threshold_auc_max"] = float(max(all_aucs))

# cross-event transfer: fit the joint model on one event, score the other
transfer = {}
for tr, te in [("evA", "evB"), ("evB", "evA")]:
    a = df[df.event == tr]
    b = df[df.event == te]
    bb, _ = logit_fit(design(a), a.winner.values.astype(float))
    pr = 1 / (1 + np.exp(-(design(b) @ bb)))
    transfer[f"{tr}->{te}"] = {
        "auc": float(auc(pr, b.winner.values)),
        "n": int(len(b)),
        "acc": float(((pr > 0.5) == b.winner.values).mean()),
    }
res["transfer"] = transfer

# Spearman correlation among the ten features (appendix figure)
corr = df[ALL_FEATURES].corr(method="spearman")
res["corr_top"] = sorted(
    [
        {"a": a, "b": b, "rho": float(corr.loc[a, b])}
        for i, a in enumerate(ALL_FEATURES)
        for b in ALL_FEATURES[i + 1:]
    ],
    key=lambda r: -abs(r["rho"]),
)[:5]

# ------------------------------------------------------------- figures


def save(fig, name):
    fig.savefig(f"figs/{name}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    boxes = [
        (0.05, 1.35, 1.75, 1.05, "Public project\ngallery\n47 pages", PALE, INK),
        (2.10, 1.35, 1.75, 1.05, "Fetch once,\nstore page text\n(no hand coding)", PALE, INK),
        (4.15, 1.35, 1.85, 1.05, "10 feature\nextractors\n(counts, flags)", RED, "white"),
        (6.30, 1.35, 1.75, 1.05, "data.csv\n47 rows $\\times$\n10 features + label", PALE, INK),
        (8.35, 1.35, 1.55, 1.05, "Tests, Holm,\nlogistic, score", PALE, INK),
    ]
    for x, y, w, h, text, fc, tc in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08",
                                    linewidth=1.0, edgecolor=INK, facecolor=fc))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6, color=tc)
    for x in [1.86, 3.91, 6.02, 8.11]:
        ax.add_patch(FancyArrowPatch((x, 1.87), (x + 0.20, 1.87), arrowstyle="-|>",
                                     mutation_scale=9, linewidth=1.0, color=INK))
    ax.text(5.08, 2.72, "one deterministic pass over each page", ha="center", fontsize=7.4,
            style="italic", color=INK)
    ax.annotate("", xy=(4.15, 2.62), xytext=(6.30, 2.62),
                arrowprops=dict(arrowstyle="-", color=GREY, linewidth=0.8))
    ax.annotate("", xy=(2.10, 2.62), xytext=(4.15, 2.62),
                arrowprops=dict(arrowstyle="-", color=GREY, linewidth=0.8))
    ax.text(5.0, 0.75, "the outcome label comes from the same gallery; every number in the paper "
            "regenerates from data.csv and analysis.py",
            ha="center", fontsize=7.0, color=GREY)
    save(fig, "fig_pipeline.png")


def fig_images():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.35),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    bins = np.arange(-0.5, 16.5, 1)
    ax.hist([W.n_img, L.n_img], bins=bins, stacked=True, color=[RED, GREY],
            edgecolor="white", linewidth=0.5, label=[f"Winners (n={len(W)})", f"Others (n={len(L)})"])
    ax.set_xlabel("Gallery images per entry")
    ax.set_ylabel("Entries")
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 15])
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_title("Counts of gallery images", fontsize=8.5)
    ax = axes[1]
    rngj = np.random.default_rng(7)
    for i, (vals, col, lab) in enumerate([(W.n_img, RED, "Winners"), (L.n_img, GREY, "Others")]):
        ax.scatter(vals + rngj.normal(0, 0.06, len(vals)), np.full(len(vals), i) + rngj.normal(0, 0.05, len(vals)),
                   s=13, color=col, alpha=0.85, linewidths=0)
        ax.plot([np.median(vals)] * 2, [i - 0.22, i + 0.22], color=INK, linewidth=1.6)
        ax.text(np.median(vals) + 0.35, i + 0.16, f"median {np.median(vals):g}", fontsize=7)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Winners", "Others"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Gallery images per entry")
    ax.set_title("Every entry, with the median", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig_images.png")


def fig_story():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    bins = np.linspace(0, 28000, 15)
    ax.hist([W.story_len, L.story_len], bins=bins, stacked=True, color=[RED, GREY],
            edgecolor="white", linewidth=0.5)
    ax.axvline(8000, color=INK, linestyle=":", linewidth=0.9)
    ax.text(8300, ax.get_ylim()[1] * 0.92, "score threshold", fontsize=6.8)
    ax.set_xlabel("Story length (characters)")
    ax.set_ylabel("Entries")
    ax.set_title("Distribution of story length", fontsize=8.5)
    ax = axes[1]
    bp = ax.boxplot([W.story_len, L.story_len], widths=0.5, patch_artist=True, showfliers=True,
                    flierprops=dict(marker="o", markersize=2.5, markerfacecolor=INK,
                                    markeredgecolor="none", alpha=0.6))
    for patch, c in zip(bp["boxes"], [RED, GREY]):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
    for med in bp["medians"]:
        med.set_color(INK)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Winners", "Others"])
    ax.set_ylabel("Characters")
    ax.set_title("Medians and spread", fontsize=8.5)
    for i, vals in enumerate([W.story_len, L.story_len]):
        ax.text(i + 1, 30200, f"median {int(np.median(vals)):,}",
                ha="center", fontsize=7, va="top")
    ax.set_ylim(0, 31000)
    fig.tight_layout()
    save(fig, "fig_story.png")


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0, c - half), min(1, c + half)


def fig_props():
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ys = np.arange(len(BINARY_FEATURES))[::-1]
    for i, (k, lab) in enumerate(BINARY_FEATURES):
        y = ys[i]
        for off, (n_, N_, col) in [(-0.17, (int(W[k].sum()), len(W), RED)),
                                   (0.17, (int(L[k].sum()), len(L), GREY))]:
            p = n_ / N_
            lo, hi = wilson(n_, N_)
            ax.plot([lo * 100, hi * 100], [y + off] * 2, color=col, linewidth=1.4)
            ax.plot(p * 100, y + off, "o", color=col, markersize=4)
        ax.text(-4, y, lab, ha="right", va="center", fontsize=7.4)
    ax.set_yticks([])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, len(BINARY_FEATURES) - 0.3)
    ax.set_xlabel("Entries with the feature (%)")
    ax.plot([], [], "o-", color=RED, label="Winners")
    ax.plot([], [], "o-", color=GREY, label="Others")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_props.png")


def fig_forest():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    rows = [k for k, _ in COUNT_FEATURES]
    ys = np.arange(len(rows))[::-1]
    for y, k in zip(ys, rows):
        e = effects[k]
        ax.plot([e["lo"], e["hi"]], [y, y], color=RED, linewidth=1.4)
        ax.plot(e["cliffs_delta"], y, "o", color=RED, markersize=4.5)
        ax.text(e["hi"] + 0.03, y, f"{e['cliffs_delta']:.2f}", va="center", fontsize=6.8)
    ax.axvline(0, color=INK, linestyle="--", linewidth=0.7)
    ax.set_yticks(ys)
    ax.set_yticklabels([LABELS[k] for k in rows], fontsize=7.2)
    ax.set_xlim(-0.25, 1.15)
    ax.set_xlabel("Cliff's delta, winners against others")
    ax.set_title("Count features", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax = axes[1]
    rows = [k for k, _ in BINARY_FEATURES]
    ys = np.arange(len(rows))[::-1]
    for y, k in zip(ys, rows):
        e = effects[k]
        ax.plot([max(e["lo"], 0.08), min(e["hi"], 60)], [y, y], color=GREY, linewidth=1.4)
        ax.plot(min(max(e["or"], 0.08), 60), y, "o", color=GREY, markersize=4.5)
        ax.text(min(e["hi"], 60) * 1.15, y, f"{e['or']:.1f}", va="center", fontsize=6.8)
    ax.axvline(1, color=INK, linestyle="--", linewidth=0.7)
    ax.set_xscale("log")
    ax.set_yticks(ys)
    ax.set_yticklabels([LABELS[k] for k in rows], fontsize=7.2)
    ax.set_xlim(0.08, 120)
    ax.set_xlabel("Odds ratio, 95% interval")
    ax.set_title("Flag features", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_forest.png")


def fig_score():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.35), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    scores = np.arange(0, 6)
    cw = [(W.evidence == s).sum() for s in scores]
    cl = [(L.evidence == s).sum() for s in scores]
    ax.bar(scores, cw, 0.62, color=RED, label="Winners")
    ax.bar(scores, cl, 0.62, bottom=cw, color=GREY, label="Others")
    for s, a, b in zip(scores, cw, cl):
        if a:
            ax.text(s, a / 2, str(a), ha="center", va="center", fontsize=6.5, color="white")
        if b:
            ax.text(s, a + b / 2, str(b), ha="center", va="center", fontsize=6.5, color=INK)
    ax.set_xlabel("Evidence score (0-5)")
    ax.set_ylabel("Entries")
    ax.set_title("Score by outcome", fontsize=8.5)
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    pts = sorted(zip(df.evidence, df.winner), reverse=True)
    tp = fp = 0
    T, F = int(df.winner.sum()), int(len(df) - df.winner.sum())
    roc = [(0, 0)]
    for e, yy in pts:
        if yy:
            tp += 1
        else:
            fp += 1
        roc.append((fp / F, tp / T))
    roc.append((1, 1))
    ax.plot([r[0] for r in roc], [r[1] for r in roc], color=RED, linewidth=1.6,
            label=f"Evidence score (AUC {res['auc']:.2f})")
    # the logistic model's ROC, for comparison
    order_l = np.argsort(-p_hat)
    tp = fp = 0
    roc_l = [(0, 0)]
    for i in order_l:
        if df.winner.values[i]:
            tp += 1
        else:
            fp += 1
        roc_l.append((fp / F, tp / T))
    ax.plot([r[0] for r in roc_l], [r[1] for r in roc_l], color=GREY, linewidth=1.3,
            label=f"Logistic model (AUC {res['logit_auc']:.2f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=INK, linewidth=0.7)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Ranking the population", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.6, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_score.png")


def fig_robust():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    keys = [k for k in ablations if k.startswith("without")]
    vals = [ablations[k] for k in keys]
    order_k = np.argsort(vals)
    ys = np.arange(len(keys))
    ax.barh(ys, [vals[i] for i in order_k], color=GREY, height=0.6)
    ax.axvline(res["auc"], color=RED, linestyle="--", linewidth=1.0,
               label=f"full score, AUC {res['auc']:.2f}")
    ax.legend(frameon=False, fontsize=6.8, loc="lower right")
    ax.set_yticks(ys)
    ax.set_yticklabels([keys[i].replace("without ", "drop ") for i in order_k], fontsize=7)
    ax.set_xlim(0.6, 1.0)
    ax.set_xlabel("AUC after removing one item")
    ax.set_title("Ablation of the evidence score", fontsize=8.5)
    ax = axes[1]
    ax.hist(boot_auc, bins=30, color=PALE, edgecolor=INK, linewidth=0.4)
    ax.axvline(res["auc"], color=RED, linewidth=1.4)
    ax.axvline(res["auc_lo"], color=INK, linestyle=":", linewidth=0.8)
    ax.axvline(res["auc_hi"], color=INK, linestyle=":", linewidth=0.8)
    ax.set_xlabel("AUC of the score")
    ax.set_ylabel("Bootstrap draws")
    ax.set_title("Resampling the 47 entries", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig_robust.png")


def fig_corr():
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ALL_FEATURES)))
    ax.set_yticks(range(len(ALL_FEATURES)))
    short = {"n_img": "images", "story_len": "story", "n_head": "sections",
             "live_links": "links", "repo": "repo", "model": "model", "quant": "quant",
             "dataset": "dataset", "limits": "limits", "video": "video"}
    ax.set_xticklabels([short[k] for k in ALL_FEATURES], rotation=55, ha="right", fontsize=6.5)
    ax.set_yticklabels([short[k] for k in ALL_FEATURES], fontsize=6.5)
    for i in range(len(ALL_FEATURES)):
        for j in range(len(ALL_FEATURES)):
            v = corr.values[i, j]
            if i != j and abs(v) >= 0.30:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.6,
                        color="white" if abs(v) > 0.6 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("Spearman rho", fontsize=7)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_corr.png")


def fig_perentry():
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    d = df.sort_values(["event", "winner", "evidence"], ascending=[True, False, False]).reset_index(drop=True)
    xs = np.arange(len(d))
    ax.bar(xs, d.evidence, color=[RED if w else GREY for w in d.winner], width=0.78)
    split = (d.event == d.event.iloc[0]).sum()
    ax.axvline(split - 0.5, color=INK, linewidth=0.9)
    ax.text(split / 2 - 0.5, 5.35, "Event A", ha="center", fontsize=7.5)
    ax.text(split + (len(d) - split) / 2 - 0.5, 5.35, "Event B", ha="center", fontsize=7.5)
    ax.set_ylim(0, 5.8)
    ax.set_xlim(-0.8, len(d) - 0.2)
    ax.set_ylabel("Evidence score")
    ax.set_xlabel("Entries, grouped by event, winners first")
    ax.set_xticks([])
    ax.bar([], [], color=RED, label="Winner")
    ax.bar([], [], color=GREY, label="Did not win")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    save(fig, "fig_perentry.png")


fig_pipeline()
fig_images()
fig_story()
fig_props()
fig_forest()
fig_score()
fig_robust()
fig_corr()
fig_perentry()

# ------------------------------------------------------------- per-entry table
entries = []
for i, r in df.sort_values(["event", "winner", "evidence"], ascending=[True, False, False]).iterrows():
    entries.append({
        "id": f"E{len(entries) + 1:02d}",
        "event": r.event,
        "n_img": int(r.n_img),
        "story_len": int(r.story_len),
        "n_head": int(r.n_head),
        "live_links": int(r.live_links),
        "repo": int(r.repo),
        "video": int(r.video),
        "quant": int(r.quant),
        "dataset": int(r.dataset),
        "model": int(r.model),
        "limits": int(r.limits),
        "evidence": int(r.evidence),
        "winner": int(r.winner),
    })
res["entries"] = entries

# LaTeX appendix table, generated so the paper cannot drift from the data
import os
os.makedirs("tables", exist_ok=True)
lines = [
    "\\tabcap{tab:entries}{Every entry in the released table, in row order, with its ten features, "
    "its evidence score and its outcome. Project names are omitted here and kept in "
    "\\texttt{data.csv} so that the extraction can be checked against the public pages. "
    "A~=~gallery images, B~=~story characters, C~=~sections, D~=~outbound links.}",
    "{\\footnotesize",
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccccccccccc@{}}",
    "\\toprule",
    "Entry & Event & A & B & C & D & Repo & Video & Quant & Data & Model & Limits & Score & Won \\\\",
    "\\midrule",
]
for e in entries:
    lines.append(
        f"{e['id']} & {e['event'][-1]} & {e['n_img']} & {e['story_len']:,} & {e['n_head']} & {e['live_links']} & "
        f"{e['repo']} & {e['video']} & {e['quant']} & {e['dataset']} & {e['model']} & {e['limits']} & "
        f"{e['evidence']} & {'yes' if e['winner'] else 'no'} \\\\"
    )
lines += ["\\bottomrule", "\\end{tabular*}", "}", ""]
open("tables/entries.tex", "w").write("\n".join(lines))
res["entry_table_rows"] = len(entries)

json.dump(res, open("results.json", "w"), indent=1, sort_keys=True)

# ------------------------------------------------------------- printed summary
print("n =", res["n"], "winners =", res["n_win"], "events =", json.dumps(res["events"]))
print("survive Holm:", res["survive"], "of", res["n_tests"])
for k in ALL_FEATURES:
    d = desc[k]
    if d["kind"] == "count":
        print(f"  {LABELS[k]:28s} {d['med_w']:8.4g} ({d['q1_w']:.4g}-{d['q3_w']:.4g}) vs "
              f"{d['med_l']:8.4g} ({d['q1_l']:.4g}-{d['q3_l']:.4g})  p={d['p']:.4g} holm={d['p_holm']:.4g} "
              f"delta={effects[k]['cliffs_delta']:.2f} [{effects[k]['lo']:.2f},{effects[k]['hi']:.2f}] "
              f"ratio={effects[k]['ratio_med']:.2f}")
    else:
        print(f"  {LABELS[k]:28s} {d['prop_w']*100:5.0f}% vs {d['prop_l']*100:5.0f}%  p={d['p']:.4g} "
              f"holm={d['p_holm']:.4g} OR={effects[k]['or']:.2f} [{effects[k]['lo']:.2f},{effects[k]['hi']:.2f}]")
print("logistic:")
for r in res["logit"]:
    print(f"  {r['name']:14s} OR={r['or']:8.3g} [{r['lo']:.3g},{r['hi']:.3g}] p={r['p']:.3g}")
print("logit AUC", round(res["logit_auc"], 3), "LOO AUC", round(res["logit_loo_auc"], 3))
print("evidence", round(res["evidence_mean_w"], 2), "vs", round(res["evidence_mean_l"], 2),
      "p=", f"{res['evidence_p']:.3g}", "delta", round(res["evidence_cliffs"], 2))
print("AUC", round(res["auc"], 3), f"[{res['auc_lo']:.3f},{res['auc_hi']:.3f}]",
      "perm p =", res["auc_perm_p"])
print("by event", json.dumps(res["score_by_event"]))
print("ablations", json.dumps({k: round(v, 3) for k, v in ablations.items()}, indent=1))
print("transfer", json.dumps(transfer))
print("threshold range", round(res["threshold_auc_min"], 3), round(res["threshold_auc_max"], 3))
print("top corr", res["corr_top"])
