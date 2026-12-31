"""Analysis for "Winning Hackathon Submissions: a 99,647-entry audit".

Reads derived.csv and writes results.json plus every figure in figs/.
Every statistic quoted in the paper comes from this script; nothing is
hand-entered. Run:  python3 analysis.py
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
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK,
    "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK, "ytick.color": INK,
    "savefig.facecolor": "white", "figure.facecolor": "white",
})

COUNT_FEATURES = [
    ("n_img", "Gallery images"),
    ("story_len", "Story length (characters)"),
    ("num_tech_tags", "Technology tags"),
]
# team size is a property of the team, not of the page: it enters the joint
# model as a covariate and is kept out of the ten page-level tests.
BINARY_FEATURES = [
    ("repo_link", "Links a repository"),
    ("model_named", "Names a model"),
    ("quant_claim", "Quantitative claim"),
    ("dataset_named", "Mentions a dataset"),
    ("limits_stated", "States limitations"),
    ("video", "Demo video"),
    ("live_link", "Live link"),
]
ALL_FEATURES = [k for k, _ in COUNT_FEATURES] + [k for k, _ in BINARY_FEATURES]
LABELS = dict(COUNT_FEATURES + BINARY_FEATURES)

df = pd.read_csv("derived.csv", keep_default_na=False)
# integers are written without a decimal point, booleans as true/false,
# and missing values as empty fields
_INT = ["year", "team_size", "num_tech_tags", "n_img", "story_len",
        "description_word_count", "total_submissions", "num_prizes", "num_prizes_won"]
_BOOL = ["video", "repo_link", "live_link", "model_named", "quant_claim",
         "dataset_named", "limits_stated", "is_winner"]
for _c in _INT:
    df[_c] = pd.to_numeric(df[_c], errors="coerce")
for _c in _BOOL:
    df[_c] = df[_c].map(lambda v: 1 if str(v).lower() in ("true", "1", "1.0") else 0)
df["prize_pool_usd"] = pd.to_numeric(df.prize_pool_usd, errors="coerce")
df["is_winner"] = df.is_winner.astype(int)
df["ai_theme"] = df.theme.fillna("").str.contains("Machine Learning/AI").astype(int)
# story length is missing for 0.1% of rows; a missing length counts as no story
df["story_len"] = df.story_len.fillna(0)
W = df[df.is_winner == 1]
L = df[df.is_winner == 0]
res = {}

res["n"] = int(len(df))
res["n_win"] = int(len(W))
res["n_lose"] = int(len(L))
res["base_rate"] = float(df.is_winner.mean())
res["n_events"] = int(df.event_h.nunique())
res["years"] = [int(y) for y in sorted(df.year.dropna().unique())]
res["n_ai_theme"] = int(df.ai_theme.sum())
res["place_dist"] = {str(k): int(v) for k, v in df.place.value_counts().items()}
res["events"] = {
    str(e): {"n": int(len(g)), "n_win": int(g.is_winner.sum()),
             "rate": float(g.is_winner.mean())}
    for e, g in df.groupby("event_h")
}
res["by_year"] = {
    str(int(y)): {"n": int(len(g)), "n_win": int(g.is_winner.sum()),
                  "rate": float(g.is_winner.mean())}
    for y, g in df.groupby("year")
}

# ------------------------------------------------------------------ helpers


def auc(x, y):
    """Rank-based AUC: x scores, y binary labels."""
    x = np.asarray(x, float)
    y = np.asarray(y, int)
    r = stats.rankdata(x)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cliffs(x, y):
    """Cliff's delta from the Mann-Whitney U statistic (ties handled by midranks)."""
    u, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float(2 * u / (len(x) * len(y)) - 1)


def logit_fit(X, y, iters=60, ridge=1e-4):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ beta)))
        w = np.clip(p * (1 - p), 1e-9, None)
        H = X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-9:
            break
    p = 1 / (1 + np.exp(-(X @ beta)))
    w = np.clip(p * (1 - p), 1e-9, None)
    cov = np.linalg.inv(X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1]))
    return beta, np.sqrt(np.diag(cov))


rng = np.random.default_rng(20261231)

# ------------------------------------------------- descriptives and effects

desc, pvals = {}, {}
for k in [c for c, _ in COUNT_FEATURES]:
    u, p = stats.mannwhitneyu(W[k], L[k], alternative="two-sided")
    pvals[k] = p
    desc[k] = {
        "kind": "count",
        "med_w": float(W[k].median()), "med_l": float(L[k].median()),
        "q1_w": float(W[k].quantile(.25)), "q3_w": float(W[k].quantile(.75)),
        "q1_l": float(L[k].quantile(.25)), "q3_l": float(L[k].quantile(.75)),
        "mean_w": float(W[k].mean()), "mean_l": float(L[k].mean()),
        "max": float(df[k].max()), "u_stat": float(u), "p": float(p),
    }
for k in [c for c, _ in BINARY_FEATURES]:
    tab = [[int(W[k].sum()), int(len(W) - W[k].sum())],
           [int(L[k].sum()), int(len(L) - L[k].sum())]]
    odds, p = stats.fisher_exact(tab)
    a, b, c, d = tab[0][0] + .5, tab[0][1] + .5, tab[1][0] + .5, tab[1][1] + .5
    or_ha = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    pvals[k] = p
    desc[k] = {
        "kind": "binary", "prop_w": float(W[k].mean()), "prop_l": float(L[k].mean()),
        "n_w": int(W[k].sum()), "n_l": int(L[k].sum()),
        "or_haldane": float(or_ha),
        "or_lo": float(np.exp(np.log(or_ha) - 1.96 * se)),
        "or_hi": float(np.exp(np.log(or_ha) + 1.96 * se)),
        "p": float(p),
    }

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
res["n_survive"] = int(sum(v < .05 for v in adj.values()))
res["survive"] = [k for k in adj if adj[k] < .05]

# bootstrap intervals for the count effects (rank based, so affordable at n=1e5)
B = 400
effects = {}
for k in [c for c, _ in COUNT_FEATURES]:
    wv, lv = W[k].values.astype(float), L[k].values.astype(float)
    boot = []
    for _ in range(B):
        bw = rng.choice(wv, len(wv), replace=True)
        bl = rng.choice(lv, len(lv), replace=True)
        boot.append(cliffs(bw, bl))
    effects[k] = {
        "kind": "count", "cliffs_delta": cliffs(wv, lv),
        "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)),
        "ratio_med": float(W[k].median() / L[k].median()) if L[k].median() else None,
    }
for k in [c for c, _ in BINARY_FEATURES]:
    d = desc[k]
    effects[k] = {"kind": "binary", "or": d["or_haldane"], "lo": d["or_lo"], "hi": d["or_hi"],
                  "diff_pp": float((d["prop_w"] - d["prop_l"]) * 100)}
res["effects"] = effects

# ------------------------------------------------------------ evidence score
# Thresholds are round numbers near the medians of the winning group; the
# sweep below reports how much the choice matters.

TH = {"n_img": 5, "story_len": 6000, "num_tech_tags": 5}
items = {
    "images": (df.n_img >= TH["n_img"]).astype(int),
    "story": (df.story_len >= TH["story_len"]).astype(int),
    "tags": (df.num_tech_tags >= TH["num_tech_tags"]).astype(int),
    "model": df.model_named.astype(int),
    "repo": df.repo_link.astype(int),
}
df["evidence"] = sum(items.values())
W = df[df.is_winner == 1]
L = df[df.is_winner == 0]
res["score_thresholds"] = TH
res["evidence_mean_w"] = float(W.evidence.mean())
res["evidence_mean_l"] = float(L.evidence.mean())
res["evidence_med_w"] = float(W.evidence.median())
res["evidence_med_l"] = float(L.evidence.median())
u, p = stats.mannwhitneyu(W.evidence, L.evidence, alternative="two-sided")
res["evidence_p"] = float(p)
res["evidence_cliffs"] = cliffs(W.evidence.values, L.evidence.values)
res["auc"] = auc(df.evidence.values, df.is_winner.values)

boot_auc = []
for _ in range(B):
    idx = rng.integers(0, len(df), len(df))
    y = df.is_winner.values[idx]
    if 0 < y.sum() < len(y):
        boot_auc.append(auc(df.evidence.values[idx], y))
res["auc_lo"] = float(np.percentile(boot_auc, 2.5))
res["auc_hi"] = float(np.percentile(boot_auc, 97.5))
res["auc_boot_sd"] = float(np.std(boot_auc))

perm, P = 0, 1000
ev = df.evidence.values
for _ in range(P):
    y = rng.permutation(df.is_winner.values)
    if auc(ev, y) >= res["auc"] - 1e-12:
        perm += 1
res["auc_perm_p"] = float((perm + 1) / (P + 1))
res["auc_perm_n"] = P

res["score_by_event"] = {
    str(e): {"n": int(len(g)),
             "mean_w": float(g[g.is_winner == 1].evidence.mean()) if (g.is_winner == 1).any() else None,
             "mean_l": float(g[g.is_winner == 0].evidence.mean()) if (g.is_winner == 0).any() else None,
             "auc": auc(g.evidence.values, g.is_winner.values)}
    for e, g in df.groupby("event_h")
}
res["score_by_year"] = {
    str(int(y)): {"n": int(len(g)), "auc": auc(g.evidence.values, g.is_winner.values)}
    for y, g in df.groupby("year")
}
res["score_ai_theme"] = {
    "ai": {"n": int(df.ai_theme.sum()),
           "auc": auc(df[df.ai_theme == 1].evidence.values, df[df.ai_theme == 1].is_winner.values)},
    "other": {"n": int((1 - df.ai_theme).sum()),
              "auc": auc(df[df.ai_theme == 0].evidence.values, df[df.ai_theme == 0].is_winner.values)},
}

# ------------------------------------------------------------------ ablations
ablations = {}
for drop in items:
    s = sum(v for k, v in items.items() if k != drop)
    ablations["without " + drop] = auc(s.values, df.is_winner.values)
for k, v in items.items():
    ablations["only " + k] = auc(v.values, df.is_winner.values)
z = sum((df[c] - df[c].mean()) / df[c].std()
        for c in ["n_img", "story_len", "num_tech_tags", "model_named", "repo_link"]) / 5
ablations["standardised mean (no thresholds)"] = auc(z.values, df.is_winner.values)
surv = [k for k in ["n_img", "story_len", "num_tech_tags", "model_named", "repo_link"]
        if k in res["survive"]]
if surv:
    zs = sum((df[c] - df[c].mean()) / df[c].std() for c in surv) / len(surv)
    ablations["surviving features only (standardised)"] = auc(zs.values, df.is_winner.values)
res["ablations"] = ablations
res["ablation_survivors"] = surv

grid = {"images": ("n_img", [2, 3, 4, 5, 6, 8, 10]),
        "story": ("story_len", [3000, 4000, 5000, 6000, 8000, 10000, 14000]),
        "tags": ("num_tech_tags", [3, 4, 5, 6, 8, 10, 12])}
sens = {}
for label, (col, values) in grid.items():
    rows = []
    for t in values:
        s = df.evidence - (df[col] >= TH[col]).astype(int) + (df[col] >= t).astype(int)
        rows.append({"threshold": t, "auc": auc(s.values, df.is_winner.values)})
    sens[label] = rows
res["threshold_sensitivity"] = sens
all_aucs = [r["auc"] for rows in sens.values() for r in rows]
res["threshold_auc_min"] = float(min(all_aucs))
res["threshold_auc_max"] = float(max(all_aucs))

# ---------------------------------------------------------- joint model + CV
DESIGN = ["n_img", "story_len", "num_tech_tags", "model_named", "repo_link"]


def design(frame, mu=None, sd=None):
    X = [np.ones(len(frame))]
    for k in DESIGN:
        mu_k = df[k].mean() if mu is None else mu[k]
        sd_k = df[k].std() if sd is None else sd[k]
        X.append((frame[k].values - mu_k) / sd_k)
    X.append(frame.ai_theme.values.astype(float))
    return np.column_stack(X)


names = ["intercept", "images", "story length", "tags", "model named", "repo linked", "AI theme"]
beta, se = logit_fit(design(df), df.is_winner.values.astype(float))
res["logit"] = [{"name": n, "beta": float(b), "se": float(s), "or": float(np.exp(b)),
                 "lo": float(np.exp(b - 1.96 * s)), "hi": float(np.exp(b + 1.96 * s)),
                 "p": float(2 * (1 - stats.norm.cdf(abs(b / s))))}
                for n, b, s in zip(names, beta, se)]
p_hat = 1 / (1 + np.exp(-(design(df) @ beta)))
res["logit_auc"] = auc(p_hat, df.is_winner.values)

# grouped held-out: whole events are held out, never single rows, because a
# project page can appear under more than one event
events = np.array(sorted(df.event_h.unique()))
rng.shuffle(events)
folds = np.array_split(events, 10)
oof = np.zeros(len(df))
ev_idx = df.event_h.values
for f in folds:
    te = np.isin(ev_idx, f)
    if te.sum() == 0 or te.all():
        continue
    b, _ = logit_fit(design(df[~te]), df.is_winner.values[~te].astype(float))
    oof[te] = 1 / (1 + np.exp(-(design(df[te]) @ b)))
res["logit_holdout_auc"] = auc(oof, df.is_winner.values)
# within-event: does the pattern hold inside events, or only between them?
within = {}
for e, g in df.groupby("event_h"):
    if g.is_winner.nunique() == 2 and len(g) >= 20:
        within[str(e)] = auc(g.evidence.values, g.is_winner.values)
wa = np.array(list(within.values()))
res["within_event_n"] = int(len(wa))
res["within_event_auc_median"] = float(np.median(wa))
res["within_event_auc_q1"] = float(np.percentile(wa, 25))
res["within_event_auc_q3"] = float(np.percentile(wa, 75))
res["within_event_share_above_half"] = float((wa > .5).mean())
# event-centred features: strips out any between-event difference
ev_mu = df.groupby("event_h")[["n_img", "story_len", "num_tech_tags"]].transform("mean")
ev_sd = df.groupby("event_h")[["n_img", "story_len", "num_tech_tags"]].transform("std").replace(0, np.nan)
zc = sum(((df[c] - ev_mu[c]) / ev_sd[c]).fillna(0) for c in ["n_img", "story_len", "num_tech_tags"]) / 3
res["within_event_z_auc"] = auc(zc.values, df.is_winner.values)

# how the AUC moves with sample size (learning curve, fixed score)
sizes = [200, 500, 1000, 2000, 5000, 10000, 20000, 50000, len(df)]
curve = {"sizes": [], "rate": [], "lo": [], "hi": []}
for n_ in sizes:
    if n_ > len(df):
        continue
    vals = []
    for _ in range(60):
        idx = rng.choice(len(df), n_, replace=False)
        y = df.is_winner.values[idx]
        if 0 < y.sum() < len(y):
            vals.append(auc(df.evidence.values[idx], y))
    curve["sizes"].append(int(n_))
    curve["rate"].append(float(np.mean(vals)))
    curve["lo"].append(float(np.percentile(vals, 2.5)))
    curve["hi"].append(float(np.percentile(vals, 97.5)))
res["subsample"] = curve
res["holdout_folds"] = int(len(folds))
res["holdout_events_held"] = int(len(events))

# transfer: fit on one year band, score another
transfer = {}
for tr, te in [(list(range(2010, 2020)), list(range(2020, 2027))),
               (list(range(2020, 2027)), list(range(2010, 2020)))]:
    a = df[df.year.isin(tr)]
    b_ = df[df.year.isin(te)]
    if len(a) < 100 or len(b_) < 100:
        continue
    bb, _ = logit_fit(design(a), a.is_winner.values.astype(float))
    pr = 1 / (1 + np.exp(-(design(b_) @ bb)))
    transfer[f"{min(tr)}-{max(tr)} -> {min(te)}-{max(te)}"] = {
        "auc": auc(pr, b_.is_winner.values), "n": int(len(b_)),
        "acc": float(((pr > .5) == b_.is_winner.values).mean())}
res["transfer"] = transfer

corr = df[ALL_FEATURES].corr(method="spearman")
res["corr_top"] = sorted(
    [{"a": a, "b": b, "rho": float(corr.loc[a, b])}
     for i, a in enumerate(ALL_FEATURES) for b in ALL_FEATURES[i + 1:]],
    key=lambda r: -abs(r["rho"]))[:5]

# ---------------------------------------------------------------- figures


def save(fig, name):
    fig.savefig(f"figs/{name}", dpi=300, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.55))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.4); ax.axis("off")
    boxes = [
        (0.05, 1.35, 1.75, 1.05, "Public corpus\n99,647 pages\n4,915 events", PALE, INK),
        (2.10, 1.35, 1.75, 1.05, "Derived table:\ncounts and flags\nno prose, no names", PALE, INK),
        (4.15, 1.35, 1.85, 1.05, "10 page-level\nfeatures by rule\n(one pass)", RED, "white"),
        (6.30, 1.35, 1.75, 1.05, "Label from the\ncorpus: winner,\nplace", PALE, INK),
        (8.35, 1.35, 1.55, 1.05, "Tests, Holm,\nlogistic, score", PALE, INK),
    ]
    for x, y, w, h, text, fc, tc in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08",
                                    linewidth=1.0, edgecolor=INK, facecolor=fc))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6, color=tc)
    for x in [1.86, 3.91, 6.02, 8.11]:
        ax.add_patch(FancyArrowPatch((x, 1.87), (x + 0.20, 1.87), arrowstyle="-|>",
                                     mutation_scale=9, linewidth=1.0, color=INK))
    ax.text(5.0, 0.75, "every number in the paper regenerates from derived.csv and analysis.py",
            ha="center", fontsize=7.0, color=GREY)
    save(fig, "fig_pipeline.png")


def fig_images():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.35), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    bins = np.arange(0, 17) - .5
    ax.hist([L.n_img.clip(0, 16), W.n_img.clip(0, 16)], bins=bins, stacked=True,
            color=[GREY, RED], label=["Did not win", "Won"], density=True)
    ax.set_xlabel("Gallery images"); ax.set_ylabel("Density"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("distribution by outcome", fontsize=8)
    ax = axes[1]
    parts = [L.n_img.values, W.n_img.values]
    ax.boxplot(parts, widths=.5, showfliers=False, medianprops=dict(color=RED))
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Did not win", "Won"])
    ax.set_ylabel("Gallery images"); ax.set_title("median and spread", fontsize=8)
    save(fig, "fig_images.png")


def fig_story():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.35), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    bins = np.linspace(0, 20000, 41)
    ax.hist([L.story_len.clip(0, 20000), W.story_len.clip(0, 20000)], bins=bins, stacked=True,
            color=[GREY, RED], label=["Did not win", "Won"], density=True)
    ax.axvline(TH["story_len"], color=INK, linestyle="--", linewidth=1)
    ax.set_xlabel("Story length (characters)"); ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=8); ax.set_title("distribution by outcome", fontsize=8)
    ax = axes[1]
    ax.boxplot([L.story_len.values, W.story_len.values], widths=.5, showfliers=False,
               medianprops=dict(color=RED))
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Did not win", "Won"])
    ax.set_ylabel("Story length"); ax.set_title("median and spread", fontsize=8)
    save(fig, "fig_story.png")


def fig_props():
    keys = [k for k, _ in BINARY_FEATURES]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    x = np.arange(len(keys)); w = .38
    for i, (grp, col, lab) in enumerate([(L, GREY, "Did not win"), (W, RED, "Won")]):
        p = [grp[k].mean() for k in keys]
        se = [np.sqrt(max(v * (1 - v), 1e-12) / len(grp)) for v in p]
        ax.bar(x + (i - .5) * w, p, w, color=col, label=lab, yerr=1.96 * np.array(se),
               error_kw=dict(lw=.8, ecolor=INK))
    ax.set_xticks(x); ax.set_xticklabels([LABELS[k] for k in keys], rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Share of entries"); ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_props.png")


def fig_forest():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1], "wspace": .55})
    ax = axes[0]
    ks = [k for k, _ in COUNT_FEATURES]
    ys = np.arange(len(ks))
    ax.errorbar([effects[k]["cliffs_delta"] for k in ks], ys,
                xerr=[[effects[k]["cliffs_delta"] - effects[k]["lo"] for k in ks],
                      [effects[k]["hi"] - effects[k]["cliffs_delta"] for k in ks]],
                fmt="o", color=RED, ecolor=INK, capsize=3, ms=4)
    ax.axvline(0, color=GREY, linewidth=.8)
    ax.set_yticks(ys); ax.set_yticklabels([LABELS[k] for k in ks], fontsize=8)
    ax.set_xlabel("Cliff's delta"); ax.set_title("count features", fontsize=8)
    ax = axes[1]
    ks = [k for k, _ in BINARY_FEATURES]
    ys = np.arange(len(ks))
    ax.errorbar([effects[k]["or"] for k in ks], ys,
                xerr=[[effects[k]["or"] - max(effects[k]["lo"], 1e-2) for k in ks],
                      [effects[k]["hi"] - effects[k]["or"] for k in ks]],
                fmt="o", color=RED, ecolor=INK, capsize=3, ms=4)
    ax.axvline(1, color=GREY, linewidth=.8); ax.set_xscale("log")
    ax.set_yticks(ys); ax.set_yticklabels([LABELS[k] for k in ks], fontsize=8)
    ax.set_xlabel("Odds ratio (log scale)"); ax.set_title("flag features", fontsize=8)
    save(fig, "fig_forest.png")


def fig_score():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    vals = np.arange(0, 6)
    cw = [int((W.evidence == v).sum()) for v in vals]
    cl = [int((L.evidence == v).sum()) for v in vals]
    ax.bar(vals - .19, [c / len(L) for c in cl], .38, color=GREY, label="Did not win")
    ax.bar(vals + .19, [c / len(W) for c in cw], .38, color=RED, label="Won")
    ax.set_xlabel("Evidence score"); ax.set_ylabel("Share of group")
    ax.legend(frameon=False, fontsize=8); ax.set_xticks(vals)
    ax = axes[1]
    for name, sc, col in [("evidence score", df.evidence.values, RED),
                          ("joint model", p_hat, INK)]:
        order_ = np.argsort(-sc)
        y = df.is_winner.values[order_]
        tpr = np.cumsum(y) / y.sum()
        fpr = np.cumsum(1 - y) / (1 - y).sum()
        ax.plot(np.r_[0, fpr], np.r_[0, tpr], color=col, linewidth=1.2,
                label=f"{name} (AUC {auc(sc, df.is_winner.values):.3f})")
    ax.plot([0, 1], [0, 1], color=GREY, linewidth=.8, linestyle="--")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "fig_score.png")


def fig_robust():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    ax = axes[0]
    ks = list(ablations)
    ks = [k for k in ks if k.startswith("without")]
    ys = np.arange(len(ks))
    ax.barh(ys, [ablations[k] for k in ks], color=RED, height=.6)
    ax.axvline(res["auc"], color=INK, linestyle="--", linewidth=1)
    ax.set_yticks(ys); ax.set_yticklabels([k.replace("without ", "no ") for k in ks], fontsize=8)
    ax.set_xlim(.5, 1.0); ax.set_xlabel("AUC")
    ax = axes[1]
    ax.hist(boot_auc, bins=30, color=GREY)
    ax.axvline(res["auc"], color=RED, linewidth=1.2)
    ax.set_xlabel("Bootstrap AUC"); ax.set_ylabel("Resamples")
    save(fig, "fig_robust.png")


def fig_perentry():
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    yrs = sorted(df.year.dropna().unique())
    xs, ys, cs = [], [], []
    for i, y in enumerate(yrs):
        g = df[df.year == y]
        xs += list(rng.normal(i, .07, len(g))); ys += list(g.evidence + rng.normal(0, .05, len(g)))
        cs += list(g.is_winner.values)
    ax.scatter(xs, ys, s=1, c=[RED if c else GREY for c in cs], alpha=.25, linewidths=0)
    ax.set_xticks(range(len(yrs))); ax.set_xticklabels([str(int(y)) for y in yrs], fontsize=7)
    ax.set_ylabel("Evidence score"); ax.set_xlabel("Year")
    save(fig, "fig_perentry.png")


def fig_corr():
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ALL_FEATURES)))
    ax.set_xticklabels([LABELS[k] for k in ALL_FEATURES], rotation=60, ha="right", fontsize=6)
    ax.set_yticks(range(len(ALL_FEATURES)))
    ax.set_yticklabels([LABELS[k] for k in ALL_FEATURES], fontsize=6)
    for i in range(len(ALL_FEATURES)):
        for j in range(len(ALL_FEATURES)):
            v = corr.values[i, j]
            if abs(v) >= .30 and i != j:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5)
    fig.colorbar(im, fraction=.046, pad=.02)
    save(fig, "fig_corr.png")


fig_pipeline(); fig_images(); fig_story(); fig_props()
fig_forest(); fig_score(); fig_robust(); fig_perentry(); fig_corr()

# ---- fixed contract for downstream consumers (extra keys are harmless)
label_map = dict(LABELS)
label_map["repo_link"] = "links a repository"
label_map["model_named"] = "names a model"
label_map["quant_claim"] = "quantitative claim"
label_map["dataset_named"] = "mentions a dataset"
label_map["limits_stated"] = "states limitations"
label_map["video"] = "demo video"
label_map["live_link"] = "live link"
label_map["num_tech_tags"] = "technology tags"
label_map["story_len"] = "story length"
label_map["n_img"] = "gallery images"
effects_c = {}
for k in ALL_FEATURES:
    d = desc[k]
    effects_c[k] = {
        "label": label_map[k],
        "kind": "count" if d["kind"] == "count" else "flag",
        "w": d.get("med_w", d.get("prop_w")),
        "l": d.get("med_l", d.get("prop_l")),
        "p": float(pvals[k]), "holm": float(adj[k]),
        "or": float(d["or_haldane"]) if d["kind"] == "binary" else None,
        "effect": float(effects[k].get("cliffs_delta", effects[k].get("or"))),
        "lo": float(effects[k]["lo"]), "hi": float(effects[k]["hi"]),
        "ci": [float(effects[k]["lo"]), float(effects[k]["hi"])],
    }
survive_ordered = sorted(res["survive"], key=lambda k: -abs(effects[k].get("cliffs_delta", 1e3)))
res.update({
    "rate": float(df.is_winner.mean()),
    "effects": effects_c,
    "survive": survive_ordered,
    "logit_loo_auc": float(res.get("logit_holdout_auc", float("nan"))),
    "corpus": {
        "events": int(df.event_h.nunique()),
        "rate": float(df.is_winner.mean()),
        "by_year": [{"year": int(y), "n": int(len(g)), "rate": float(g.is_winner.mean())}
                    for y, g in df.groupby("year")],
        "subsample": res["subsample"],
        "years": res["years"],
        "place_dist": res["place_dist"],
    },
})
res["transfer"] = {k: float(v["auc"]) for k, v in res["transfer"].items()}
res["effects_detail"] = effects
with open("results.json", "w") as f:
    json.dump(res, f, indent=1, sort_keys=True)
print(json.dumps({k: res[k] for k in ["n", "n_win", "n_events", "auc", "auc_lo", "auc_hi",
                                      "n_survive", "survive", "logit_holdout_auc"]}, indent=1))
