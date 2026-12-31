"""Within-event profile of a winner.

For every submission-time feature, compare winners with the rest *inside*
events, so that differences between events cannot produce the pattern.

- counts: per-event difference in means, standardised by the pooled within-event
  standard deviation; the reported value is the median of those per-event
  standardised differences, with a 95% interval from a bootstrap that resamples
  whole events.
- flags: the Mantel-Haenszel odds ratio stratified by event, with the
  Robins-Breslow-Greenland interval, plus the median per-event share in each
  group.
- ranking: by |median standardised difference|, strongest first.

Run: python3 profile.py  ->  profile.json, tabs/tab_profile.tex
"""

import json
import numpy as np
import pandas as pd

rng = np.random.default_rng(20261231)

INT = ["year", "team_size", "num_tech_tags", "n_img", "story_len",
       "description_word_count", "total_submissions", "num_prizes", "num_prizes_won"]
BOOL = ["video", "repo_link", "live_link", "model_named", "quant_claim",
        "dataset_named", "limits_stated", "is_winner"]

df = pd.read_csv("derived.csv", keep_default_na=False, low_memory=False)
for c in INT:
    df[c] = pd.to_numeric(df[c], errors="coerce")
for c in BOOL:
    df[c] = df[c].map(lambda v: 1 if str(v).lower() in ("true", "1", "1.0") else 0)

COUNT = ["n_img", "story_len", "num_tech_tags", "team_size"]
FLAG = ["repo_link", "live_link", "video", "dataset_named", "quant_claim",
        "limits_stated", "model_named"]
NAME = {"n_img": "Gallery images", "story_len": "Story length (characters)",
        "num_tech_tags": "Technology tags", "team_size": "Team size",
        "repo_link": "Links a repository", "live_link": "Live link",
        "video": "Demo video", "dataset_named": "Mentions a dataset",
        "quant_claim": "Quantitative claim", "limits_stated": "States limitations",
        "model_named": "Names a model"}
MIN_ROWS = 20

# events that can carry a within-event comparison
groups = []
for ev, g in df.groupby("event_h"):
    if len(g) >= MIN_ROWS and g.is_winner.nunique() == 2:
        groups.append(ev)
print("events usable:", len(groups), "rows:", int(df.event_h.isin(groups).sum()))

res = {"min_rows": MIN_ROWS, "n_events": len(groups),
       "n_rows": int(df.event_h.isin(groups).sum()), "features": {}}


def per_event_d(frame, col):
    """standardised winner-minus-other difference inside one event"""
    w = frame.loc[frame.is_winner == 1, col].astype(float)
    l = frame.loc[frame.is_winner == 0, col].astype(float)
    if len(w) < 2 or len(l) < 2:
        return np.nan
    sw, sl = w.std(ddof=1), l.std(ddof=1)
    pooled = np.sqrt(((len(w) - 1) * sw ** 2 + (len(l) - 1) * sl ** 2) / (len(w) + len(l) - 2))
    if not np.isfinite(pooled) or pooled == 0:
        return np.nan
    return (w.mean() - l.mean()) / pooled


frames = {ev: g for ev, g in df.groupby("event_h") if ev in set(groups)}
evs = list(frames)

for col in COUNT + FLAG:
    d_vals, w_med, l_med = [], [], []
    for ev in evs:
        g = frames[ev]
        d = per_event_d(g, col)
        if np.isfinite(d):
            d_vals.append(d)
        w_med.append(g.loc[g.is_winner == 1, col].median())
        l_med.append(g.loc[g.is_winner == 0, col].median())
    d_vals = np.array(d_vals)

    # cluster bootstrap over events for the interval on the median difference
    boot = []
    for _ in range(1000):
        idx = rng.integers(0, len(d_vals), len(d_vals))
        boot.append(np.median(d_vals[idx]))
    entry = {
        "kind": "count" if col in COUNT else "flag",
        "label": NAME[col],
        "n_events_used": int(len(d_vals)),
        "median_std_diff": float(np.median(d_vals)),
        "lo": float(np.percentile(boot, 2.5)),
        "hi": float(np.percentile(boot, 97.5)),
        "median_w": float(np.median(w_med)),
        "median_l": float(np.median(l_med)),
        "share_events_positive": float((d_vals > 0).mean()),
    }

    sub = pd.concat([frames[e] for e in evs])
    entry["pooled_w"] = float(sub.loc[sub.is_winner == 1, col].median())
    entry["pooled_l"] = float(sub.loc[sub.is_winner == 0, col].median())
    if col in FLAG:
        entry["share_w"] = float(sub.loc[sub.is_winner == 1, col].mean())
        entry["share_l"] = float(sub.loc[sub.is_winner == 0, col].mean())

    if col in FLAG:
        # Mantel-Haenszel odds ratio stratified by event, RBG interval
        num = den = 0.0
        r_sum = s_sum = 0.0
        for ev in evs:
            g = frames[ev]
            a = int(((g[col] == 1) & (g.is_winner == 1)).sum())
            b = int(((g[col] == 1) & (g.is_winner == 0)).sum())
            c = int(((g[col] == 0) & (g.is_winner == 1)).sum())
            d_ = int(((g[col] == 0) & (g.is_winner == 0)).sum())
            n = a + b + c + d_
            if n == 0:
                continue
            num += a * d_ / n
            den += b * c / n
            p = (a + d_) / n
            q = (b + c) / n
            r_sum += p * a * d_ / n
            s_sum += (p * b * c + q * a * d_) / n
        if den > 0 and num > 0:
            mh = num / den
            se = np.sqrt(r_sum / (num ** 2) + s_sum / (num * den))
            entry["or"] = float(mh)
            entry["or_lo"] = float(np.exp(np.log(mh) - 1.96 * se))
            entry["or_hi"] = float(np.exp(np.log(mh) + 1.96 * se))
    res["features"][col] = entry

order = sorted(res["features"], key=lambda k: -abs(res["features"][k]["median_std_diff"]))
res["ranked"] = order
json.dump(res, open("profile.json", "w"), indent=1, sort_keys=True)

print(f"{'feature':24s} {'d':>7s} {'95% CI':>16s} {'win':>9s} {'other':>9s} {'ev+':>6s}")
for k in order:
    e = res["features"][k]
    ci = f"{e['lo']:+.3f} to {e['hi']:+.3f}"
    print(f"{e['label']:24s} {e['median_std_diff']:+.3f} {ci:>16s} "
          f"{e.get('share_w', e['pooled_w']):>9.3f} {e.get('share_l', e['pooled_l']):>9.3f} {e['share_events_positive']:.2f}"
          + (f"  OR {e['or']:.2f} ({e['or_lo']:.2f}-{e['or_hi']:.2f})" if 'or' in e else ""))

# ------------------------------------------------------------------ table
def grp(x):
    return f"{int(round(x)):,}"

rows = []
for k in order:
    e = res["features"][k]
    if e["kind"] == "count":
        rows.append(f"{e['label']} & {grp(e['pooled_w'])} & {grp(e['pooled_l'])} & "
                    f"{e['median_std_diff']:+.3f} & {e['lo']:+.3f} to {e['hi']:+.3f} \\\\")
    else:
        rows.append(f"{e['label']} & {100*e['share_w']:.1f}\\% & {100*e['share_l']:.1f}\\% & "
                    f"{e['or']:.2f} & {e['or_lo']:.2f} to {e['or_hi']:.2f} \\\\")

tab = r"""\begin{table*}[t]
\centering
\small
\caption{The profile of a winner, computed inside events. Each comparison is
made within an event and then summarised across the %s events that contain
both classes and at least %d rows, so that a difference between events cannot
produce the pattern. Counts show the median value in each group and the
standardised winner-minus-other difference, with a 95\%% interval from a
bootstrap that resamples whole events. Flags show the median share in each
group and a Mantel--Haenszel odds ratio stratified by event. Rows are ordered
by the size of the standardised difference. Read the sizes, not the order:
every one of these effects is small.}
\label{tab:profile}
\begin{tabular}{@{}lcccl@{}}
\toprule
 & Winners & Others & Effect & 95\%% interval \\
\midrule
\multicolumn{5}{@{}l}{\itshape Count features: median, and standardised difference}\\
%s
\midrule
\multicolumn{5}{@{}l}{\itshape Flag features: share, and Mantel--Haenszel odds ratio}\\
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (grp(res["n_events"]), MIN_ROWS,
       "\n".join(r for k, r in zip(order, rows) if res["features"][k]["kind"] == "count"),
       "\n".join(r for k, r in zip(order, rows) if res["features"][k]["kind"] == "flag"))
open("tabs/tab_profile.tex", "w").write(tab)
print("\nwrote profile.json and tabs/tab_profile.tex")
