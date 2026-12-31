"""Emit the paper's LaTeX tables from results.json.

Every table in paper.tex is written by this script, so a number cannot drift
between the table and the JSON. Run: python3 make_tables.py
"""

import json
import os

r = json.load(open("results.json"))
os.makedirs("tabs", exist_ok=True)

COUNT = ["n_img", "story_len", "num_tech_tags"]
FLAG = ["repo_link", "model_named", "quant_claim", "dataset_named",
        "limits_stated", "video", "live_link"]
NAME = {
    "n_img": "Gallery images", "story_len": "Story length (chars)",
    "num_tech_tags": "Technology tags",
    "repo_link": "Links a repository", "model_named": "Names a model",
    "quant_claim": "Quantitative claim", "dataset_named": "Mentions a dataset",
    "limits_stated": "States limitations", "video": "Demo video",
    "live_link": "Live link",
}


def f3(x):
    return f"{x:.3f}"


def pf(p):
    if p < 1e-4:
        e = int(f"{p:.0e}".split("e")[1])
        return f"$<10^{{{e}}}$"
    return f"{p:.3f}"


# ---------------------------------------------------------------- main table
rows = []
rows.append(r"\multicolumn{7}{@{}l}{\itshape Count features: median (IQR) with Cliff's $\delta$}\\")
for k in COUNT:
    d = r["desc"][k]
    e = r["effects_detail"][k]
    rows.append(
        f"{NAME[k]} & {d['med_w']:,.0f} ({d['q1_w']:,.0f}--{d['q3_w']:,.0f}) & "
        f"{d['med_l']:,.0f} ({d['q1_l']:,.0f}--{d['q3_l']:,.0f}) & "
        f"{e['cliffs_delta']:.3f} & {e['lo']:.3f} to {e['hi']:.3f} & "
        f"{pf(r['pvals'][k])} & {pf(r['holm'][k])} \\\\")
rows.append(r"\midrule")
rows.append(r"\multicolumn{7}{@{}l}{\itshape Flag features: share of entries with odds ratio}\\")
for k in FLAG:
    d = r["desc"][k]
    e = r["effects_detail"][k]
    rows.append(
        f"{NAME[k]} & {100 * d['prop_w']:.1f}\\% & {100 * d['prop_l']:.1f}\\% & "
        f"{d['or_haldane']:.2f} & {d['or_lo']:.2f} to {d['or_hi']:.2f} & "
        f"{pf(r['pvals'][k])} & {pf(r['holm'][k])} \\\\")
tab = r"""\begin{table*}[t]
\centering
\small
\caption{Page features by outcome, all %s entries. Counts are medians with
interquartile ranges and Cliff's $\delta$ with a percentile bootstrap interval
(400 resamples). Flags are the share of each group with the feature, with a
Fisher exact odds ratio and its 95\%% interval. The last column is the
Holm-adjusted $p$ over the family of ten tests. Read the effect sizes first:
at this sample size every $p$-value is small, and $p$ is not a measure of how
much a feature matters.}
\label{tab:main}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & Winners & Others & Effect & 95\%% interval & $p$ & $p$ (Holm) \\
 & ($n=%s$) & ($n=%s$) & & & & \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (f"{r['n']:,}", f"{r['n_win']:,}", f"{r['n_lose']:,}", "\n".join(rows))
open("tabs/tab_main.tex", "w").write(tab)

# ---------------------------------------------------------------- per year
yr = r["corpus"]["by_year"]
lines = []
for i in range(0, len(yr), 2):
    a = yr[i]
    left = f"{a['year']} & {a['n']:,} & {100 * a['rate']:.1f}\\%"
    if i + 1 < len(yr):
        b = yr[i + 1]
        left += f" & {b['year']} & {b['n']:,} & {100 * b['rate']:.1f}\\%"
    else:
        left += " & & & "
    lines.append(left + r" \\")
tab = r"""\begin{table}[t]
\centering
\small
\caption{The corpus by year. Every year from 2010 to 2026 is represented. The
winner rate falls in the two most recent years because several large events
had announced only a small share of their awards when the corpus was captured;
Section~\ref{sec:threats} treats this as a survivorship problem rather than a
trend.}
\label{tab:year}
\begin{tabular}{@{}lrr@{\hspace{1.6em}}lrr@{}}
\toprule
Year & Entries & Won & Year & Entries & Won \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(lines)
open("tabs/tab_year.tex", "w").write(tab)

# ---------------------------------------------------------------- ablation
ab = r["ablations"]
order = ["without images", "without story", "without tags", "without model",
         "without repo", "only images", "only story", "only tags", "only model",
         "only repo", "standardised mean (no thresholds)",
         "surviving features only (standardised)"]
pretty = {
    "without images": "Score without gallery images", "without story": "Score without story length",
    "without tags": "Score without technology tags", "without model": "Score without model named",
    "without repo": "Score without repository link",
    "only images": "Gallery images alone", "only story": "Story length alone",
    "only tags": "Technology tags alone", "only model": "Model named alone",
    "only repo": "Repository link alone",
    "standardised mean (no thresholds)": "Standardised mean, no thresholds",
    "surviving features only (standardised)": "Surviving features, standardised",
}
lines = []
for k in order:
    if k not in ab:
        continue
    if k.startswith("only") and order.index(k) == order.index("only images"):
        lines.append(r"\midrule")
    if k.startswith("standardised"):
        if order.index(k) == order.index("standardised mean (no thresholds)"):
            lines.append(r"\midrule")
    lines.append(f"{pretty[k]} & {ab[k]:.3f} \\\\")
tab = r"""\begin{table}[t]
\centering
\small
\caption{Ablation of the evidence score. The full score ranks the pooled
population at AUC %.3f. Upper block: one item removed. Middle block: one item
alone. Lower block: two threshold-free alternatives. No combination recovers
the discrimination the pilot reported.}
\label{tab:ablation}
\begin{tabular}{@{}lc@{}}
\toprule
Score & AUC \\
\midrule
Full score (five items) & %.3f \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (r["auc"], r["auc"], "\n".join(lines))
open("tabs/tab_ablation.tex", "w").write(tab)

# ---------------------------------------------------------------- threshold
th = r["threshold_sensitivity"]
blocks = []
for label, key, fmt in [("Gallery images", "images", "%d"), ("Story length", "story", "%s"),
                        ("Technology tags", "tags", "%d")]:
    vals = th[key]
    hdr = " & ".join((fmt % v["threshold"]) if fmt == "%d" else f"{v['threshold']:,}" for v in vals)
    num = " & ".join(f"{v['auc']:.3f}" for v in vals)
    blocks.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\itshape {label}}}\\\\\n{hdr} \\\\\n{num} \\\\")
tab = r"""\begin{table}[t]
\centering
\small
\caption{Threshold sensitivity. Each row moves one threshold and holds the
other four items fixed. Across the whole grid the pooled AUC stays between
%.3f and %.3f, so no threshold choice is doing the work: the score is flat
because the association is weak, not because the cut points are wrong.}
\label{tab:threshold}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (r["threshold_auc_min"], r["threshold_auc_max"], "\n".join(blocks))
open("tabs/tab_threshold.tex", "w").write(tab)

# ---------------------------------------------------------------- transfer
lines = []
for k, v in r["transfer"].items():
    lines.append(f"Fitted on {k.split('->')[0].strip()} & Scored on {k.split('->')[1].strip()} & {v:.3f} \\\\")
tab = r"""\begin{table}[t]
\centering
\small
\caption{Transfer across time. The joint model is fitted on one band of years
and scored on the other. Both directions land close to the pooled result,
which is what a small and stable association looks like.}
\label{tab:transfer}
\begin{tabular}{@{}llc@{}}
\toprule
Training band & Scoring band & AUC \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(lines)
open("tabs/tab_transfer.tex", "w").write(tab)

# ---------------------------------------------------------------- logit
lines = []
for x in r["logit"]:
    nm = x["name"]
    if nm == "intercept":
        continue
    nm = {"images": "Gallery images", "story length": "Story length",
          "tags": "Technology tags", "model named": "Names a model",
          "repo linked": "Links a repository", "AI theme": "AI-themed event"}.get(nm, nm)
    lines.append(f"{nm} & {x['or']:.2f} & {x['lo']:.2f}--{x['hi']:.2f} \\\\")
tab = r"""\begin{table}[t]
\centering
\small
\caption{Logistic regression of the winner label on the standardised features
plus an indicator for AI-themed events. In-sample AUC %.3f; grouped held-out
AUC %.3f with whole events held out across ten folds. The estimates are
precise enough to read, and every one of them is small.}
\label{tab:logit}
\begin{tabular}{@{}lcc@{}}
\toprule
Feature & OR & 95\%% CI \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (r["logit_auc"], r["logit_loo_auc"], "\n".join(lines))
open("tabs/tab_logit.tex", "w").write(tab)

print("wrote", sorted(os.listdir("tabs")))
