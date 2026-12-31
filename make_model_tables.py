"""Emit the model tables and the model figure from model_results*.json."""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RED, GREY, INK, PALE = "#a8330d", "#b9b3a4", "#1b1b1b", "#efece5"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.color": INK, "ytick.color": INK,
                     "savefig.facecolor": "white", "figure.facecolor": "white"})

core = json.load(open("model_results.json"))
rub = json.load(open("model_results_rubric.json"))
emb = json.load(open("model_results_emb.json"))

rows = [("Ten-flag evidence score", core["score_baseline"]["auc"],
         core["score_baseline"]["within_event"]["median"], None)]
for r in core["models"]:
    rows.append((r["name"], r["auc"], r["within_event"]["median"], r["n_features"]))
w = core["within_event_model"]
rows.append(("within-event standardised, logistic", w["auc"],
             w["within_event"]["median"], 12))
leak = rub["models"][0]
rows.append(("page + event + rubric (excluded)", leak["auc"],
             leak["within_event"]["median"], leak["n_features"]))

lines = []
for name, a, we, k in rows:
    kk = "score" if k is None else str(k)
    lines.append(f"{name} & {kk} & {a:.3f} & {we:.3f} \\\\")

tab = r"""\begin{table*}[t]
\centering
\small
\caption{Models, all scored by event-grouped cross-validation with whole
events held out. The pooled AUC is computed on out-of-fold predictions over
all rows; the within-event column is the median AUC inside events that
contain both classes and at least twenty rows. The last row is the model with
the corpus's rubric columns, reported to show why they were dropped rather
than as a result.}
\label{tab:models}
\begin{tabular}{@{}lrcr@{}}
\toprule
Model & Features & Pooled AUC & Within-event \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % "\n".join(lines)
open("tabs/tab_models.tex", "w").write(tab)

imp = [r for r in core["importance"] if r["drop"] > 0.0005][:8]
lines = [f"{r['feature'].replace('_', ' ')} & {r['drop']:.4f} \\\\" for r in imp]
tab = r"""\begin{table}[t]
\centering
\small
\caption{Permutation importance in the page-plus-event gradient-boosting
model: the fall in AUC on a held-out fold when one column is shuffled. Only
four columns move the number by more than a thousandth, and all four are page
features.}
\label{tab:importance}
\begin{tabular}{@{}lc@{}}
\toprule
Column & Drop in AUC \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(lines)
open("tabs/tab_importance.tex", "w").write(tab)

fig, ax = plt.subplots(figsize=(7.2, 3.2))
names = [r[0] for r in rows]
pooled = [r[1] for r in rows]
within = [r[2] for r in rows]
y = np.arange(len(rows))[::-1]
ax.barh(y + .17, pooled, .32, color=RED, label="pooled AUC")
ax.barh(y - .17, within, .32, color=GREY, label="within-event median AUC")
ax.axvline(.5, color=INK, linewidth=.8, linestyle="--")
for i, (a, b) in enumerate(zip(pooled, within)):
    yy = y[i]
    ax.text(a + .006, yy + .17, f"{a:.3f}", va="center", fontsize=6.2)
    ax.text(b + .006, yy - .17, f"{b:.3f}", va="center", fontsize=6.2, color="#5a5648")
ax.set_yticks(y)
ax.set_yticklabels([n.replace(" (excluded)", "\n(excluded)") for n in names], fontsize=6.8)
ax.set_xlim(.45, 1.09)
ax.set_xlabel("Area under the ROC curve")
ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.16))
fig.savefig("figs/fig_models.png", dpi=300, bbox_inches="tight", pad_inches=.02)
print("wrote tabs/tab_models.tex, tabs/tab_importance.tex, figs/fig_models.png")
