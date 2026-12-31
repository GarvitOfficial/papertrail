"""Model search for "What Predicts a Winning Hackathon Submission?".

Trains on the full published feature set with event-grouped cross-validation
(whole events held out), compares against the ten-flag evidence score, and
reports both a pooled AUC and the within-event ranking result.

Run: python3 model.py  ->  model_results.json
"""

import json
import numpy as np
import pandas as pd
import sys
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from scipy import stats

rng = np.random.default_rng(7)
SRC = "alpha_features.parquet"

NUM = ["description_word_count", "description_has_problem_statement",
       "description_has_how_we_built_it", "description_has_whats_next",
       "num_tech_tags", "team_size", "has_demo_video", "has_github_link",
       "has_live_demo_link", "num_images_in_submission", "submission_text_length",
       "is_winner", "num_prizes_won", "host_type", "duration_hours",
       "total_submissions", "total_participants_approx", "prize_pool_usd",
       "num_prizes", "num_general_prizes", "num_track_prizes", "num_sponsor_prizes",
       "_year", "B02_problem_clarity_score", "B03_problem_one_sentence_explainable",
       "B04_pain_point_universality_score", "B06_existing_solution_awareness",
       "B07_is_tech_for_tech_sake", "B08_theme_alignment_score", "B09_novelty_score",
       "D03_storytelling_score", "D04_before_after_contrast", "D05_wow_factor_score",
       "D06_submission_quality_score", "F02_social_value_signal", "F03_memorability_score",
       "H01_feasibility_score", "H02_market_potential_score", "I01_criteria_alignment",
       "B10_hype_alignment", "C02_tech_categories", "C03_has_ml_ai", "C04_has_hardware",
       "I03_submission_completeness", "J02_competition_density", "judge_count",
       "judge_industry_pct", "judge_academic_pct", "judge_vc_pct", "judge_founder_pct",
       "G02_team_skill_breadth", "G03_description_sections", "G04_storytelling_score",
       "G05_before_after", "G06_pitch_structure", "G07_scope_ambition",
       "G08_members_with_profile", "G06_team_repeat_collaboration",
       "G07_team_skill_breadth_members", "IX_hype_x_tech", "IX_tech_x_demo",
       "IX_completeness_x_images", "IX_team_x_scope", "IX_storytelling_x_pitch",
       "WE_tech_rank", "WE_images_rank", "WE_team_size_rank", "WE_completeness_rank",
       "WE_scope_rank", "WE_desc_length_rank"]
NUM += [f"emb_{i}" for i in range(20)]
d = pd.read_parquet(SRC, columns=NUM + ["event_id", "source_url", "format", "theme"])
d = d.drop_duplicates(subset=["source_url"]).reset_index(drop=True)
for c in d.columns:
    if d[c].dtype == "float64":
        d[c] = d[c].astype("float32")
# drop any column with no observed value: it carries nothing and only warns
d = d.drop(columns=[c for c in d.columns if d[c].isna().all()])
y = d.is_winner.astype(int).values
groups = d.event_id.astype(str).values

# ------------------------------------------------------------------ columns
LEAK = ("prize", "win", "label", "likes", "comments", "scrape", "ann",
        "url", "name", "title", "tagline", "description", "judge", "team_max_win")
PAGE = ["num_tech_tags", "team_size", "has_demo_video", "has_github_link",
        "has_live_demo_link", "num_images_in_submission", "submission_text_length",
        "description_word_count", "description_has_problem_statement",
        "description_has_how_we_built_it", "description_has_whats_next"]
EVENT = ["total_submissions", "total_participants_approx", "prize_pool_usd", "num_prizes",
         "num_general_prizes", "num_track_prizes", "num_sponsor_prizes", "duration_hours",
         "_year", "host_type", "format", "theme", "judge_count", "judge_industry_pct",
         "judge_academic_pct", "judge_vc_pct", "judge_founder_pct"]
RUBRIC = ["B02_problem_clarity_score", "B03_problem_one_sentence_explainable",
          "B04_pain_point_universality_score", "B06_existing_solution_awareness",
          "B07_is_tech_for_tech_sake", "B08_theme_alignment_score", "B09_novelty_score",
          "D03_storytelling_score", "D04_before_after_contrast", "D05_wow_factor_score",
          "D06_submission_quality_score", "F02_social_value_signal", "F03_memorability_score",
          "H01_feasibility_score", "H02_market_potential_score", "I01_criteria_alignment",
          "B10_hype_alignment", "C02_tech_categories", "C03_has_ml_ai", "C04_has_hardware",
          "I03_submission_completeness", "J02_competition_density",
          "G02_team_skill_breadth", "G03_description_sections", "G04_storytelling_score",
          "G05_before_after", "G06_pitch_structure", "G07_scope_ambition",
          "G08_members_with_profile", "G06_team_repeat_collaboration",
          "G07_team_skill_breadth_members", "IX_hype_x_tech", "IX_tech_x_demo",
          "IX_completeness_x_images", "IX_team_x_scope", "IX_storytelling_x_pitch",
          "WE_tech_rank", "WE_images_rank", "WE_team_size_rank", "WE_completeness_rank",
          "WE_scope_rank", "WE_desc_length_rank"]
EMB = [f"emb_{i}" for i in range(20)]

for lst in (PAGE, EVENT, RUBRIC, EMB):
    lst[:] = [c for c in lst if c in d.columns]

INTER = ["team_x_tags"]
d["team_x_tags"] = d.team_size.fillna(0) * d.num_tech_tags.fillna(0)

CAT = [c for c in ("format", "theme") if c in d.columns]


def matrix(cols):
    X = d[cols].copy()
    for c in cols:
        if X[c].dtype == object:
            X[c] = X[c].astype("category").cat.codes
    return X.astype(float)


def score_baseline():
    ev = ((d.n_img if "n_img" in d else d.num_images_in_submission) >= 5).astype(int) \
        + (d.submission_text_length.fillna(0) >= 6000).astype(int) \
        + (d.num_tech_tags.fillna(0) >= 5).astype(int) \
        + d.model_named.astype(int) if "model_named" in d else None
    return ev


def auc(x, yy):
    x = np.asarray(x, float); yy = np.asarray(yy, int)
    r = stats.rankdata(x); n1 = yy.sum(); n0 = len(yy) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_ci(x, yy, B=400):
    vals = []
    n = len(yy)
    for _ in range(B):
        idx = rng.integers(0, n, n)
        a = auc(x[idx], yy[idx])
        if not np.isnan(a):
            vals.append(a)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def within_event(x, yy, g, min_rows=20):
    out = []
    for ev in pd.unique(g):
        m = g == ev
        if m.sum() >= min_rows and len(np.unique(yy[m])) == 2:
            a = auc(x[m], yy[m])
            if not np.isnan(a):
                out.append(a)
    out = np.array(out)
    return {"n_events": int(len(out)), "median": float(np.median(out)),
            "q1": float(np.percentile(out, 25)), "q3": float(np.percentile(out, 75)),
            "share_above_half": float((out > .5).mean())}


def run(cols, model, name):
    X = matrix(cols).values
    gkf = GroupKFold(n_splits=5)
    oof = np.full(len(y), np.nan)
    fold_auc = []
    for tr, te in gkf.split(X, y, groups):
        m = model()
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(oof)
    a = auc(oof[ok], y[ok])
    lo, hi = boot_ci(oof[ok], y[ok])
    we = within_event(oof[ok], y[ok], groups[ok])
    for tr, te in gkf.split(X, y, groups):
        fold_auc.append(auc(oof[te], y[te]))
    return {"name": name, "n_features": len(cols), "auc": a, "lo": lo, "hi": hi,
            "fold_auc": [float(x) for x in fold_auc],
            "within_event": we}


def logistic():
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=2000, C=1.0))])


def gbm():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                          max_leaf_nodes=31, l2_regularization=1.0,
                                          random_state=7)


res = {"n": int(len(d)), "n_win": int(y.sum()), "events": int(len(pd.unique(groups)))}

# the pilot-style score, for reference, from the released derived table
dv = pd.read_csv("derived.csv", usecols=["source_url", "n_img", "story_len",
                                        "num_tech_tags", "model_named", "repo_link"])
d = d.merge(dv, on="source_url", how="left", suffixes=("", "_dv"))
for c in ("n_img", "story_len", "num_tech_tags", "model_named", "repo_link"):
    d[c] = d[c].fillna(0)
if "model_named" in d:
    sc = ((d.n_img >= 5).astype(int)
          + (d.story_len >= 6000).astype(int)
          + (d.num_tech_tags >= 5).astype(int)
          + d.model_named.astype(int) + d.repo_link.astype(int))
    res["score_baseline"] = {"auc": auc(sc.values, y),
                             "within_event": within_event(sc.values, y, groups)}

PAGE_I = PAGE + INTER
PAGE_I = [c for c in PAGE_I if c in d.columns]
EVENT = [c for c in EVENT if c in d.columns]
RUBRIC = [c for c in RUBRIC if c in d.columns]
EMB = [c for c in EMB if c in d.columns]
stage = sys.argv[1] if len(sys.argv) > 1 else "core"
res["models"] = []
if stage == "core":
    res["models"].append(run(PAGE_I, logistic, "page features, logistic"))
    res["models"].append(run(PAGE_I, gbm, "page features, gradient boosting"))
    res["models"].append(run(PAGE_I + EVENT, logistic, "page + event, logistic"))
    res["models"].append(run(PAGE_I + EVENT, gbm, "page + event, gradient boosting"))
elif stage == "rubric":
    res["models"].append(run(PAGE_I + EVENT + RUBRIC, gbm, "page + event + rubric, gradient boosting"))
else:
    res["models"].append(run(PAGE_I + EVENT + RUBRIC + EMB, gbm, "all numeric + embeddings, gradient boosting"))

# within-event formulation: standardise features inside each event, then rank
Xe = d[PAGE_I].copy()
for c in PAGE_I:
    Xe[c] = Xe[c].astype(float)
mu = Xe.groupby(groups).transform("mean")
sd = Xe.groupby(groups).transform("std").replace(0, np.nan)
Z = ((Xe - mu) / sd).fillna(0).values
oof = np.full(len(y), np.nan)
gkf = GroupKFold(n_splits=5)
for tr, te in gkf.split(Z, y, groups):
    m = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                  ("lr", LogisticRegression(max_iter=2000))])
    m.fit(Z[tr], y[tr])
    oof[te] = m.predict_proba(Z[te])[:, 1]
ok = ~np.isnan(oof)
res["within_event_model"] = {"auc": auc(oof[ok], y[ok]),
                             "lo": boot_ci(oof[ok], y[ok])[0],
                             "hi": boot_ci(oof[ok], y[ok])[1],
                             "within_event": within_event(oof[ok], y[ok], groups[ok])}

# which features the model leans on: permutation importance on the page+event GBM
X = matrix(PAGE_I + EVENT).values
tr, te = next(GroupKFold(n_splits=5).split(X, y, groups))
te = te[:4000]
m = gbm(); m.fit(X[tr], y[tr])
base = auc(m.predict_proba(X[te])[:, 1], y[te])
imp = []
for i, c in enumerate(PAGE_I + EVENT):
    Xp = X[te].copy(); Xp[:, i] = rng.permutation(Xp[:, i])
    imp.append((c, base - auc(m.predict_proba(Xp)[:, 1], y[te])))
res["importance"] = sorted([{"feature": c, "drop": float(v)} for c, v in imp],
                           key=lambda r: -r["drop"])[:15]

fn = {"core": "model_results.json", "rubric": "model_results_rubric.json", "emb": "model_results_emb.json"}[stage]
json.dump(res, open(fn, "w"), indent=1, sort_keys=True)
print(f"n={res['n']:,} wins={res['n_win']:,} events={res['events']:,}")
print(f"score baseline AUC {res['score_baseline']['auc']:.3f} "
      f"within {res['score_baseline']['within_event']['median']:.3f}")
for r in res["models"]:
    print(f"{r['name']:46s} k={r['n_features']:3d} AUC {r['auc']:.3f} "
          f"({r['lo']:.3f}-{r['hi']:.3f}) within {r['within_event']['median']:.3f} "
          f"share>.5 {r['within_event']['share_above_half']:.3f}")
w = res["within_event_model"]
print(f"{'within-event standardised, logistic':46s} k={len(PAGE_I):3d} AUC {w['auc']:.3f} "
      f"({w['lo']:.3f}-{w['hi']:.3f}) within {w['within_event']['median']:.3f} "
      f"share>.5 {w['within_event']['share_above_half']:.3f}")
print("top importance:", [(r["feature"], round(r["drop"], 4)) for r in res["importance"][:10]])
