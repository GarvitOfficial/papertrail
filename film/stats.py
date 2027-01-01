"""Every number the film draws.

Reads results_final.json (the analysis of the 99,647-entry corpus) and pilot.json (the
archived 47-entry pilot), and exposes one dict, S, in the shape the scenes expect. Nothing
here is typed by hand, so a rerun of the analysis moves the film with it.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results_final.json")))
P = json.load(open(os.path.join(HERE, "pilot.json")))
PAT = json.load(open(os.path.join(HERE, "pattern.json")))

# The within-event pattern, ranked. Size bars are normalised inside their own family, so a
# standardised difference and an odds ratio are never drawn on one scale.
_prows = [dict(r) for r in PAT["rows"]]
_max_d = max([r["d"] for r in _prows if r["kind"] == "count"] or [1])
_max_or = max([r["or"] for r in _prows if r["kind"] == "flag"] or [2])
for _r in _prows:
    _r["_size"] = (_r["d"] / _max_d if _r["kind"] == "count"
                   else (_r["or"] - 1) / (_max_or - 1))


def _by_year(block):
    """corpus.by_year arrives as a list of {year, n, rate} dicts."""
    out = []
    for row in block:
        out.append({"year": int(row["year"]), "n": int(row["n"]),
                    "rate": float(row.get("rate", 0.0))})
    out.sort(key=lambda r: r["year"])
    return out


_effects = {}
for name, e in R["effects"].items():
    _effects[name] = {
        "label": e.get("label", name),
        "kind": e.get("kind", "flag"),
        "w": e.get("w"),
        "l": e.get("l"),
        "effect": e.get("effect"),
        "or": e.get("or"),
        "lo": e.get("lo"),
        "hi": e.get("hi"),
        "p": e.get("p"),
        "holm": e.get("holm"),
    }

S = {
    # the corpus
    "n": R["n"],
    "n_win": R["n_win"],
    "n_lose": R["n_lose"],
    "rate": R["rate"],
    "events": R["n_events"],
    "n_events": R["n_events"],
    "years": R["corpus"]["years"],
    "corpus": {
        "events": R["corpus"]["events"],
        "rate": R["corpus"]["rate"],
        "years": R["corpus"]["years"],
        "by_year": _by_year(R["corpus"]["by_year"]),
        "subsample": R["subsample"],
    },
    # the score, pooled
    "ev": {"auc": R["auc"], "lo": R["auc_lo"], "hi": R["auc_hi"],
           "perm_p": R["auc_perm_p"]},
    "auc": R["auc"],
    "auc_lo": R["auc_lo"],
    "auc_hi": R["auc_hi"],
    "auc_perm_p": R["auc_perm_p"],
    # the effects
    "effects": _effects,
    "survive": R["survive"],
    "n_tests": R["n_tests"],
    # the models
    "model": R["model"],
    "decomp": {"pooled": R["decomposition"]["pooled_gain_from_event_meta"],
               "within": R["decomposition"]["within_event_gain_from_event_meta"]},
    "leakage": R["leakage"],
    "importance": R["importance"],
    # inside events
    "within": {
        "median": R["within_event_detail"]["median"],
        "p25": R["within_event_detail"]["p25"],
        "p75": R["within_event_detail"]["p75"],
        "share": R["within_event_detail"]["share_above_chance"],
        "n": R["within_event_detail"]["n_events"],
    },
    # the checks
    "ablations": R["ablations"],
    "transfer": R["transfer"],
    "threshold_min": R["threshold_auc_min"],
    "threshold_max": R["threshold_auc_max"],
    "logit_auc": R["logit_auc"],
    "logit_loo_auc": R["logit_loo_auc"],
    "logit": R["logit"],
    "ai": {"n": R["n_ai_theme"], "auc": R["score_ai_theme"]["ai"]["auc"],
           "other_auc": R["score_ai_theme"]["other"]["auc"]},
    # per-event readings, for the distribution
    "score_by_event": R["score_by_event"],
    "pattern": {"n": PAT["n"], "n_events": PAT["n_events"], "rows": _prows,
                "model_named": PAT["model_named"], "source": PAT["source"]},
    # the pilot, kept as its own stage of the study
    "pilot": P,
}


def fmt_int(x):
    return f"{int(round(x)):,}"


def fmt_p(p):
    if p is None:
        return "p = n/a"
    if p < 0.001:
        return "p < 0.001"
    if p < 0.01:
        return f"p = {p:.3f}"
    return f"p = {p:.2f}"
