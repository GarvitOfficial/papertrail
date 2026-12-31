"""Add the film's model keys to results.json, computed from the model runs.

Every value here is derived from model_results*.json, never typed by hand.
Run after analysis.py and model.py:  python3 build_film_results.py
"""

import json

res = json.load(open("results.json"))
core = json.load(open("model_results.json"))
rub = json.load(open("model_results_rubric.json"))

m = {r["name"]: r for r in core["models"]}


def tri(r):
    return {"auc": float(r["auc"]), "lo": float(r["lo"]), "hi": float(r["hi"])}


w = core["within_event_model"]
res["model"] = {
    "page_logit": tri(m["page features, logistic"]),
    "page_gbm": tri(m["page features, gradient boosting"]),
    "page_event_logit": tri(m["page + event, logistic"]),
    "page_event_gbm": tri(m["page + event, gradient boosting"]),
    "within_event": {"auc": float(w["auc"]), "lo": float(w["lo"]), "hi": float(w["hi"])},
}

res["decomposition"] = {
    "pooled_gain_from_event_meta":
        float(m["page + event, gradient boosting"]["auc"] - m["page features, gradient boosting"]["auc"]),
    "within_event_gain_from_event_meta":
        float(m["page + event, gradient boosting"]["within_event"]["median"]
              - m["page features, gradient boosting"]["within_event"]["median"]),
}

imp = sorted(core["importance"], key=lambda r: -r["drop"])
res["importance"] = {r["feature"]: float(r["drop"]) for r in imp}

leak = rub["models"][0]
res["leakage"] = {
    "auc": float(leak["auc"]),
    "within_event": float(leak["within_event"]["median"]),
    "columns": ["B02-I01", "WE_*", "IX_*"],
    "n_features": int(leak["n_features"]),
}

we = m["page + event, gradient boosting"]["within_event"]
res["within_event_detail"] = {
    "median": float(we["median"]), "p25": float(we["q1"]), "p75": float(we["q3"]),
    "share_above_chance": float(we["share_above_half"]),
    "n_events": int(we["n_events"]),
}

json.dump(res, open("results.json", "w"), indent=1, sort_keys=True)
need = ["n", "n_win", "n_lose", "rate", "effects", "survive", "pvals", "n_tests", "auc",
        "auc_lo", "auc_hi", "auc_perm_p", "ablations", "transfer", "threshold_auc_min",
        "threshold_auc_max", "logit_auc", "logit_loo_auc", "corpus", "model",
        "decomposition", "importance", "leakage", "within_event_detail"]
missing = [k for k in need if k not in res]
print("missing keys:", missing if missing else "none")
print("decomposition:", res["decomposition"])
print("model:", {k: round(v["auc"], 3) for k, v in res["model"].items()})
print("within_event_detail:", res["within_event_detail"])
print("importance top 5:", list(res["importance"].items())[:5])
print("leakage:", res["leakage"])
