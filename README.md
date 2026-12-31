# What predicts a winning hackathon submission?

An audit of 99,647 public hackathon submissions from 4,915 events between 2010 and 2026, with a model that separates what the page tells you from what the event tells you.

**Paper:** `paper.pdf` · **Data:** `derived.csv` · **Code:** `analysis.py`, `model.py`

## The result in three lines

- **The page carries a small, real signal.** Submission-time page features rank the pooled population at AUC 0.603 (0.599–0.607), and inside events at a median of 0.628, rising to 0.673 when the model is asked to rank entries within an event.
- **Most of the predictability is the event, not the page.** Adding event metadata lifts the pooled AUC to 0.735 but moves the within-event number by 0.03. It is a good event picker with a modest page signal attached.
- **Two negative results.** A ten-flag score from an earlier 47-entry pilot does not transport (0.534 against 0.868, with its strongest flag reversing), and the corpus's rubric columns are outcome-derived — they produce a within-event AUC of exactly 1.000, so they are named and dropped.

## Reproducing it

```bash
pip install numpy pandas scipy matplotlib scikit-learn pyarrow
python3 analysis.py        # descriptive results, the ten-flag score, figures -> results.json
python3 model.py core      # page and page+event models -> model_results.json
python3 model.py rubric    # the leakage screen -> model_results_rubric.json
python3 make_tables.py     # tables for the paper
python3 make_model_tables.py
pdflatex paper.tex && pdflatex paper.tex
```

Every number in the paper is read from `results.json` or `model_results*.json`. Nothing is hand-entered.

## Validation

All models use event-grouped cross-validation with five folds: whole events are held out, never single rows, because rows inside an event share judges and a rubric and the same project page can appear under more than one event. Every model is reported twice — a pooled AUC and the median AUC inside events — because the gap between the two is where the finding lives.

## Data

`derived.csv` is one row per distinct project page: a source URL, the label, a normalised place, ten page features as counts and booleans, and event-level aggregates. No project prose, no images, no author names, no team identities, no contact details.

Released under CC BY 4.0, derived from the openly licensed corpus `xenosaac/alphahack-devpost` (CC BY 4.0), which is credited here and in the dataset card. The build drops repeated source URLs (2,035 rows, 2.0%), normalises the prize records into a place field, hashes event identifiers and computes the four text flags by keyword rule.

## Authors

Garvit Bhardwaj, Sonali Duvesh
