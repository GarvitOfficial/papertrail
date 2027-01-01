<p align="center">
  <img src="docs/banner.png" alt="What predicts a winning hackathon submission: 99,647 submissions, 4,915 events, 2010 to 2026" width="100%">
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-111110?style=flat-square&logo=python&logoColor=white"></a>
  <a href="paper.pdf"><img alt="Paper" src="https://img.shields.io/badge/paper-PDF-b03a12?style=flat-square"></a>
  <a href="derived.csv"><img alt="Dataset" src="https://img.shields.io/badge/dataset-99%2C647%20rows-111110?style=flat-square"></a>
  <a href="https://garvitbhardwaj.dev/papertrail/"><img alt="Site" src="https://img.shields.io/badge/site-live-b03a12?style=flat-square"></a>
  <a href="LICENSE"><img alt="Code licence" src="https://img.shields.io/badge/code-Apache%202.0-111110?style=flat-square"></a>
  <a href="docs/DATASET_CARD.md"><img alt="Data licence" src="https://img.shields.io/badge/data-CC%20BY%204.0-b03a12?style=flat-square"></a>
</p>

Winning pages do more of the same few visible things. This repository measures how much more, inside events, on 99,647 public submissions from 4,915 hackathons between 2010 and 2026. The tendencies are consistent across events and every one of them is small, and most of what looks like skill in predicting a win belongs to the event rather than the page.

The source corpus records 151 columns for each submission; the study uses the ten page-level features, the event metadata and the label, which is what the released table carries in 23 columns, and it sets the corpus's 64 rubric and annotation columns aside after a leakage screen.

## The pattern

Computed inside events, so that no difference between events can produce it. Counts are medians, flags are shares; the effect column is a standardised winner-minus-other difference for counts and a Mantel-Haenszel odds ratio stratified by event for flags, and the last column says how often the direction favours winners across the 1,225 events that contain both classes.

| Feature | Winners | Others | Effect | Events |
|---|---|---|---|---|
| Technology tags | 5 | 4 | +0.40 | 78% |
| Story length (characters) | 2274 | 1954 | +0.39 | 80% |
| Team size | 3 | 2 | +0.38 | 80% |
| Demo video | 53.7% | 54.0% | 1.97 | 69% |
| Gallery images | 2 | 1 | +0.25 | 72% |
| Links a repository | 66.8% | 59.3% | 1.51 | 65% |
| Quantitative claim | 18.5% | 16.8% | 1.66 | 60% |
| Names a model | 13.0% | 20.7% | 1.48 | 57% |
| Live link | 41.5% | 39.7% | 1.38 | 62% |
| Mentions a dataset | 9.7% | 7.4% | 1.50 | 52% |
| States limitations | 7.2% | 6.4% | 1.40 | 48% |

Two things this table will not do. It will not tell you that a demo video looks unremarkable in a pooled table: pooled, it is 53.7% of winning entries against 54.0% of the rest, and odds ratios do not pool, so the within-event estimate of 1.97 is the one that answers the question. And it will not advise on naming a model, which reads 13.0% of winning entries against 20.7% of the rest and 1.48 inside events: when an estimate changes sign with the estimator, the honest move is to say so.

## How much of it is the page

| Model | Pooled AUC | Within-event AUC |
|---|---|---|
| Page features only | 0.613 | 0.638 |
| Page plus event metadata | 0.735 | 0.667 |
| **Gain from event metadata** | **+0.123** | **+0.029** |
| Corpus rubric columns (excluded, outcome-derived) | 0.983 | 1.000 |

Event metadata buys twelve points of pooled AUC and three points inside events. The pattern tells you how to compete within an event, not how to win one.

## Pipeline

```mermaid
flowchart TD
    A["Public corpus<br/>101,682 rows"] --> B["Build step"]
    B --> C["derived.csv<br/>99,647 x 23"]
    C --> D["Page features"]
    C --> E["Event features"]
    D --> F["Event-grouped CV<br/>whole events held out"]
    E --> F
    F --> G["Decomposition<br/>+0.123 pooled, +0.029 within"]
```

## What the models show

![Model comparison](figs/fig_models.png)

*Every model scored two ways. The gap between the two bars is the part of a model's apparent skill that comes from knowing which events award prizes.*

![Effect sizes](figs/fig_forest.png)

*Effect sizes with 95% intervals. The intervals are narrow because the sample is large; what they contain is a set of effects too small to act on.*

![Gallery images](figs/fig_images.png)

*Gallery images by outcome. The distributions overlap almost completely; the median shift is real and worth one image.*

The remaining figures are in [`figs/`](figs).

## Data

`derived.csv` holds one row per distinct public project page: a source URL, the label, a normalised place, ten page features as counts and booleans, and event-level aggregates. No project prose, no images, no author names, no team identities, no contact details.

| | |
|---|---|
| Rows | 99,647 |
| Columns | 23 |
| Events | 4,915 |
| Years | 2010–2026 |
| Winner rate | 22.6% |
| Duplicate rows | 0 |

Column types, per-column completeness and the duplicate policy are in the [dataset card](docs/DATASET_CARD.md). Integers are written without a decimal point, booleans as `true`/`false`, missing values as empty fields; the card gives the three lines of pandas needed to read it with nullable integers.

## Method

Features are computed by fixed rules over each row, not by hand: gallery images, story length, technology tags, and flags for a repository, a live link, a demo video, a named model, a quantitative claim, a mentioned dataset and a stated limitation. Event features are kept separate because they answer a different question.

Every model is scored by event-grouped cross-validation, five folds, with whole events held out. Rows inside an event share judges and a rubric, and the same project page can appear under more than one event, so a random split would leak. Each model is reported twice: a pooled AUC over all out-of-fold predictions, and the median AUC inside the 1,225 events that contain both classes and at least twenty rows.

## Results in detail

- The pattern holds inside events rather than only in a pooled table: technology tags, story length, team size, gallery images, a demo video, a repository link, a quantitative claim and a live link all favour winners, each in 60 to 80 per cent of the 1,225 usable events.
- It is small. A page-level model ranks a random winner above a random non-winner 0.61 of the time, and 0.67 when it ranks inside an event. Standardising the page features inside each event is the best formulation we found.
- Two features are too small to act on once events are controlled: mentioning a dataset, and stating limitations. Both have intervals that cross zero.
- Pooling hides part of the pattern, because odds ratios do not pool. A demo video reads 1.03 pooled and 1.97 inside events; a quantitative claim reads 1.04 pooled and 1.66 inside events. We checked the video estimate directly: the median per-event odds ratio is 1.971, matching the stratified estimate, and 71.6 per cent of individual events sit above one.
- The ten-flag score from an earlier 47-entry pilot does not transport: 0.534 here against 0.868 there, and its strongest flag reverses direction in the pooled table.
- A sample-size curve is flat from 200 rows to 99,647, so the ceiling is the effect size rather than the sample.

## Limitations

- **The label is cleaned, not created.** It comes from the source corpus's prize records, checked for internal agreement and spot-checked on 25 live pages: 18 matched, none contradicted, 7 winners whose pages render no award line.
- **The features are inherited.** They come from a third-party extraction rather than from our own reading of the pages, so their error is only as good as that extraction.
- **The rubric columns are outcome-derived.** Sixty-four engineered columns produce a within-event AUC of exactly 1.000, which page evidence cannot deliver. They are named, reported and excluded. A model that scores 0.98 on a task whose plausible ceiling is 0.7 is a model with a leak.
- **Events are not a random sample.** They are hackathons that publish results, and entries inside one event share judges, a rubric and a page culture.
- **The corpus is a snapshot.** Events that had not announced all their awards when it was captured contribute winners labelled as losses, which is why the winner rate falls in the two most recent years.
- **Nothing here is causal.** We observe that judges gave prizes to certain pages, not why.

## Artefacts

| Path | What it is |
|---|---|
| [`paper.pdf`](paper.pdf) | The paper, 12 pages |
| [`paper.tex`](paper.tex) | Its source, with tables generated from the results |
| [`derived.csv`](derived.csv) | The released table, 99,647 × 23 |
| [`results.json`](results.json) | Every number in the paper |
| [`profile.json`](profile.json) | The within-event profile behind the table above |
| [`model_results.json`](model_results.json) | Model comparison, with the rubric and embedding runs beside it |
| [`figs/`](figs) | Ten figures, all regenerated by the scripts |
| [`tabs/`](tabs) | LaTeX tables, generated rather than typed |
| [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) | Dataset card: licence, columns, types, completeness, limits |
| [`film/`](film) | The paper as a seven-minute film, and the code that renders it from the same numbers |

## Quick start

Every command below has been run in this repository.

```bash
git clone https://github.com/GarvitOfficial/papertrail
cd papertrail
pip install numpy pandas scipy matplotlib scikit-learn pyarrow

python3 profile.py         # the within-event profile, the paper's first result table
python3 analysis.py        # descriptive results, the ten-flag score, figures
python3 model.py core      # page and page+event models
python3 model.py rubric    # the leakage screen
python3 model.py emb       # the embedding run
python3 make_tables.py
python3 make_model_tables.py
python3 build_film_results.py

pdflatex paper.tex && pdflatex paper.tex
```

`analysis.py` writes `results.json` and the descriptive figures; `model.py` writes `model_results*.json`; the two table scripts write `tabs/` and the model figure. No number in the paper is hand-entered.

## Citation

If you use the table or the models, cite the paper and credit the source corpus it is derived from:

```
Bhardwaj, G. and Duvesh, S. What Predicts a Winning Hackathon Submission?
An Audit of 99,647 Submissions and 4,915 Events. 2026.

Source corpus: xenosaac/alphahack-devpost, Hugging Face, CC BY 4.0.
```

## Licence

Data in `derived.csv` and the dataset card: **CC BY 4.0**, inherited from the source corpus, with attribution carried here and in the card.

Code (`analysis.py`, `model.py`, the table scripts, `build_film_results.py`) and the paper source: **Apache 2.0**, see [LICENSE](LICENSE).
