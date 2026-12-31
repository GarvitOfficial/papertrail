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

A submission's page carries a real but small signal. Most of what looks like skill in predicting a win is the event, not the page. This repository is the audit behind that sentence: 99,647 public submissions from 4,915 hackathons between 2010 and 2026, ten page features, a winner label, and models scored with whole events held out.

## The result

| Model | Pooled AUC | Within-event AUC |
|---|---|---|
| Page features only | 0.613 | 0.638 |
| Page plus event metadata | 0.735 | 0.667 |
| **Gain from event metadata** | **+0.123** | **+0.029** |
| Ten-flag score from an earlier 47-entry pilot | 0.534 | 0.608 |
| Corpus rubric columns (excluded, outcome-derived) | 0.983 | 1.000 |

Adding event metadata buys twelve points of pooled AUC and three points inside events. That gap is the finding: the model is a good event picker with a modest page signal attached, and reporting 0.735 on its own would misrepresent it.

## Pipeline

```mermaid
flowchart LR
    A["Public corpus<br/>101,682 rows"] --> B["Build step<br/>dedupe · label · rule-based flags"]
    B --> C["derived.csv<br/>99,647 × 23"]
    C --> D["Page features<br/>images · story · tags · links"]
    C --> E["Event features<br/>size · prizes · theme · year"]
    D --> F["Event-grouped CV<br/>5 folds, whole events held out"]
    E --> F
    F --> G["Page model<br/>0.613 pooled"]
    F --> H["Page + event model<br/>0.735 pooled"]
    G --> I["Decomposition<br/>+0.123 pooled · +0.029 within"]
    H --> I
    I --> J["paper.pdf · results.json · figs/"]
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

- The page signal is modest but real: page features alone reach 0.603 with a logistic model and 0.613 with gradient boosting, and 83% of events rank above chance.
- Standardising page features inside each event, so the model compares an entry with its competitors rather than with the whole corpus, lifts the within-event median to 0.673, the best within-event number in the study.
- Permutation importance in the page-plus-event model puts gallery images first (0.042), then description word count (0.017), a live demo link (0.017) and team size (0.008).
- The ten-flag score from the earlier 47-entry pilot does not transport: 0.534 here against 0.868 there, and the pilot's strongest flag reverses direction, with 10.3% of winning pages naming a model against 16.7% of the rest.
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
| [`paper.pdf`](paper.pdf) | The paper, 11 pages |
| [`paper.tex`](paper.tex) | Its source, with tables generated from the results |
| [`derived.csv`](derived.csv) | The released table, 99,647 × 23 |
| [`results.json`](results.json) | Every number in the paper |
| [`model_results.json`](model_results.json) | Model comparison, with the rubric and embedding runs beside it |
| [`figs/`](figs) | Nine figures, all regenerated by the scripts |
| [`tabs/`](tabs) | LaTeX tables, generated rather than typed |
| [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) | Dataset card: licence, columns, types, completeness, limits |

## Quick start

Every command below has been run in this repository.

```bash
git clone https://github.com/GarvitOfficial/papertrail
cd papertrail
pip install numpy pandas scipy matplotlib scikit-learn pyarrow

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
