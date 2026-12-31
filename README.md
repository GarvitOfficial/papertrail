# Winning AI Hackathon Submissions: A 47-Entry Audit

**Paper:** [paper.pdf](https://garvitofficial.github.io/papertrail/paper.pdf) &nbsp;·&nbsp; **Data:** [data.csv](data.csv) &nbsp;·&nbsp; **Analysis:** [analysis.py](analysis.py)

![paper](https://img.shields.io/badge/paper-PDF-a8330d) ![entries](https://img.shields.io/badge/entries-47-1b1b1b) ![winners](https://img.shields.io/badge/winners-21-b9b3a4) ![figures](https://img.shields.io/badge/figures-9-1b1b1b) ![python](https://img.shields.io/badge/python-3.10+-a8330d)

What a winning AI hackathon project page shows that the rest do not. Forty-seven public submissions to two AI-focused online hackathons, ten page-level features extracted by rule, twenty-one winners, and every number in the paper regenerated from one CSV by one script.

![Evidence score by outcome](figs/fig_score.png)

## What it finds

- **Three features separate the winners after correction for ten tests.** Gallery images (median 7 against 4.5, Holm-adjusted *p* = 0.007), story length (10,070 characters against 6,439, *p* = 0.003), and naming the model that was used (86% against 42%, *p* = 0.023).
- **Seven do not.** Quantitative performance claims, statements of limitations, dataset mentions, outbound links, live demo links and demo video links carry no signal. Claims and caveats are present in four entries out of five, in winners and losers alike.
- **A five-item evidence score ranks the population at AUC 0.87** (bootstrap interval 0.75–0.96, permutation *p* < 10⁻⁴). Removing any single item costs at most four points of AUC, moving the three thresholds over a plausible grid keeps it between 0.84 and 0.90, and a model fitted on one event and scored on the other reaches 0.81–0.92.

## What is here

| File | Contents |
| --- | --- |
| `paper.pdf` | The paper: 17 pages, two columns, 9 figures, 10 tables, appendices |
| `paper.tex` | LaTeX source of the paper |
| `data.csv` | One row per submission: ten features, the event, the outcome |
| `analysis.py` | Every statistic and every figure in the paper, from `data.csv` |
| `results.json` | Output of the script: tests, effect sizes, intervals, ablations |
| `figs/` | The nine figures the paper uses |

## Reproducing the numbers

```
pip install pandas numpy scipy matplotlib
python3 analysis.py
```

That reads `data.csv` and writes `results.json`, the appendix table in `tables/`, and the nine figures in `figs/` (the table is already inlined in `paper.tex`, so the paper builds without re-running the script). Nothing in the paper is hand-entered; the script takes the table and produces every number quoted in the text. The paper is then built with `pdflatex paper.tex` twice.

## How the measurement works

```mermaid
flowchart LR
    A[Public project gallery<br/>47 pages] --> B[Fetch once<br/>store page text]
    B --> C[Ten extraction rules<br/>counts and flags]
    C --> D[data.csv<br/>47 x 10 + outcome]
    D --> E[Tests, Holm, logistic, score]
    E --> F[results.json<br/>figures, tables]
```

Every feature is read from the public project page: gallery images, story length, section count, outbound links, a repository link, a named model, a quantitative claim, a dataset mention, a statement of limitations, and a video link. Counts are compared with a Mann–Whitney *U* test and Cliff's delta, flags with a Fisher exact test and an odds ratio, and the family of ten tests is corrected with Holm. The joint model is a logistic regression with an event fixed effect. The evidence score gives one point each for six or more images, 8,000 or more characters of story, ten or more sections, a named model and a linked repository.

## Robustness

| Check | Result |
| --- | --- |
| Ablation, one item removed | AUC 0.82–0.87 |
| One item alone | AUC 0.60–0.75 |
| Thresholds moved over a plausible grid | AUC 0.84–0.90 |
| Threshold-free standardised mean | AUC 0.89 |
| Bootstrap interval, 5,000 resamples | 0.75–0.96 |
| Permutation test, 10,000 shuffles | *p* < 10⁻⁴ |
| Cross-event transfer | AUC 0.81 and 0.92 |
| Leave-one-out on the joint model | AUC 0.79 |

## Limits

47 entries, two events, one platform, one season. The design is observational and makes no causal claim. The features measure the page, not the quality of the work behind it. The thresholds were chosen after looking at the data, so the reported AUC is an upper bound on what a fresh sample would give; the robustness checks bound that optimism but do not remove it. The video feature reads links in the story text, so a video hosted in the platform's own field is counted as absent, which is why it fires on one entry in 47.
