# Winning AI Hackathon Submissions: A 47-Entry Audit

What a winning hackathon project page shows that the rest do not. Forty-seven public submissions to two AI-focused online hackathons, ten page-level features extracted by script, twenty-one winners.

**Paper:** [paper.pdf](paper.pdf)

## What it finds

- Winners show a median of 7 gallery images against 4.5 (Holm-adjusted p = 0.007), stories of 10,070 characters against 6,440 (p = 0.003), and name the model they used in 86% of cases against 42% (p = 0.023).
- Demo video links, live demo links and quantitative performance claims do not separate the two groups.
- A five-item evidence score over the features that do separate them ranks the population at AUC 0.87.

## What is here

| File | Contents |
| --- | --- |
| `paper.pdf` | The paper: four pages, two columns, with the tables and figures |
| `data.csv` | One row per submission: ten features, the event, the outcome |
| `analysis.py` | Every statistic and figure in the paper, from `data.csv` |
| `paper.tex` | The LaTeX source of the paper |
| `figs/` | The three figures the paper uses |

## Reproducing the numbers

```
pip install pandas numpy scipy matplotlib
python3 analysis.py
```

That writes `results.json` (tests, adjusted p-values, odds ratios, AUC) and regenerates the three figures from `data.csv`. Nothing is hand-entered; the dataset was produced by a script that read the public project pages once, and `analysis.py` takes it from there.

## Method in brief

Every feature is read from the public project page: gallery images, story length, section count, outbound links, a repository link, a named model, a quantitative claim, a dataset mention, a statement of limitations, a video link. Counts are compared with a Mann-Whitney U test, proportions with a Fisher exact test, and the family of ten tests is corrected with Holm. The joint model is a logistic regression with an event fixed effect. The evidence score gives one point each for six or more images, 8,000 or more characters, ten or more sections, a named model and a linked repository.

## Limits

47 entries, two events, one platform, one season. The design is observational and makes no causal claim. The score's thresholds were chosen after looking at the data, so its AUC is in-sample.
