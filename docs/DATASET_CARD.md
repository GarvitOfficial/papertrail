# Hackathon submissions: page-level features and outcomes

## Authors
Garvit Bhardwaj, Sonali Duvesh

## What this is
One row per public hackathon project page: submission-time page features, event-level
aggregates, and a winner label. 99,647 rows from 4,915 events, 2010-2026.

## Licence
CC BY 4.0. Derived from the openly licensed corpus `xenosaac/alphahack-devpost`
(CC BY 4.0), which is credited here. Our contribution is the cleaned label, the
normalised place field, the rule-based page features, the event aggregates, the model
comparison and the leakage screen.

## What we added
- Duplicate policy: rows sharing a source_url were collapsed to one, keeping the first.
  2,035 rows dropped from 101,682 (2.0%). One row per distinct project page.
- `place`: normalised from the source prize strings into none / other / grand / top.
  The source does not record 1st/2nd/3rd, so no ordinal rank is provided.
- Page features by fixed keyword and counting rules: n_img, story_len, num_tech_tags,
  video, repo_link, live_link, model_named, quant_claim, dataset_named, limits_stated.
- Event aggregates: total_submissions, prize_pool_usd, num_prizes, theme, year.
- Event identifiers hashed, so the table carries no event names.

## What is not here
No project prose, no images, no author names, no team member identities, no account
identifiers, no contact details of any kind. Only counts, flags and identifiers.

## Label
`is_winner` is true when the source corpus records a prize. Internal agreement is exact:
is_winner == label_any_prize == label_finalist == (num_prizes_won > 0) on every row.
External spot check: 25 random rows opened on the live site without signing in, 18
matched, 0 contradicted, 7 winners whose page renders no award line. The label is
corroborated where the page speaks and silent elsewhere; it is not independently
verified row by row.

## Columns, types and completeness
| Column | Type | Non-empty | Meaning |
|---|---|---|---|
| `source_url` | string | 1.000 | Public project page this row describes |
| `project_id` | string | 1.000 | Corpus identifier for the project |
| `event_h` | string | 1.000 | Hashed event identifier |
| `year` | integer | 1.000 | Year the event ran |
| `theme` | string | 0.715 | Event theme tags, comma separated |
| `team_size` | integer | 1.000 | Number of team members |
| `num_tech_tags` | integer | 1.000 | Technology tags listed on the page |
| `n_img` | integer | 1.000 | Gallery images on the page |
| `video` | boolean | 1.000 | Demo video present |
| `repo_link` | boolean | 1.000 | Repository linked |
| `live_link` | boolean | 1.000 | Live or demo link present |
| `story_len` | integer | 0.999 | Characters of story text |
| `description_word_count` | integer | 0.999 | Words in the description |
| `total_submissions` | integer | 1.000 | Entries in the event |
| `prize_pool_usd` | float | 0.310 | Prize pool in USD where recorded |
| `num_prizes` | integer | 0.999 | Prizes awarded in the event |
| `is_winner` | boolean | 1.000 | Label: the project won at least one prize |
| `place` | string | 1.000 | Normalised outcome: none, other, grand, top |
| `num_prizes_won` | integer | 1.000 | Prizes recorded for this project |
| `model_named` | boolean | 1.000 | Page names a model family |
| `quant_claim` | boolean | 1.000 | Page states a percentage or a named metric |
| `dataset_named` | boolean | 1.000 | Page mentions a dataset or corpus |
| `limits_stated` | boolean | 1.000 | Page states a limitation or caveat |

## Reading the file
Integers are written without a decimal point and booleans as `true` / `false`.
Missing values are empty fields, not the text `NaN`. Because several integer columns
contain blanks, pandas will infer them as float unless you ask for a nullable integer:

```python
import pandas as pd
df = pd.read_csv("hackathon_submissions.csv", keep_default_na=False, low_memory=False)
df["is_winner"] = df["is_winner"].map(lambda v: 1 if str(v).lower() == "true" else 0).astype(int)
for c in ["year","team_size","num_tech_tags","n_img","story_len",
          "description_word_count","total_submissions","num_prizes","num_prizes_won"]:
    df[c] = pd.array(pd.to_numeric(df[c], errors="coerce"), dtype="Int64")
```

## Known limits
- `theme` is empty for 28.5% of rows; `prize_pool_usd` for 69%.
- Features are page-level proxies, not measures of project quality.
- The label aggregates over judges whose criteria are not observed.
- The corpus is a snapshot; recent events had not announced all awards when captured.

## Provenance
Source corpus: `xenosaac/alphahack-devpost` on Hugging Face, CC BY 4.0.
The paper, the analysis code and a runnable notebook accompany this table.
