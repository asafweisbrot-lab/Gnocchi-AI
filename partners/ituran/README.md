# Design partner pipeline: Genie log analysis

Code and config only. Raw data stays in Drive and on local disk outside the repo;
paths come from `config.local.toml` (git-ignored, copy from `config.example.toml`).

Reporting rules: per AI tool and per team, never per person. Vehicle IDs are masked
(`genie.log.mask`) before any text goes to an LLM.

## Run order

```bash
python -m partners.ituran.run parse        # Genie log -> prompts with pid, turn, period
python -m partners.ituran.run themes       # ML themes (TF-IDF char n-grams, SVD, k-means)
python -m partners.ituran.run export-llm   # masked batches + Monday item list for the labeler
# labeler writes labels_*.json (spec in genie/llm_labels.py: SPEC)
python -m partners.ituran.run merge-llm    # merge labels, add novelty, write genie_prompts_labeled.csv
python -m partners.ituran.run monday       # Monday coverage + status transitions
```

## Modules

| Module | What |
|---|---|
| `genie/log.py` | Parse the Genie CSV (JSON prompt/response parts), periods, vehicle-ID masking |
| `genie/themes.py` | Conversation themes; k picked by silhouette |
| `genie/llm_labels.py` | Label spec, batch export, merge with validation |
| `genie/novelty.py` | Splits "new" into new topic vs new question on a known topic |
| `genie/monday.py` | Monday activity log (Main Ongoing board), status transitions |

Not ported: the keyword-rule labels (baseline only; agreed with the LLM on 50% of
actions) and the HTML report scripts.
