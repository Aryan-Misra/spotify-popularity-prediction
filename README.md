# What Makes a Song Popular? (CMSC 535 final project, Aryan Misra)

Predicting whether a Spotify track is in the top quartile of popularity from its audio features and genre,
with hypothesis tests (H1-H4), nested cross-validation, and one final check on a held-out test set.

## Files

| File | What it is |
|---|---|
| `final_analysis.py` | the whole project: cleaning, EDA, tests, feature engineering and selection, nested CV, final test, regression, per-genre errors, figures |
| `data/spotify_tracks.csv` | not included in this repo: download the Spotify Tracks Dataset (Hugging Face `maharshipandya/spotify-tracks-dataset`, 114,000 rows), see below |
| `results.json` | every number quoted in the report, written by the script |
| `split_assignment.csv` | which songs are in the development set and which are in the held-out test set |
| `figures/` | Figures 1-7 of the report (PDF and PNG) |
| `report/report.tex` | LaTeX source of the report (IEEE conference template) |
| `requirements.txt` | Python packages and the versions used |

## How to run

```
pip install -r requirements.txt
python final_analysis.py
```

The script reads `data/spotify_tracks.csv` and writes `results.json`, `split_assignment.csv` and `figures/`.
A full run takes about an hour on 16 threads, almost all of it nested cross-validation. Intermediate results are
saved in `cache/`, so a second run only redraws the tables and figures; delete `cache/` to recompute everything.
Every random step uses seed 0.

If the data file is missing, download `spotify_tracks.csv` from
https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset and put it in `data/`.

## Ask the project questions (LLM + retrieval)

`rag/` adds a retrieval-augmented generation (RAG) assistant that answers plain-English questions about this
project and the dataset, citing the passages it used. It runs locally on one GPU.

- **Retrieval:** the report (split into ~120-word chunks) and one text card per track (89,740 unique tracks,
  genres merged across duplicate rows) are embedded with Sentence Transformers (`all-MiniLM-L6-v2`) and
  searched by cosine similarity. Song cards are only passed to the model when a song matches strongly, so
  they don't distract it on questions about the analysis.
- **Generation:** `Qwen/Qwen2.5-1.5B-Instruct` (Hugging Face Transformers, fp16) answers from the retrieved
  passages only, cites them as `[R#]`/`[S#]`, and says "I don't know based on the project data" when the
  context doesn't contain the answer.

```
pip install -r rag/requirements.txt
python rag/ask.py "What test ROC-AUC did the best model reach?"
python rag/ask.py          # interactive
python rag/evaluate.py     # writes rag/eval_results.json
```

### Evaluation (`rag/evaluate.py`, scored automatically)

| Check | Result |
|---|---|
| Questions about the report with known answers | 9 / 10 |
| Song lookups, 100 random tracks (seed 0): right track retrieved in top 5 | 100 / 100 |
| Song lookups: exact popularity stated in the answer | 100 / 100 |
| Unanswerable questions correctly declined | 4 / 5 |

Remaining errors: it misstates the popularity threshold (says 32 instead of 49), and it answers one
unanswerable question ("what did the reviewers score it?") instead of declining. Every answer is in
`rag/eval_results.json`.
