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
| `rag/` | LLM question-answering assistant over the project (retrieval + Qwen 1.5B), with its evaluation |
| `aws/` | AWS deployment: S3 + Athena SQL over the raw data, and the final model served from AWS Lambda |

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

## Deployed on AWS (S3, Athena SQL, Lambda)

`aws/` puts the dataset and the final model on AWS. `python aws/deploy.py` (after `aws configure`) builds
everything and is safe to re-run.

- **S3 + Athena:** the raw CSV is stored in S3 and queried in place with Athena SQL through an external table
  (`spotify.tracks`). The queries in `aws/queries.sql` check the duplicates the cleaning step handles
  (114,000 rows, 89,741 track IDs, 81,344 name + artist songs) and summarize popularity by genre, explicit
  flag and artist. Results: [`aws/athena_results.md`](aws/athena_results.md).
- **Model endpoint:** the final gradient boosting model (audio + genre, 400 trees) is exported to JSON by
  `aws/export_model.py` and scored in pure Python, so the Lambda function needs no packages. It runs behind a
  public Lambda function URL: POST a song's 14 audio features and its genres, get back the probability that
  it is popular (popularity ≥ 49).
- **Checks:** the pure-Python scorer matches scikit-learn exactly on all 16,269 held-out test songs (max
  difference 0.0, test ROC-AUC 0.850), and the live endpoint matches the local model on 25 test songs (max
  difference 0.00005, from rounding to 4 decimals). See `aws/export_check.json` and `aws/deploy_check.json`.

```
curl -X POST -H "Content-Type: application/json" https://5zlwf4cjq264gkpvod3d5ntam40tovkq.lambda-url.us-east-1.on.aws/ \
  -d '{"danceability":0.68,"energy":0.46,"valence":0.72,"tempo":87.9,"loudness":-6.7,"speechiness":0.14,
       "acousticness":0.03,"instrumentalness":0.0,"liveness":0.36,"duration_ms":230666,"mode":0,"key":1,
       "time_signature":4,"explicit":false,"genres":["acoustic"]}'
# {"popular_probability": 0.5903, "predicted_popular": true, "unknown_genres": [], ...}
```
