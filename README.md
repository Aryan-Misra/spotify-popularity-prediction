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
