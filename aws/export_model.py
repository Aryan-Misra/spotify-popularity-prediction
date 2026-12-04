"""Export the final gradient boosting model (audio + genre, test ROC-AUC 0.850) to plain JSON.

The JSON is read by aws/lambda/handler.py, which scores songs in pure Python, so the AWS Lambda
function needs no scikit-learn, NumPy or other packages.

Usage (needs scikit-learn 1.8, the version the model was trained with):
    python aws/export_model.py path/to/cache/final_audio_p_genre_gradient_boosting.pkl

It also rebuilds the held-out test set exactly as final_analysis.py does and checks that the
pure-Python scorer gives the same probabilities as scikit-learn and the same 0.850 test AUC.
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lambda"))
from scorer import Scorer  # noqa: E402

FEATS = ['danceability', 'energy', 'valence', 'tempo', 'loudness', 'speechiness',
         'acousticness', 'instrumentalness', 'liveness', 'duration_ms']
AUDIO = FEATS + ['mode', 'key', 'time_signature', 'explicit']


def export(model):
    trees = []
    for (pred,) in model._predictors:
        n = pred.nodes
        trees.append({
            "f": n["feature_idx"].tolist(),
            "t": [float(x) for x in n["num_threshold"]],
            "l": n["left"].tolist(),
            "r": n["right"].tolist(),
            "m": n["missing_go_to_left"].astype(int).tolist(),
            "leaf": n["is_leaf"].astype(int).tolist(),
            "v": [float(x) for x in n["value"]],
        })
    return {
        "model": "HistGradientBoostingClassifier (audio + genre)",
        "features": list(model.feature_names_in_),
        "audio_features": AUDIO,
        "baseline": float(np.ravel(model._baseline_prediction)[0]),
        "trees": trees,
    }


def rebuild_test(data_csv, genres):
    # same steps as final_analysis.py sections 1 and 6
    df = pd.read_csv(data_csv).drop(columns=['Unnamed: 0']).dropna().copy()
    key = ['track_name', 'artists']
    gos = df.groupby(key).track_genre.agg(lambda s: sorted(set(s)))
    tracks = (df.sort_values('popularity', ascending=False, kind='stable')
              .drop_duplicates(key).set_index(key))
    tracks['genres'] = gos
    tracks = tracks.reset_index().drop(columns=['track_genre'])
    tracks['first_artist'] = tracks.artists.str.split(';').str[0]
    tracks['popular'] = (tracks.popularity >= tracks.popularity.quantile(0.75)).astype(int)
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    _, test_idx = next(outer.split(tracks, tracks.popular.values, tracks.first_artist.values))
    test = tracks.iloc[test_idx].reset_index(drop=True)
    A = test[AUDIO].astype(float)
    G = pd.DataFrame([[g in gs for g in genres] for gs in test.genres], columns=genres).astype(float)
    return test, pd.concat([A, G], axis=1)


def main():
    cached = pickle.load(open(sys.argv[1], 'rb'))
    model = cached['model']
    out = export(model)
    path = os.path.join(HERE, "lambda", "model.json")
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.2f} MB, {len(out['trees'])} trees)")

    genres = out["features"][len(AUDIO):]
    test, X = rebuild_test(os.path.join(HERE, "..", "data", "spotify_tracks.csv"), genres)
    sk = model.predict_proba(X)[:, 1]
    sc = Scorer(out)
    py = np.array([sc.prob_from_vector(row) for row in X.values.tolist()])
    check = {
        "test_songs": len(test),
        "max_abs_diff_vs_sklearn": float(np.abs(sk - py).max()),
        "matches_cached_test_probs": bool(np.allclose(sk, cached['test_prob'])),
        "test_auc_pure_python": round(float(roc_auc_score(test.popular, py)), 4),
    }
    # 25 test songs with their expected probability, used later to check the deployed Lambda
    sample = test.sample(25, random_state=1).index
    check["lambda_cases"] = [
        {"song": {**{a: (bool(test.at[i, a]) if a == 'explicit' else float(test.at[i, a])) for a in AUDIO},
                  "genres": list(test.at[i, 'genres'])},
         "track": f"{test.at[i, 'track_name']} - {test.at[i, 'artists'].split(';')[0]}",
         "expected_prob": float(py[i])}
        for i in sample]
    with open(os.path.join(HERE, "export_check.json"), "w", encoding="utf-8") as f:
        json.dump(check, f, indent=1, ensure_ascii=False)
    print({k: v for k, v in check.items() if k != "lambda_cases"})


if __name__ == "__main__":
    main()
