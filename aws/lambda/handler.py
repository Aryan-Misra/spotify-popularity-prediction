"""AWS Lambda entry point: POST a song's audio features + genres, get its probability of being popular.

Request body (JSON):
    {"danceability": 0.68, "energy": 0.46, "valence": 0.72, "tempo": 87.9, "loudness": -6.7,
     "speechiness": 0.14, "acousticness": 0.03, "instrumentalness": 0.0, "liveness": 0.36,
     "duration_ms": 230666, "mode": 0, "key": 1, "time_signature": 4, "explicit": false,
     "genres": ["acoustic"]}
"""
import base64
import json
import os

from scorer import Scorer

with open(os.path.join(os.path.dirname(__file__), "model.json")) as f:
    SCORER = Scorer(json.load(f))
THRESHOLD = 0.5   # the decision threshold reported in the project


def _reply(code, body):
    return {"statusCode": code, "headers": {"Content-Type": "application/json"}, "body": json.dumps(body)}


def lambda_handler(event, context):
    try:
        body = event.get("body") or "{}"
        if event.get("isBase64Encoded"):        # function URLs base64-encode non-JSON content types
            body = base64.b64decode(body).decode("utf-8")
        song = json.loads(body) if isinstance(body, str) else body
        x, unknown = SCORER.vector(song)
    except (ValueError, TypeError) as e:
        return _reply(400, {"error": str(e)})
    p = SCORER.prob_from_vector(x)
    return _reply(200, {"popular_probability": round(p, 4), "predicted_popular": p >= THRESHOLD,
                        "unknown_genres": unknown, "model": SCORER.m["model"]})
