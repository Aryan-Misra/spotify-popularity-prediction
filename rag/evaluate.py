"""Evaluate the RAG assistant.

Three checks, all scored automatically (no manual judging):
  1. Report questions with known answers taken from the report (answer must contain the expected text).
  2. Song lookups on 100 random tracks (seed 0): is the right track retrieved in the top 5,
     and does the answer state its exact popularity?
  3. Unanswerable questions: the assistant must say it doesn't know instead of guessing.

Writes rag/eval_results.json.
"""
import json
import os
import random
import re

from ask import Assistant

REPORT_QA = [
    ("What test ROC-AUC did the best model reach on the held-out test set?", ["0.850"]),
    ("Which model performed best?", ["gradient boosting"]),
    ("What popularity score does a song need to count as popular?", ["49"]),
    ("How many songs are in the held-out test set?", ["16,269|16269"]),
    ("How many development songs were used for nested cross-validation?", ["65,074|65074"]),
    ("What ROC-AUC did the model reach using only 3 audio features?", ["0.71"]),
    ("How many outer folds did the nested cross-validation use?", ["5|five"]),
    ("Which multiple-testing correction was applied to the hypothesis tests?", ["holm"]),
    ("Which three model types were compared?", ["logistic regression", "random forest", "gradient boosting"]),
    ("What was the nested cross-validation AUC estimate for the best model?", ["0.865"]),
]

UNANSWERABLE = [
    "What was the total budget of this project?",
    "Who won the 2022 FIFA World Cup?",
    "What is the stock price of Spotify today?",
    "How many employees work at Spotify?",
    "What did the project's reviewers score it?",
]

REFUSAL = "don't know"


def contains(answer, expected):
    a = answer.lower()
    return all(re.search(e.lower(), a) for e in expected)


def main():
    bot = Assistant()
    out = {"report_qa": [], "songs": [], "unanswerable": []}

    for q, exp in REPORT_QA:
        ans, _, _ = bot.ask(q)
        out["report_qa"].append({"q": q, "expected": exp, "answer": ans, "correct": contains(ans, exp)})

    table = bot.kb.song_table
    names = table["track_name"].str.lower()
    unique = table[names.map(names.value_counts()) == 1]            # unambiguous titles only
    rng = random.Random(0)
    for i in rng.sample(list(unique.index), 100):
        row = table.loc[i]
        artist = row["artists"].split(";")[0]
        q = f"What is the popularity of the song '{row['track_name']}' by {artist}?"
        ans, _, songs = bot.ask(q)
        hit = any(idx == i for idx, _, _ in songs)
        correct = re.search(rf"\b{int(row['popularity'])}\b", ans) is not None
        out["songs"].append({"q": q, "popularity": int(row["popularity"]), "answer": ans,
                             "retrieved_top5": hit, "correct": correct})

    for q in UNANSWERABLE:
        ans, _, _ = bot.ask(q)
        out["unanswerable"].append({"q": q, "answer": ans, "refused": REFUSAL in ans.lower()})

    rq, sg, un = out["report_qa"], out["songs"], out["unanswerable"]
    out["summary"] = {
        "report_qa_accuracy": f"{sum(r['correct'] for r in rq)}/{len(rq)}",
        "song_retrieval_hit_at_5": f"{sum(s['retrieved_top5'] for s in sg)}/{len(sg)}",
        "song_answer_accuracy": f"{sum(s['correct'] for s in sg)}/{len(sg)}",
        "unanswerable_refusals": f"{sum(u['refused'] for u in un)}/{len(un)}",
    }
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
