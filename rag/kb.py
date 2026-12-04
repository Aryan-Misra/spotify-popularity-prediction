"""Knowledge base for the RAG assistant.

Two sources are indexed with a Sentence Transformers encoder (all-MiniLM-L6-v2):
  * report chunks: paragraphs of report/report.tex with the LaTeX markup removed
  * song cards: one short text card per Spotify track (genres merged across duplicate rows)

Embeddings are cached in rag/cache/ so the index is built once.
"""
import os
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "rag", "cache")
DATA = os.path.join(ROOT, "data", "spotify_tracks.csv")
REPORT = os.path.join(ROOT, "report", "report.tex")
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


def strip_latex(tex):
    tex = re.sub(r"(?<!\\)%.*", "", tex)                        # comments
    tex = re.sub(r"\\begin\{(figure|table)\*?\}.*?\\end\{\1\*?\}", "", tex, flags=re.S)
    tex = re.sub(r"\\(cite|ref|label|includegraphics)(\[[^\]]*\])?\{[^}]*\}", "", tex)
    tex = re.sub(r"\\(textbf|textit|emph|texttt|section|subsection)\*?\{([^}]*)\}", r"\2", tex)
    tex = tex.replace("{,}", ",").replace("~", " ").replace("\\%", "%")
    tex = re.sub(r"\$([^$]*)\$", r"\1", tex)
    tex = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", "", tex)       # remaining commands
    tex = re.sub(r"[{}]", "", tex)
    return tex


def report_chunks(max_words=120):
    with open(REPORT, encoding="utf-8") as f:
        tex = f.read()
    body = tex.split("\\begin{document}")[-1].split("\\end{document}")[0]
    paras = [re.sub(r"\s+", " ", p).strip() for p in strip_latex(body).split("\n\n")]
    paras = [p for p in paras if len(p.split()) >= 12]
    chunks = []
    for p in paras:                                             # split long paragraphs
        words = p.split()
        for i in range(0, len(words), max_words):
            chunks.append(" ".join(words[i:i + max_words]))
    return chunks


def song_cards():
    df = pd.read_csv(DATA, index_col=0).dropna(subset=["track_name", "artists"])
    genres = df.groupby("track_id")["track_genre"].apply(lambda g: ", ".join(sorted(set(g))))
    df = df.drop_duplicates("track_id").set_index("track_id")
    df["genres"] = genres
    cards = (
        "'" + df["track_name"] + "' by " + df["artists"].str.replace(";", ", ")
        + " (album: " + df["album_name"].fillna("unknown") + "). Genres: " + df["genres"]
        + ". Popularity " + df["popularity"].astype(str) + "/100"
        + ", danceability " + df["danceability"].round(2).astype(str)
        + ", energy " + df["energy"].round(2).astype(str)
        + ", valence " + df["valence"].round(2).astype(str)
        + ", tempo " + df["tempo"].round(0).astype(int).astype(str) + " BPM"
        + ", " + np.where(df["explicit"], "explicit", "not explicit") + "."
    )
    return cards.tolist(), df.reset_index()


class KnowledgeBase:
    def __init__(self, device=None):
        self.encoder = SentenceTransformer(ENCODER, device=device)
        os.makedirs(CACHE, exist_ok=True)
        self.report = report_chunks()
        self.songs, self.song_table = song_cards()
        self.report_emb = self._embed("report", self.report)
        self.song_emb = self._embed("songs", self.songs)

    def _embed(self, name, texts):
        path = os.path.join(CACHE, f"{name}.npy")
        if os.path.exists(path):
            emb = np.load(path)
            if len(emb) == len(texts):
                return emb
        emb = self.encoder.encode(texts, batch_size=256, normalize_embeddings=True,
                                  show_progress_bar=len(texts) > 1000)
        np.save(path, emb)
        return emb

    def search(self, query, k_report=4, k_songs=5):
        q = self.encoder.encode([query], normalize_embeddings=True)[0]
        r_scores = self.report_emb @ q                       # cosine similarity (unit vectors)
        s_scores = self.song_emb @ q
        r_idx = np.argsort(-r_scores)[:k_report]
        s_idx = np.argsort(-s_scores)[:k_songs]
        return ([(int(i), float(r_scores[i]), self.report[i]) for i in r_idx],
                [(int(i), float(s_scores[i]), self.songs[i]) for i in s_idx])
