"""Pure-Python scorer for the exported gradient boosting model (no third-party packages)."""
import math


class Scorer:
    def __init__(self, model):
        self.m = model
        self.features = model["features"]
        self.audio = model["audio_features"]
        self.genres = self.features[len(self.audio):]
        self.genre_pos = {g: i for i, g in enumerate(self.features)}

    def vector(self, song):
        """song: dict with the 14 audio fields plus "genres" (list of genre names)."""
        missing = [a for a in self.audio if a not in song]
        if missing:
            raise ValueError(f"missing fields: {', '.join(missing)}")
        x = [float(song[a]) for a in self.audio] + [0.0] * len(self.genres)
        unknown = []
        for g in song.get("genres", []):
            if g in self.genre_pos:
                x[self.genre_pos[g]] = 1.0
            else:
                unknown.append(g)
        return x, unknown

    def prob_from_vector(self, x):
        raw = self.m["baseline"]
        for t in self.m["trees"]:
            i = 0
            while not t["leaf"][i]:
                v = x[t["f"][i]]
                if v != v:                      # NaN -> follow the trained missing-value direction
                    go_left = t["m"][i]
                else:
                    go_left = v <= t["t"][i]
                i = t["l"][i] if go_left else t["r"][i]
            raw += t["v"][i]
        return 1.0 / (1.0 + math.exp(-raw))
