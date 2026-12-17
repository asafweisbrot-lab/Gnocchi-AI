"""ML themes: conversation text -> TF-IDF char 3-5-grams -> SVD(60) -> k-means (k by silhouette).

Hebrew and English both work with character n-grams. Silhouette was weak (0.14) on the
December log, so read themes as broad groupings. Theme names are assigned by hand.
"""
import re

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize


def _clean(s: str) -> str:
    return re.sub(r"\b[0-9a-f]{20,}\b|\d+", " ", s.lower())[:1500]


def cluster(g: pd.DataFrame, k_range=range(6, 13), seed: int = 0) -> tuple[pd.DataFrame, dict]:
    conv = (g.groupby("conversation_id")
              .agg(text=("prompt_text", " ".join), n=("pid", "size"), first=("time_utc", "min"))
              .reset_index())
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True) \
        .fit_transform(conv.text.map(_clean))
    E = normalize(TruncatedSVD(60, random_state=seed).fit_transform(X))
    best = max(((silhouette_score(E, km.labels_), k, km)
                for k in k_range
                for km in [KMeans(k, n_init=10, random_state=seed).fit(E)]), key=lambda x: x[0])
    sil, k, km = best
    conv["ml_theme_cluster"] = km.labels_
    out = g.merge(conv[["conversation_id", "ml_theme_cluster"]], on="conversation_id", how="left")
    return out, {"k": k, "silhouette": round(float(sil), 3)}


def top_terms(g: pd.DataFrame, n: int = 10) -> dict[int, list[str]]:
    """Top word terms per theme, to help name themes by hand."""
    conv = g.groupby("conversation_id").agg(text=("prompt_text", " ".join), cl=("ml_theme_cluster", "first"))
    tf = TfidfVectorizer(token_pattern=r"[A-Za-z\u0590-\u05FF_][A-Za-z0-9\u0590-\u05FF_]{2,}",
                         max_df=0.4, min_df=2, stop_words="english")
    X = tf.fit_transform(conv.text.map(_clean))
    V = np.array(tf.get_feature_names_out())
    return {int(c): V[np.asarray(X[(conv.cl == c).values].mean(0)).ravel().argsort()[::-1][:n]].tolist()
            for c in sorted(conv.cl.unique())}
