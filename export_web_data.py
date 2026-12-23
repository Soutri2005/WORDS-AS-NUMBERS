"""Export a compact JSON bundle of real GloVe vectors and verified results
for the static interactive web app (index.html).

Run once after words_as_numbers.py:
    python export_web_data.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import gensim.downloader as api
import numpy as np
from sklearn.decomposition import PCA

from words_as_numbers import (
    BONUS_SIMILARITY_PAIRS,
    CORE_WORDS,
    DEFAULT_MODEL,
    SIMILARITY_PAIRS,
    WORD_GROUPS,
    cosine_similarity,
    resolve_word,
)

# Extra curated words so users can play with analogies, similarities, and clusters
PLAYGROUND_WORDS: List[str] = [
    # Royalty & Family
    "king", "queen", "man", "woman", "prince", "princess", "emperor", "empress",
    "throne", "kingdom", "ruler", "monarch", "father", "mother", "brother", "sister",
    "son", "daughter", "uncle", "aunt", "boy", "girl", "husband", "wife",
    # Countries & Capitals
    "india", "delhi", "indian", "pakistan", "bangladesh", "malaysia", "indonesia", "thailand",
    "france", "paris", "french", "england", "london", "english", "italy", "rome", "italian",
    "germany", "berlin", "spain", "madrid", "japan", "tokyo", "china", "beijing", "russia", "moscow",
    # Animals
    "cat", "dog", "lion", "tiger", "elephant", "wolf", "bear", "horse", "rabbit",
    "monkey", "bird", "fish", "whale", "eagle", "snake", "cow", "sheep",
    # Vehicles & Objects
    "car", "truck", "bus", "train", "bicycle", "airplane", "ship", "computer", "phone", "book",
    # Fruits & Food
    "apple", "banana", "orange", "mango", "grape", "pear", "peach", "strawberry",
    "cherry", "lemon", "pineapple", "water", "coffee", "tea",
    # Professions & Concepts
    "doctor", "nurse", "teacher", "student", "happy", "sad", "big", "small", "hot", "cold",
    "walk", "walked", "run", "ran", "good", "better", "bad", "worse",
]


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    summary_path = root / "outputs" / "results_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    print(f"Loading cached model '{DEFAULT_MODEL}'...")
    model = api.load(DEFAULT_MODEL)

    # Include all playground words + assignment core words + top neighbors of king & india
    word_set = set(PLAYGROUND_WORDS) | set(CORE_WORDS)
    for grp_words in WORD_GROUPS.values():
        word_set.update(grp_words)
    for query in ("king", "india"):
        for w, _ in summary["most_similar"][query]:
            word_set.add(w)
    for expr_info in summary["analogies"].values():
        for w, _ in expr_info["top_5"]:
            word_set.add(w)

    vectors: Dict[str, List[float]] = {}
    for w in sorted(word_set):
        try:
            key = resolve_word(model, w)
        except KeyError:
            continue
        vectors[w.lower()] = [round(float(x), 4) for x in model[key]]

    # Precompute 2D PCA coordinates for the 3 assignment word groups
    cluster_words, cluster_labels, cluster_vecs = [], [], []
    for grp, items in WORD_GROUPS.items():
        for w in items:
            cluster_words.append(w)
            cluster_labels.append(grp)
            cluster_vecs.append(model[resolve_word(model, w)])

    pca_clusters = PCA(n_components=2, random_state=42)
    coords_clusters = pca_clusters.fit_transform(np.vstack(cluster_vecs))
    cluster_points = [
        {
            "word": cluster_words[i],
            "group": cluster_labels[i],
            "x": round(float(coords_clusters[i, 0]), 4),
            "y": round(float(coords_clusters[i, 1]), 4),
        }
        for i in range(len(cluster_words))
    ]

    # Precompute 2D PCA coordinates for analogy panels
    analogy_geometries = {}
    for key_id, words, expr in [
        ("royalty", ["king", "queen", "man", "woman"], ("king", "man", "woman")),
        ("capitals", ["paris", "france", "rome", "italy", "london", "england"], ("paris", "france", "italy")),
    ]:
        aw, bw, cw = expr
        result_vec = model[resolve_word(model, aw)] - model[resolve_word(model, bw)] + model[resolve_word(model, cw)]
        all_labels = words + ["computed"]
        all_vecs = np.vstack([model[resolve_word(model, w)] for w in words] + [result_vec])
        p = PCA(n_components=2, random_state=42)
        c = p.fit_transform(all_vecs)
        analogy_geometries[key_id] = {
            "explained_pct": [round(float(v), 2) for v in (p.explained_variance_ratio_ * 100.0)],
            "points": {
                all_labels[i]: {"x": round(float(c[i, 0]), 4), "y": round(float(c[i, 1]), 4)}
                for i in range(len(all_labels))
            },
        }

    bundle = {
        "model": DEFAULT_MODEL,
        "vocab_size": summary["vocab_size"],
        "vector_size": summary["vector_size"],
        "playground_vocab_size": len(vectors),
        "author": "Soutri Bose",
        "title": "Words as Numbers: King - Man + Woman = ?",
        "verified": {
            "king_vector": summary["king_vector"],
            "king_stats": summary["king_stats"],
            "core_previews": summary["core_previews"],
            "most_similar": summary["most_similar"],
            "similarity_pairs": summary["similarity_pairs"],
            "analogies": summary["analogies"],
            "pca_explained_variance_pct": summary["pca_explained_variance_pct"],
            "word_groups": WORD_GROUPS,
            "cluster_points": cluster_points,
            "analogy_geometries": analogy_geometries,
        },
        "vectors": vectors,
    }

    out_path = data_dir / "embeddings.json"
    out_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024
    print(f"Exported {len(vectors)} word vectors to {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
