"""
Words as Numbers: King - Man + Woman = ?
Topic: Embeddings - How Text Becomes Vectors (Word2Vec Intuition)
Author: Soutri Bose

Loads pretrained word embeddings using gensim, inspects raw word vectors,
finds nearest neighbors, compares cosine similarities, solves word analogies,
and visualizes semantic clusters and analogy geometry in 2D using PCA.

Usage:
    python words_as_numbers.py
    python words_as_numbers.py --model word2vec-google-news-300
    python words_as_numbers.py --no-show
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import gensim.downloader as api
import matplotlib
import numpy as np
from sklearn.decomposition import PCA

# Use a consistent non-overlapping matplotlib font setup and allow headless execution.
if "--no-show" in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "glove-wiki-gigaword-50"

CORE_WORDS = [
    "king",
    "queen",
    "man",
    "woman",
    "paris",
    "france",
    "london",
    "england",
]

SIMILARITY_PAIRS = [
    ("cat", "dog"),
    ("cat", "car"),
]

BONUS_SIMILARITY_PAIRS = [
    ("king", "queen"),
    ("king", "man"),
    ("paris", "france"),
    ("london", "england"),
    ("king", "banana"),
]

WORD_GROUPS: Dict[str, List[str]] = {
    "Countries": ["india", "france", "england", "italy", "japan"],
    "Animals": ["cat", "dog", "lion", "tiger", "elephant"],
    "Fruits": ["apple", "banana", "orange", "mango", "grape"],
}

GROUP_COLORS: Dict[str, str] = {
    "Countries": "#2563EB",  # blue
    "Animals": "#059669",    # emerald green
    "Fruits": "#DC2626",     # crimson red
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def resolve_word(model, word: str) -> str:
    """Resolve a word key across lowercase (GloVe) and cased (Word2Vec) models."""
    for candidate in (word, word.lower(), word.title(), word.upper()):
        if candidate in model.key_to_index:
            return candidate
    raise KeyError(f"Word '{word}' not found in model vocabulary.")


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity manually to mirror the mathematical formula."""
    dot_product = float(np.dot(vec_a, vec_b))
    norm_product = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if norm_product == 0.0:
        return 0.0
    return dot_product / norm_product


def print_header(title: str) -> None:
    """Print a clean section banner."""
    bar = "=" * 72
    print(f"\n{bar}\n{title}\n{bar}")


def draw_confidence_ellipse(
    ax: plt.Axes,
    points: np.ndarray,
    color: str,
    n_std: float = 2.0,
) -> None:
    """Draw a subtle shaded ellipse around a 2D cluster of points."""
    if len(points) < 3:
        return
    mean = points.mean(axis=0)
    cov = np.cov(points, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = eigenvalues.argsort()[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    eigenvalues = np.maximum(eigenvalues, 1e-6)

    angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(eigenvalues)
    ellipse = Ellipse(
        xy=mean,
        width=width,
        height=height,
        angle=angle,
        facecolor=color,
        edgecolor=color,
        alpha=0.10,
        linewidth=1.5,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(ellipse)


def label_offset_map(words: List[str], coords: np.ndarray) -> Dict[str, Tuple[float, float]]:
    """Assign readable label offsets so nearby word annotations do not overlap."""
    offsets: Dict[str, Tuple[float, float]] = {}
    x_span = float(np.ptp(coords[:, 0])) or 1.0
    y_span = float(np.ptp(coords[:, 1])) or 1.0

    # Custom collision-free offsets for the default 3-group cluster plot
    custom_offsets = {
        "apple": (-20.0, 9.0),
        "orange": (0.0, -14.0),
        "banana": (0.0, 11.0),
        "grape": (0.0, 11.0),
        "mango": (-12.0, -14.0),
        "elephant": (0.0, -14.0),
        "cat": (0.0, 11.0),
        "dog": (-10.0, -14.0),
        "lion": (0.0, 11.0),
        "tiger": (0.0, 11.0),
        "india": (0.0, -14.0),
        "england": (-14.0, 11.0),
        "japan": (12.0, 11.0),
        "italy": (-10.0, 11.0),
        "france": (0.0, 11.0),
    }

    for i, word in enumerate(words):
        if word.lower() in custom_offsets:
            offsets[word] = custom_offsets[word.lower()]

    if len(offsets) == len(words):
        return offsets

    # Sort by y coordinate and alternate nudge directions for close points.
    idx_order = np.argsort(coords[:, 1])
    placed: List[np.ndarray] = []
    candidate_steps = [
        (0.0, 10.0),
        (0.0, -14.0),
        (10.0, 6.0),
        (-10.0, 6.0),
        (10.0, -10.0),
        (-10.0, -10.0),
        (14.0, 0.0),
        (-14.0, 0.0),
    ]

    for idx in idx_order:
        word = words[idx]
        pt = coords[idx]
        chosen = (0.0, 10.0)
        for dx, dy in candidate_steps:
            # Rough collision check in normalized plot space
            test_pt = pt + np.array([dx * x_span / 350.0, dy * y_span / 350.0])
            if all(np.linalg.norm((test_pt - p) / [x_span, y_span]) > 0.075 for p in placed):
                chosen = (dx, dy)
                placed.append(test_pt)
                break
        else:
            placed.append(pt)
        offsets[word] = chosen
    return offsets


# ---------------------------------------------------------------------------
# Visualization builders
# ---------------------------------------------------------------------------
def plot_word_clusters(
    model,
    model_name: str,
    output_path: Path,
) -> Tuple[List[float], Dict[str, List[float]]]:
    """Reduce 3 word groups to 2D via PCA and plot them with distinct colors."""
    words: List[str] = []
    labels: List[str] = []
    vectors: List[np.ndarray] = []

    for group_name, group_words in WORD_GROUPS.items():
        for w in group_words:
            key = resolve_word(model, w)
            words.append(w)
            labels.append(group_name)
            vectors.append(model[key])

    matrix = np.vstack(vectors)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(matrix)
    explained = (pca.explained_variance_ratio_ * 100.0).tolist()
    offsets = label_offset_map(words, coords)

    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    for group_name, group_words in WORD_GROUPS.items():
        idxs = [i for i, lbl in enumerate(labels) if lbl == group_name]
        pts = coords[idxs]
        color = GROUP_COLORS[group_name]

        draw_confidence_ellipse(ax, pts, color=color, n_std=1.85)
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=115,
            c=color,
            edgecolors="white",
            linewidths=1.8,
            label=f"{group_name} ({len(group_words)} words)",
            zorder=3,
        )

        # Plot subtle centroid marker for each group
        centroid = pts.mean(axis=0)
        ax.scatter(
            centroid[0],
            centroid[1],
            marker="X",
            s=95,
            c=color,
            edgecolors="#0F172A",
            linewidths=0.9,
            alpha=0.85,
            zorder=4,
        )

        for i in idxs:
            w = words[i]
            dx, dy = offsets[w]
            ax.annotate(
                w.capitalize(),
                xy=(coords[i, 0], coords[i, 1]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="semibold",
                color="#0F172A",
                zorder=5,
            )

    ax.set_title(
        f"2D PCA Projection of Word Embeddings ({model_name})\n"
        "Similar Meaning = Nearby Vectors in Space",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.set_xlabel(f"Principal Component 1 ({explained[0]:.1f}% variance explained)", fontsize=11, color="#334155")
    ax.set_ylabel(f"Principal Component 2 ({explained[1]:.1f}% variance explained)", fontsize=11, color="#334155")
    ax.grid(True, linestyle=":", linewidth=0.8, color="#CBD5E1", zorder=0)
    ax.axhline(0, color="#94A3B8", linewidth=0.8, linestyle="-", alpha=0.45, zorder=0)
    ax.axvline(0, color="#94A3B8", linewidth=0.8, linestyle="-", alpha=0.45, zorder=0)

    legend = ax.legend(
        title="Semantic Groups (X = group centroid)",
        title_fontsize=10,
        fontsize=10,
        loc="best",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
    )
    legend.get_frame().set_alpha(0.95)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#94A3B8")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")

    coord_map = {w: [round(float(coords[i, 0]), 4), round(float(coords[i, 1]), 4)] for i, w in enumerate(words)}
    return [round(v, 2) for v in explained], coord_map


def plot_analogy_geometry(model, model_name: str, output_path: Path) -> None:
    """Visualize the two analogies as vector parallelograms in 2D PCA space."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    panels = [
        {
            "title": "Royalty & Gender Analogy\nking - man + woman ≈ queen",
            "words": ["king", "queen", "man", "woman"],
            "pairs": [("man", "woman", "#2563EB"), ("king", "queen", "#2563EB")],
            "offset_pairs": [("man", "king", "#64748B"), ("woman", "queen", "#64748B")],
            "expr": ("king", "man", "woman"),
            "target": "queen",
        },
        {
            "title": "Capital & Country Analogy\nparis - france + italy ≈ rome",
            "words": ["paris", "france", "rome", "italy", "london", "england"],
            "pairs": [
                ("france", "paris", "#059669"),
                ("italy", "rome", "#059669"),
                ("england", "london", "#059669"),
            ],
            "offset_pairs": [],
            "expr": ("paris", "france", "italy"),
            "target": "rome",
        },
    ]

    for ax, panel in zip(axes, panels):
        ax.set_facecolor("#F8FAFC")
        a_word, b_word, c_word = panel["expr"]
        resolved = {w: resolve_word(model, w) for w in panel["words"]}
        expr_vec = model[resolved[a_word]] - model[resolved[b_word]] + model[resolved[c_word]]

        all_labels = panel["words"] + ["result"]
        all_vecs = np.vstack([model[resolved[w]] for w in panel["words"]] + [expr_vec])

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(all_vecs)
        explained = pca.explained_variance_ratio_ * 100.0
        pos = {lbl: coords[i] for i, lbl in enumerate(all_labels)}

        # Draw relationship arrows
        for start_w, end_w, color in panel["pairs"]:
            ax.annotate(
                "",
                xy=pos[end_w],
                xytext=pos[start_w],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2, shrinkA=6, shrinkB=6),
                zorder=2,
            )

        for start_w, end_w, color in panel["offset_pairs"]:
            ax.plot(
                [pos[start_w][0], pos[end_w][0]],
                [pos[start_w][1], pos[end_w][1]],
                color=color,
                linestyle="--",
                linewidth=1.3,
                alpha=0.7,
                zorder=1,
            )

        # Plot real word points with clean, arrow-safe label placement
        below_words = {"king", "man", "england", "france", "italy"}
        for w in panel["words"]:
            p = pos[w]
            point_color = "#DC2626" if w == panel["target"] else "#0F172A"
            ax.scatter(p[0], p[1], s=110, c=point_color, edgecolors="white", linewidths=1.6, zorder=4)
            y_off = -15 if w in below_words else 11
            ax.annotate(
                w.capitalize(),
                xy=p,
                xytext=(0, y_off),
                textcoords="offset points",
                ha="center",
                fontsize=10.5,
                fontweight="bold" if w == panel["target"] else "semibold",
                color=point_color,
                zorder=5,
            )

        # Plot computed analogy vector point
        rp = pos["result"]
        ax.scatter(
            rp[0],
            rp[1],
            marker="*",
            s=270,
            c="#F59E0B",
            edgecolors="#78350F",
            linewidths=1.2,
            label=f"{a_word} - {b_word} + {c_word}",
            zorder=6,
        )
        ax.annotate(
            "Computed\nVector",
            xy=rp,
            xytext=(0, -22),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="#92400E",
            fontweight="semibold",
            zorder=6,
        )

        ax.set_title(panel["title"], fontsize=12, fontweight="bold", color="#0F172A", pad=10)
        ax.set_xlabel(f"PC1 ({explained[0]:.1f}% var.)", fontsize=10, color="#334155")
        ax.set_ylabel(f"PC2 ({explained[1]:.1f}% var.)", fontsize=10, color="#334155")
        ax.grid(True, linestyle=":", linewidth=0.8, color="#CBD5E1", zorder=0)
        ax.legend(loc="best", fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#94A3B8")

    fig.suptitle(
        f"How Vector Arithmetic Solves Word Analogies ({model_name})",
        fontsize=14.5,
        fontweight="bold",
        color="#0F172A",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")


def plot_vector_heatmap(model, model_name: str, output_path: Path, max_dims: int = 50) -> None:
    """Visualize the raw numbers behind words as a color-coded barcode/heatmap."""
    display_words = ["king", "man", "woman", "queen", "paris", "france", "london", "england"]
    rows = []
    row_labels = []

    king_v = model[resolve_word(model, "king")]
    man_v = model[resolve_word(model, "man")]
    woman_v = model[resolve_word(model, "woman")]
    computed = king_v - man_v + woman_v

    for w in display_words:
        rows.append(model[resolve_word(model, w)][:max_dims])
        row_labels.append(w.capitalize())
        if w == "queen":
            rows.append(computed[:max_dims])
            row_labels.append("king-man+woman")

    data = np.vstack(rows)
    vmax = float(np.percentile(np.abs(data), 98))

    fig, ax = plt.subplots(figsize=(13.2, 5.2), dpi=300)
    im = ax.imshow(data, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10.5, fontweight="semibold", color="#0F172A")
    shown_dims = data.shape[1]
    step = 5 if shown_dims >= 25 else 2
    ax.set_xticks(range(0, shown_dims, step))
    ax.set_xticklabels([str(i) for i in range(0, shown_dims, step)], fontsize=9, color="#334155")
    ax.set_xlabel(f"Embedding Dimension Index (first {shown_dims} of {model.vector_size})", fontsize=10.5, color="#334155")
    ax.set_title(
        f"Words as Numbers: Visual Heatmap of Word Vectors ({model_name})\n"
        "Compare the 'Queen' row with 'king - man + woman' right below it",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )

    # Subtle separator lines to highlight analogy rows vs country/city rows
    ax.axhline(4.5, color="#0F172A", linewidth=1.6, linestyle="-")
    cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.02)
    cbar.set_label("Dimension Value", fontsize=10, color="#334155")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")


def plot_similarity_comparison(
    pair_scores: List[Tuple[str, str, float, bool]],
    model_name: str,
    output_path: Path,
) -> None:
    """Create a horizontal bar chart contrasting related vs unrelated word pairs."""
    labels = [f"{a}  ↔  {b}" for a, b, _, _ in pair_scores][::-1]
    scores = [s for _, _, s, _ in pair_scores][::-1]
    is_core = [c for _, _, _, c in pair_scores][::-1]

    colors = []
    for (a, b, score, core) in pair_scores[::-1]:
        if core and (a, b) == ("cat", "dog"):
            colors.append("#059669")  # highlight related core pair
        elif core and (a, b) == ("cat", "car"):
            colors.append("#DC2626")  # highlight unrelated core pair
        elif score >= 0.6:
            colors.append("#2563EB")
        else:
            colors.append("#94A3B8")

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    bars = ax.barh(labels, scores, color=colors, edgecolor="white", height=0.62, zorder=3)
    for bar, score, core in zip(bars, scores, is_core):
        x_pos = score + 0.015 if score >= 0 else score - 0.015
        ha = "left" if score >= 0 else "right"
        weight = "bold" if core else "semibold"
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.4f}",
            va="center",
            ha=ha,
            fontsize=10,
            fontweight=weight,
            color="#0F172A",
        )

    ax.set_xlim(min(-0.1, min(scores) - 0.15), 1.08)
    ax.axvline(0, color="#64748B", linewidth=0.9, zorder=2)
    ax.grid(axis="x", linestyle=":", linewidth=0.8, color="#CBD5E1", zorder=0)
    ax.set_xlabel("Cosine Similarity  (1.0 = identical direction, 0.0 = unrelated)", fontsize=10.5, color="#334155")
    ax.set_title(
        f"Cosine Similarity Between Word Pairs ({model_name})\n"
        "Related words (cat ↔ dog) score much higher than unrelated words (cat ↔ car)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#94A3B8")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------
def run(model_name: str, output_dir: Path, show_plots: bool = True) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load pretrained word vectors
    print_header(f"1. Loading Pretrained Model: '{model_name}'")
    print("Note: The first run downloads the model and caches it locally in ~/gensim-data.")
    model = api.load(model_name)
    print(f"Model loaded successfully!")
    print(f"  Vocabulary size   : {len(model.key_to_index):,} words")
    print(f"  Vector dimensions : {model.vector_size} numbers per word")

    # 2. Words as numbers (print full vector of 'king' + previews of core words)
    print_header("2. Words as Numbers: Inspecting the Vector of 'king'")
    king_key = resolve_word(model, "king")
    king_vec = model[king_key]
    print(f"vector['{king_key}'] shape = {king_vec.shape}, dtype = {king_vec.dtype}")
    print(f"  Min = {king_vec.min():.4f}, Max = {king_vec.max():.4f}, "
          f"Mean = {king_vec.mean():.4f}, L2 Norm = {np.linalg.norm(king_vec):.4f}\n")
    np.set_printoptions(precision=4, suppress=True, linewidth=84)
    print(f"Full vector for '{king_key}' ({len(king_vec)} dimensions):")
    print(king_vec)

    print("\nFirst 8 numbers for each core assignment word:")
    core_previews = {}
    for w in CORE_WORDS:
        k = resolve_word(model, w)
        v = model[k]
        preview = [round(float(x), 4) for x in v[:8]]
        core_previews[w] = preview
        print(f"  {w:<10}: {preview}  ...  (norm={np.linalg.norm(v):.3f})")

    # 3. Nearest neighbors: most_similar('king') and most_similar('india')
    print_header("3. Finding Similar Words (Nearest Neighbors)")
    similar_results: Dict[str, List[Tuple[str, float]]] = {}
    for query_word in ("king", "india"):
        q_key = resolve_word(model, query_word)
        neighbors = model.most_similar(q_key, topn=10)
        similar_results[query_word] = [(w, round(float(s), 4)) for w, s in neighbors]
        print(f"\nTop 10 words most similar to '{query_word}':")
        for rank, (word, score) in enumerate(neighbors, start=1):
            bar = "#" * max(1, int(score * 25))
            print(f"  {rank:>2}. {word:<15} {score:.4f}  {bar}")

    # 4. Pairwise cosine similarities
    print_header("4. Similarity Comparison: (cat, dog) vs (cat, car)")
    all_pair_scores: List[Tuple[str, str, float, bool]] = []

    core_scores = {}
    for a, b in SIMILARITY_PAIRS:
        ka, kb = resolve_word(model, a), resolve_word(model, b)
        sim_gensim = float(model.similarity(ka, kb))
        sim_manual = cosine_similarity(model[ka], model[kb])
        core_scores[(a, b)] = sim_gensim
        all_pair_scores.append((a, b, sim_gensim, True))
        print(f"  similarity('{a}', '{b}') = {sim_gensim:.4f}   (manual cosine check: {sim_manual:.4f})")

    diff = core_scores[("cat", "dog")] - core_scores[("cat", "car")]
    print(f"\n  --> Proof: sim(cat, dog) - sim(cat, car) = {diff:+.4f}")
    if diff > 0:
        print("  --> CONFIRMED: 'cat' and 'dog' are much closer in vector space than 'cat' and 'car'!")

    print("\nAdditional reference pairs for intuition:")
    for a, b in BONUS_SIMILARITY_PAIRS:
        ka, kb = resolve_word(model, a), resolve_word(model, b)
        sim = float(model.similarity(ka, kb))
        all_pair_scores.append((a, b, sim, False))
        print(f"  similarity('{a}', '{b}') = {sim:.4f}")

    # 5. Word analogies
    print_header("5. Solving Word Analogies with Vector Arithmetic")
    analogy_tasks = [
        ("king - man + woman", ["king", "woman"], ["man"], "queen"),
        ("paris - france + italy", ["paris", "italy"], ["france"], "rome"),
    ]
    analogy_summary = {}

    for label, pos_words, neg_words, expected in analogy_tasks:
        pos_keys = [resolve_word(model, w) for w in pos_words]
        neg_keys = [resolve_word(model, w) for w in neg_words]
        results = model.most_similar(positive=pos_keys, negative=neg_keys, topn=5)
        top_word, top_score = results[0]

        # Manual vector arithmetic check against expected answer
        manual_vec = sum(model[k] for k in pos_keys) - sum(model[k] for k in neg_keys)
        expected_key = resolve_word(model, expected)
        direct_cos = cosine_similarity(manual_vec, model[expected_key])

        print(f"\nAnalogy: {label} = ?")
        print(f"  Top answer: '{top_word}' (cosine similarity = {top_score:.4f})")
        print(f"  Direct cos({label}, '{expected}') = {direct_cos:.4f}")
        print("  Top 5 candidates:")
        for rank, (word, score) in enumerate(results, start=1):
            marker = "  <-- expected" if word.lower() == expected.lower() else ""
            print(f"    {rank}. {word:<15} {score:.4f}{marker}")

        analogy_summary[label] = {
            "top_answer": top_word,
            "top_score": round(float(top_score), 4),
            "expected": expected,
            "direct_cosine_to_expected": round(float(direct_cos), 4),
            "top_5": [(w, round(float(s), 4)) for w, s in results],
        }

    # 6. PCA 2D projection & plots
    print_header("6. PCA 2D Projection & Generating Plots")
    clusters_path = output_dir / "word_clusters_pca.png"
    analogy_path = output_dir / "analogy_vector_diagram.png"
    heatmap_path = output_dir / "vector_heatmap.png"
    similarity_path = output_dir / "similarity_comparison.png"

    explained_var, pca_coords = plot_word_clusters(model, model_name, clusters_path)
    plot_analogy_geometry(model, model_name, analogy_path)
    plot_vector_heatmap(model, model_name, heatmap_path, max_dims=min(50, model.vector_size))
    plot_similarity_comparison(all_pair_scores, model_name, similarity_path)

    print(f"PCA explained variance (2D clusters plot): PC1 = {explained_var[0]:.2f}%, "
          f"PC2 = {explained_var[1]:.2f}%, Total = {sum(explained_var):.2f}%")
    print(f"Saved plot: {clusters_path}")
    print(f"Saved plot: {analogy_path}")
    print(f"Saved plot: {heatmap_path}")
    print(f"Saved plot: {similarity_path}")

    summary = {
        "model": model_name,
        "vocab_size": int(len(model.key_to_index)),
        "vector_size": int(model.vector_size),
        "king_vector": [round(float(x), 4) for x in king_vec],
        "king_stats": {
            "min": round(float(king_vec.min()), 4),
            "max": round(float(king_vec.max()), 4),
            "mean": round(float(king_vec.mean()), 4),
            "l2_norm": round(float(np.linalg.norm(king_vec)), 4),
        },
        "core_previews": core_previews,
        "most_similar": similar_results,
        "similarity_pairs": [
            {"word_a": a, "word_b": b, "score": round(s, 4), "core": c}
            for a, b, s, c in all_pair_scores
        ],
        "analogies": analogy_summary,
        "pca_explained_variance_pct": explained_var,
        "pca_coords": pca_coords,
        "word_groups": WORD_GROUPS,
    }

    summary_path = output_dir / "results_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary JSON: {summary_path}")

    if show_plots:
        plt.show()
    else:
        plt.close("all")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Words as Numbers: Explore pretrained Word2Vec/GloVe embeddings."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=(
            "Pretrained gensim model name (default: 'glove-wiki-gigaword-50', ~65 MB). "
            "You can also pass 'word2vec-google-news-300' (~1.6 GB)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where plots and results_summary.json will be saved.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plots to disk without opening interactive matplotlib windows.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    run(model_name=args.model, output_dir=args.output_dir, show_plots=not args.no_show)
