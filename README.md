# Words as Numbers: King − Man + Woman = ?

**Topic:** Embeddings — How Text Becomes Vectors (Word2Vec Intuition)  
**Author:** Soutri Bose  
**Stack:** Python, `gensim`, `scikit-learn` (PCA), `matplotlib`, `numpy` (CPU-only)  
**Live Interactive Demo:** [words-as-numbers-soutri.netlify.app](https://words-as-numbers-soutri.netlify.app)

An interactive exploration of how words are represented as dense numerical vectors so that **similar meaning corresponds to nearby numbers in vector space**.

---

## Key Concepts Demonstrated

1. **Words as Numbers:** Every word in a pretrained model (`glove-wiki-gigaword-50`, 400,000 words) is represented by a list of **50 floating-point numbers** (or 300 in `word2vec-google-news-300`).
2. **Distributional Hypothesis:** *"You shall know a word by the company it keeps."* Words that appear in similar contexts receive similar vector coordinates.
3. **Cosine Similarity:** Closeness in meaning is measured by the angle between two vectors:
   $$\text{cosine\_similarity}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \, \|\mathbf{b}\|}$$
   - `1.0` = same direction (very similar meaning)
   - `0.0` = orthogonal (unrelated)
4. **Vector Arithmetic (Analogies):** Semantic relationships appear as consistent directions in embedding space:
   - $\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} \approx \vec{\text{queen}}$
   - $\vec{\text{paris}} - \vec{\text{france}} + \vec{\text{italy}} \approx \vec{\text{rome}}$
5. **Dimensionality Reduction (PCA):** Reduces 50D word vectors to 2D so we can visually inspect semantic clusters (`Countries`, `Animals`, `Fruits`).

---

## Project Structure

```text
words-as-numbers/
├── index.html                  # Live interactive web app (GitHub Pages & Netlify ready)
├── data/embeddings.json        # Compact real GloVe-50 vector bundle (118 words, ~48 KB)
├── export_web_data.py          # Regenerates data/embeddings.json from cached model
├── words_as_numbers.py         # Main CLI script (prints all outputs & saves plots)
├── words_as_numbers.ipynb      # Ready-to-run Google Colab / Kaggle / Jupyter notebook
├── .github/workflows/pages.yml # Auto-deploy workflow for GitHub Pages
├── netlify.toml                # Static deploy configuration for Netlify
├── requirements.txt            # Python dependencies
├── VIDEO_SCRIPT_10MIN.md       # Natural ~10-minute presentation & voiceover script
├── README.md                   # Project overview & results
└── outputs/
    ├── word_clusters_pca.png       # 2D PCA cluster plot (Countries, Animals, Fruits)
    ├── analogy_vector_diagram.png  # Parallelogram geometry of both analogies
    ├── vector_heatmap.png          # Raw 50D vectors visualized as a color heatmap
    ├── similarity_comparison.png   # Bar chart comparing cosine similarities
    └── results_summary.json        # Structured numeric results
```

### Live Interactive Web App
Serve locally with:
```bash
python -m http.server 8000
```
Then open `http://localhost:8000` to inspect vectors, test cosine similarity, build custom analogies (`A − B + C`), and explore the 2D PCA clusters interactively. Deployable directly via **GitHub Pages** (`.github/workflows/pages.yml`) or **Netlify** (`netlify.toml`).

---

## How to Run Locally (CPU-Only)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run with default model (glove-wiki-gigaword-50, ~65 MB, fast)
python words_as_numbers.py

# Optional: Save plots without opening GUI windows
python words_as_numbers.py --no-show

# Optional: Run with the original Google News Word2Vec model (~1.6 GB, 300D)
python words_as_numbers.py --model word2vec-google-news-300
```

> **Note:** On the first run, `gensim.downloader` downloads the model and caches it locally in `~/gensim-data`. Subsequent runs load offline in seconds.

### Run on Google Colab / Kaggle
Open [`words_as_numbers.ipynb`](words_as_numbers.ipynb) directly in Google Colab or Kaggle, uncomment the `!pip install` cell, and click **Run All**.

---

## Verified Results (`glove-wiki-gigaword-50`)

- **Model:** 400,000 words, 50 dimensions per word
- **Vector of `'king'`:** shape `(50,)`, min `-2.2230`, max `1.9927`, mean `-0.0658`, L2 norm `5.3745`
- **Top 5 `most_similar('king')`:** `prince` (0.8236), `queen` (0.7839), `ii` (0.7746), `emperor` (0.7736), `son` (0.7667)
- **Top 5 `most_similar('india')`:** `indian` (0.8649), `pakistan` (0.8530), `malaysia` (0.8167), `bangladesh` (0.8154), `delhi` (0.8143)
- **Similarity Pair Comparison:**
  - `similarity('cat', 'dog')` = **0.9218**
  - `similarity('cat', 'car')` = **0.3638**
  - Margin: **+0.5580** (`cat` and `dog` are far closer than `cat` and `car`)
- **Analogies:**
  - `king - man + woman` → **`queen`** (`0.8524` via `most_similar`, `0.8610` direct raw cosine)
  - `paris - france + italy` → **`rome`** (`0.8466` via `most_similar`, `0.8379` direct raw cosine)
- **PCA 2D Clusters:** PC1 explains **29.86%**, PC2 explains **19.74%** (**49.60%** total variance across the 15 words in 3 groups).

---

## Generated Visualizations

### 1. 2D PCA Word Clusters (Countries, Animals, Fruits)
![2D PCA Word Clusters](outputs/word_clusters_pca.png)

### 2. Analogy Vector Geometry
![Analogy Vector Diagram](outputs/analogy_vector_diagram.png)

### 3. Words as Numbers — Vector Heatmap
![Vector Heatmap](outputs/vector_heatmap.png)

### 4. Cosine Similarity Comparison
![Similarity Comparison](outputs/similarity_comparison.png)
