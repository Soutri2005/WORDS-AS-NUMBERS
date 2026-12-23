# 10-Minute Video Walkthrough Script
**Project:** Words as Numbers: `King − Man + Woman = ?`  
**Topic:** Embeddings: How Text Becomes Vectors (Word2Vec Intuition)  
**Presenter:** Soutri Bose  
**Target Length:** ~9.5 – 10.5 minutes (natural, conversational pace — treat these as talking points to explain in your own words, **not** something to read word-for-word!)

---

## Quick Setup Before Recording
1. Open three things side-by-side (or switch smoothly between tabs):
   - Your PPT slides (distributional hypothesis, Word2Vec Skip-gram/CBOW diagram, cosine similarity formula, analogy arithmetic equation, PCA intuition).
   - `words_as_numbers.py` (or `words_as_numbers.ipynb` in VS Code / Colab).
   - The `outputs/` folder with the 4 PNG charts open in an image viewer.
2. Clear your terminal, then run `python words_as_numbers.py --no-show` once right before recording (or live during the demo — since the model is cached locally, it runs in just a few seconds!).
3. Speak naturally, like you are explaining a cool concept to a friend who knows basic Python but has never heard of word embeddings.

---

## Segment 1 — Hook & Introduction *(0:00 – 0:50)*
**On screen:** Title slide + `words_as_numbers.py` or README.

**Key points to say naturally:**
- Hi everyone, I'm Soutri Bose. Today I'm walking through my project **Words as Numbers: King minus Man plus Woman equals what?**
- Start with the core puzzle: *How does a computer understand the meaning of a word?* Computers don't know what a "cat" or a "king" feels like — they only work with numbers.
- If we just assign IDs like `cat = 1`, `dog = 2`, `car = 3`, those numbers are meaningless. `car` looks just as close to `dog` as `cat` does.
- Embeddings solve this by turning every word into a **list of numbers (a vector)** where *position encodes meaning* — so similar words end up near each other.

---

## Segment 2 — PPT Concept Explanation: How Word2Vec Learns Meanings *(0:50 – 2:45)*
**On screen:** Your PPT slides (Distributional Hypothesis + Word2Vec Skip-gram/CBOW diagram + Cosine Similarity formula).

**Key points to cover:**
- **Distributional Hypothesis:** Linguist J. R. Firth summed it up nicely — *"You shall know a word by the company it keeps."* If "cat" and "dog" keep appearing in sentences like *"I fed my ___"* or *"the ___ slept on the sofa"*, their learned vectors end up very close.
- **Word2Vec Intuition:** Explain the two classic ideas briefly:
  - **CBOW (Continuous Bag of Words):** Guess the missing middle word from its surrounding context words.
  - **Skip-gram:** Given one center word, predict the surrounding words around it.
  - Mention that in this project we use pretrained **`glove-wiki-gigaword-50`** (~65 MB, 400k words, 50 numbers per word) because it's fast and CPU-friendly, and our script also supports **`word2vec-google-news-300`** (~1.6 GB, 300 numbers per word) with one flag.
- **Cosine Similarity Formula (write/point to it on the PPT):**
  $$\text{cosine\_similarity}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \, \|\mathbf{b}\|}$$
  - Explain it intuitively: instead of caring about arrow *length*, we measure the **angle** between two arrows. Same direction = `1.0` (very similar); right angle = `0.0` (unrelated); opposite = `-1.0`.
- **PCA Intuition:** Humans can't picture 50 dimensions! PCA finds the **two directions with the most spread (variance)** so we can squash 50D vectors onto a flat 2D screen while keeping as much group structure as possible.

---

## Segment 3 — Implementation Approach & Important Code Walkthrough *(2:45 – 5:00)*
**On screen:** Scroll through `words_as_numbers.py` (or `words_as_numbers.ipynb`).

**Highlight 4 specific pieces of code:**
1. **Loading the model (`api.load(model_name)`):**
   - One line loads 400,000 word vectors. Point out `resolve_word()` — a small helper that handles lowercase GloVe words and cased Word2Vec words automatically so the script is model-agnostic.
2. **Manual `cosine_similarity(vec_a, vec_b)` function:**
   - Show how it directly mirrors the PPT formula: `np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))`. That way you prove gensim's `model.similarity()` isn't magic — it's literally that formula.
3. **Analogy computation (`model.most_similar(positive=..., negative=...)`):**
   - Explain why `positive=['king', 'woman'], negative=['man']` translates mathematically to `king - man + woman`.
   - Bonus detail that shows deep understanding: mention why gensim's score (`0.8524`) is slightly different from the raw manual vector cosine (`0.8610`) — gensim unit-normalizes each input vector before adding/subtracting so no single word's magnitude dominates!
4. **PCA projection (`PCA(n_components=2)`):**
   - Show stacking the 15 word vectors (`Countries`, `Animals`, `Fruits`) into a matrix of shape `(15, 50)`, calling `fit_transform`, and plotting the resulting `(15, 2)` coordinates with color-coded ellipses and centroids.

---

## Segment 4 — Live Project Demo *(5:00 – 7:45)*
**On screen:** Run `python words_as_numbers.py --no-show` in the terminal (or run notebook cells one by one) and walk through each output block.

1. **Vector of `'king'`:**
   - Point to the 50 floating-point numbers (`shape=(50,)`, min `-2.2230`, max `1.9927`, L2 norm `5.3745`).
   - Say: *"Individually, dimension 12 or dimension 25 doesn't have a human label — it's the whole pattern of 50 numbers together that captures 'king'."*
   - Briefly show `outputs/vector_heatmap.png` — point out how the **`Queen`** row and the **`king - man + woman`** row right below it light up with almost the same color pattern!
2. **Nearest Neighbors (`most_similar`):**
   - Show `most_similar('king')`: `#1 prince (0.8236)`, `#2 queen (0.7839)`, `emperor`, `kingdom`, `throne`, `ruler`. The model genuinely learned royalty!
   - Show `most_similar('india')`: `#1 indian (0.8649)`, `#2 pakistan (0.8530)`, `malaysia`, `bangladesh`, `delhi`. It picked up geography, nationality, and capital without anyone writing a single rule!
3. **Similarity Pairs `(cat, dog)` vs `(cat, car)`:**
   - Show the terminal numbers and `outputs/similarity_comparison.png`:
     - `cat ↔ dog` = **`0.9218`**
     - `cat ↔ car` = **`0.3638`**
     - Difference = **`+0.5580`**!
   - Explain the fun catch: even though "cat" and "car" look almost identical in spelling (only 1 letter apart!), embeddings care about **meaning**, not spelling — so `cat` and `dog` score way higher.
4. **Word Analogies:**
   - `king - man + woman` → **#1 `queen`** (`0.8524`), followed by `throne`, `prince`, `daughter`, `elizabeth`.
   - `paris - france + italy` → **#1 `rome`** (`0.8466`), followed by `milan`, `turin`, `venice`, `madrid`.
   - Explain *why* this works: subtracting `man` from `king` removes the "male" direction, and adding `woman` moves along the "female" direction straight to `queen`.

---

## Segment 5 — Visual Walk-Through: Analogies & Cluster Plot *(7:45 – 9:15)*
**On screen:** Open `outputs/analogy_vector_diagram.png`, then `outputs/word_clusters_pca.png`.

- **Analogy Vector Diagram:**
  - Point to the left panel (`king → queen` and `man → woman`): the two blue arrows have almost the same direction and length, forming a rough parallelogram! That amber star (`king - man + woman`) lands right near `Queen`.
  - Point to the right panel (`england → london`, `france → paris`, `italy → rome`): look at how all three green arrows point nearly straight up! The model learned a general **"capital-of"** direction.
- **2D PCA Cluster Plot:**
  - Point out the three cleanly separated clusters: **Fruits** (red, top-left), **Animals** (green, bottom-center), **Countries** (blue, right).
  - Mention the axis percentages: PC1 explains **29.9%** and PC2 explains **19.7%** (~**49.6%** total) — even throwing away over half the dimensions just to draw a 2D picture, the semantic groups still pop right out!
  - Even inside Countries, notice small real-world touches (European countries `France`/`Italy` near the top; `India`/`Japan` closer together near the bottom — note that embeddings reflect Wikipedia text co-occurrence!).

---

## Segment 6 — Limitations & Wrap-Up *(9:15 – 10:00)*
**On screen:** Final summary slide or README.

- Briefly show maturity by mentioning **one key limitation** of classic Word2Vec / GloVe:
  - These are **static embeddings** — the word `"bank"` gets the *same* single vector whether it means *"river bank"* or *"bank account"*. Modern transformers like BERT and GPT fix this with **contextual embeddings**.
- Quick recap of the 3 takeaways:
  1. Words become lists of numbers trained from context.
  2. **Similar meaning = nearby vectors** (proven by `cat–dog` 0.9218 vs `cat–car` 0.3638, and the 3 clean PCA clusters).
  3. **Relationships are directions** (proven by `king - man + woman = queen` and `paris - france + italy = rome`).
- Thank the viewer and show where the code and notebook are hosted (your GitHub repo / Colab link).

---

## Bonus Tips for Sounding Natural
- Don't read exact 4-digit decimals robotically — say *"about zero point nine two"* while pointing to `0.9218` on screen.
- Ask rhetorical questions (*"Wait — why does cat–car look so close in spelling yet score so low?"*) — it immediately keeps the listener engaged.
- Record in short takes (PPT section, code section, demo section) if you'd like — Clipchamp makes stitching them super easy.
