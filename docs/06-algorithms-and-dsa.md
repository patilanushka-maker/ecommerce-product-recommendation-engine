# 06 — Algorithms and Data Structures (DSA)

> **Status:** Planning Phase (Phase 1). Details the planned algorithms, data structures, complexity bounds, and clear boundaries between custom implementations and external libraries.

## 1. Custom Implementations vs. External Libraries

| Component | Implementation Owner | Details |
| :--- | :--- | :--- |
| Hash maps / sets for user histories, item lookups, deduplication | **Custom (Python `dict`/`set`)** | Built explicitly for O(1) lookup and membership checks. |
| Item-item co-occurrence graph & top-K retrieval | **Custom (`defaultdict`, `Counter`, `heapq`)** | Custom sliding/user-history pair counting, normalized co-occurrence weighting, and heap-based top-K extraction. |
| Candidate fusion & weighted deduplication | **Custom** | Custom min-max/rank score normalization and hash-map accumulator merging all candidate sources. |
| Category & brand diversity filtering | **Custom** | Greedy single-pass re-ranker using hash maps to enforce `max_per_category` and `max_per_brand` caps. |
| Epsilon-greedy exploration & bandit simulation | **Custom** | Seeded stochastic selector (`numpy.random.Generator`) swapping/injecting exploration items with probability $\varepsilon$. |
| Offline ranking metrics (`Recall@K`, `Precision@K`, `MAP@K`, `NDCG@K`) | **Custom** | Implemented directly from mathematical definitions for transparency and unit-testability. |
| TF-IDF vectorization & cosine similarity | **External (`scikit-learn`)** | `TfidfVectorizer` for tokenization/IDF weighting and sparse matrix operations. |
| Approximate Nearest Neighbor (ANN) search | **External (`faiss`)** | Vector indexing (`IndexFlatIP` / `IndexIVFFlat`) over L2-normalized dense product embeddings (e.g., TruncatedSVD of TF-IDF). |
| Learning-to-Rank (LambdaMART) | **External (`lightgbm`)** | `LGBMRanker(objective="lambdarank")` optimizing NDCG@5 and NDCG@10. |

## 2. Core Data Structures & Algorithms

### A. Hash Maps & Hash Sets
- **Usage:** User interaction history lookup (`user_id -> list[(item_id, weight, ts)]`), product metadata lookup (`item_id -> ProductMeta`), deduplicating seen/purchased items (`set[item_id]`), and candidate score aggregation (`dict[item_id, float]`).
- **Complexity:** Average $O(1)$ lookup, insertion, and membership check; $O(N)$ space.

### B. Item-Item Co-Occurrence Analysis (Custom)
- **Algorithm:** For each user's training history (capped at $L$ recent items to bound quadratic blowup from power users), iterate over distinct item pairs $(i, j)$ and increment `cooc[i][j] += weight_pair`. Optionally normalize using cosine/Jaccard normalization:
  $$\text{sim}(i, j) = \frac{\text{cooc}(i, j)}{\sqrt{\text{count}(i) \cdot \text{count}(j)}}$$
- **Top-K Extraction:** Maintain top-$M$ neighbors per item using a min-heap (`heapq.nlargest`) rather than sorting all neighbors.
- **Complexity:**
  - Build time: $O(\sum_{u} \min(|H_u|, L)^2)$, where $|H_u|$ is user $u$'s history length.
  - Top-$M$ pruning per item: $O(D_i \log M)$ where $D_i$ is item $i$'s neighbor degree.
  - Query time per seed item: $O(M)$.
  - Space: $O(I \cdot M)$ after pruning to top-$M$ neighbors per item ($I$ = catalog size).

### C. TF-IDF Content-Based Similarity (`scikit-learn`)
- **Algorithm:** Concatenate product `title` and `tags` (optionally `brand`/`category`), fit `TfidfVectorizer` with L2 normalization. Cosine similarity between two normalized vectors reduces to a sparse dot product:
  $$\cos(\mathbf{v}_a, \mathbf{v}_b) = \mathbf{v}_a \cdot \mathbf{v}_b$$
- **Complexity:**
  - Fit time: $O(I \cdot \bar{t})$ where $\bar{t}$ is average tokens per item.
  - Sparse similarity query (1 item vs. catalog): $O(\text{nnz}(V))$ worst-case, much faster with inverted index sparsity.
  - Space: $O(\text{nnz}(V))$.

### D. FAISS Nearest-Neighbor Search (`faiss`)
- **Algorithm:** Project sparse TF-IDF vectors into a compact $d$-dimensional dense space (e.g., `TruncatedSVD(n_components=d)` with $d \in [64, 128]$), L2-normalize to unit length, and index in FAISS:
  - Small/medium catalogs ($I \le 50\text{k}$): `faiss.IndexFlatIP(d)` (exact inner product = cosine similarity, SIMD-accelerated).
  - Larger catalogs: `faiss.IndexIVFFlat` (inverted file clustering for sub-linear ANN search).
- **Complexity:**
  - `IndexFlatIP` query: $O(I \cdot d)$ vectorized (sub-millisecond for $I \approx 10\text{k}, d = 64$).
  - `IndexIVFFlat` query: $O((n_{\text{list}} + n_{\text{probe}} \cdot \frac{I}{n_{\text{list}}}) \cdot d)$.
  - Space: $O(I \cdot d)$ float32 bytes.

### E. Candidate Fusion (Custom)
- **Algorithm:** Given candidate lists from sources $s \in \{\text{cooc}, \text{tfidf}, \text{faiss}, \text{pop}\}$ with weights $w_s$:
  1. Normalize each source's raw scores to $[0, 1]$ (min-max or reciprocal rank).
  2. Accumulate into a hash map `fused[item_id] += w_s * norm_score`, tracking per-source scores as downstream ranking features.
  3. Extract top-$M_{\text{fused}}$ unique candidates via min-heap.
- **Complexity:** Time $O(C + U \log M_{\text{fused}})$, Space $O(U)$, where $C$ is total raw candidates and $U$ is unique candidates.

### F. LightGBM LambdaMART (`lightgbm`)
- **Algorithm:** Gradient Boosted Decision Trees trained with LambdaRank gradients weighted by $|\Delta \text{NDCG}|$ when swapping item pairs within each user's query group.
- **Complexity:**
  - Training: $O(T \cdot N_{\text{pairs}} \cdot F \cdot \text{bins})$ using histogram-based splitting ($T$ = trees, $F$ = features).
  - Inference for $M$ candidates: $O(T \cdot M \cdot \text{depth})$, typically a few milliseconds for $M \le 200$.

### G. Diversity Filtering & Epsilon-Greedy Exploration (Custom)
- **Diversity Filtering:** Iterate through ranked candidates in descending score order, maintaining `category_counts` and `brand_counts` hash maps. Accept an item if `category_counts[cat] < max_cat` and `brand_counts[brand] < max_brand` and it passes eligibility filters; otherwise defer to an overflow list (used only if fewer than $K$ items qualify).
  - **Complexity:** Time $O(M)$, Space $O(K + C_{\text{cats}} + C_{\text{brands}})$.
- **Epsilon-Greedy Exploration:** For each recommendation slot (or designated exploration slots), with probability $\varepsilon \in [0, 1]$ select an unshown eligible candidate from the exploration pool (e.g., lower-ranked relevant candidates or high-potential catalog items) using a seeded RNG; with probability $1 - \varepsilon$ take the highest-scoring remaining item.
  - **Complexity:** Time $O(K)$, Space $O(K)$.
