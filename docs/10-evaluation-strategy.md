# 10 — Evaluation Strategy

> **Status:** Implemented & Audited (Phase 18). Unseen-item offline evaluation (`Precision@K`, `Recall@K`, `MAP@K`, `NDCG@K`, coverage, and category diversity at `K=5, 10`) is implemented in `backend/src/recommender/evaluation/`. Epsilon-greedy bandit simulation remains a documented future enhancement. Actual verified results are logged in `docs/10-execution-and-validation-log.md` and `README.md`.

## 1. Offline Ranking Metrics

All ranking metrics are computed on the strictly held-out chronological **test split** for users who have at least one relevant ground-truth interaction (`cart` or `purchase`) in the test window, evaluated at $K \in \{5, 10\}$:

### A. Precision@K
Fraction of the top-$K$ recommended items that are relevant:
$$\text{Precision@}K = \frac{|\text{Recommended}_{1..K} \cap \text{Relevant}|}{K}$$

### B. Recall@K
Fraction of all relevant items for the user that appear in the top-$K$ recommendations:
$$\text{Recall@}K = \frac{|\text{Recommended}_{1..K} \cap \text{Relevant}|}{|\text{Relevant}|}$$

### C. Mean Average Precision (MAP@K)
Rewards placing relevant items earlier in the top-$K$ list:
$$\text{AP@}K = \frac{1}{\min(|\text{Relevant}|, K)} \sum_{r=1}^{K} \text{Precision@}r \cdot \mathbb{I}(\text{item}_r \in \text{Relevant})$$
$$\text{MAP@}K = \frac{1}{|U|} \sum_{u \in U} \text{AP@}K(u)$$

### D. Normalized Discounted Cumulative Gain (NDCG@K)
Evaluates graded relevance (e.g., `purchase=2`, `cart=1`, else `0`) with logarithmic position discounting:
$$\text{DCG@}K = \sum_{r=1}^{K} \frac{2^{\text{rel}_r} - 1}{\log_2(r + 1)}, \qquad \text{NDCG@}K = \frac{\text{DCG@}K}{\text{IDCG@}K}$$

## 2. Baseline Comparisons

To verify that each stage adds real value, offline evaluation will compare:
1. **Popularity Baseline** (non-personalized).
2. **Individual Candidate Generators** (Co-occurrence only, TF-IDF only, FAISS only).
3. **Candidate Fusion Only** (weighted multi-source merge without ML ranking).
4. **Full Hybrid Pipeline** (Candidate Fusion + LightGBM LambdaMART + Post-Processing).
5. **Cold-Start Slice Evaluation** (separately measuring performance on unseen users / new items).

## 3. Epsilon-Greedy vs. Greedy-Only Bandit Simulation

Because offline static datasets cannot measure real online user feedback, we will implement a **controlled offline bandit simulation**:
- **Setup:** Simulate sequential recommendation rounds over held-out users/items with seeded stochastic reward probabilities derived from historical/test relevance signals.
- **Policies Compared:**
  - **Greedy-Only ($\varepsilon = 0.0$):** Always selects the top-ranked items.
  - **Epsilon-Greedy ($\varepsilon \in \{0.05, 0.10, 0.20\}$):** Explores with probability $\varepsilon$ and exploits with probability $1 - \varepsilon$.
- **Tracked Simulation Outputs:** Cumulative simulated reward, catalog coverage (% of unique items recommended), and category/brand diversity score.
- **Honesty Disclaimer:** Results will be clearly labeled as *offline simulation metrics*, never as live CTR, Add-to-Cart (ATC), or GMV improvements.

## 4. Reporting Output

Evaluation scripts will save structured JSON and summary Markdown/CSV reports to `artifacts/evaluation/` along with run metadata (seed, split timestamps, model version).
