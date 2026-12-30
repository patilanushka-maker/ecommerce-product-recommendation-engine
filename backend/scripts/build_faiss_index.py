"""CLI script for Phase 8: project TF-IDF vectors, build FAISS IndexFlatIP, and evaluate.

Usage (from project root):
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\build_faiss_index.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
from scipy import sparse

from recommender.candidates.faiss_candidate_retrieval import retrieve_similar_products
from recommender.candidates.faiss_index import (
    build_faiss_index,
    load_faiss_artifacts,
    save_faiss_artifacts,
)
from recommender.candidates.vector_projection import project_tfidf_vectors
from recommender.config.settings import get_settings
from recommender.utils.logging import configure_logging


def main() -> None:
    """Build, persist, reload, and compare FAISS product similarity index."""
    settings = get_settings()
    logger = configure_logging(level=settings.log_level)

    # 1. Load existing Phase 7 TF-IDF matrix and product mapping (read-only)
    tfidf_path = settings.features_dir / "tfidf_matrix.npz"
    mapping_path = settings.features_dir / "content_item_mapping.json"
    sparse_sim_path = settings.features_dir / "item_content_similarity.parquet"

    for path in (tfidf_path, mapping_path, sparse_sim_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required Phase 7 artifact missing: '{path}'. "
                "Run backend/scripts/build_content_similarity.py first."
            )

    tfidf_matrix = sparse.load_npz(tfidf_path).tocsr()
    mapping_payload = json.loads(mapping_path.read_text(encoding="utf-8"))
    item_ids = [str(item) for item in mapping_payload["item_ids"]]
    sparse_sim_df = pd.read_parquet(sparse_sim_path)

    # 2. Validate matrix and mapping consistency
    if tfidf_matrix.shape[0] != len(item_ids):
        raise ValueError(
            f"TF-IDF row count ({tfidf_matrix.shape[0]}) != mapping count ({len(item_ids)})."
        )

    logger.info(
        "Projecting TF-IDF matrix %s -> %d SVD components (seed=%d)...",
        tfidf_matrix.shape,
        settings.faiss_vector_dim,
        settings.random_seed,
    )

    # 3. Project with TruncatedSVD and L2-normalize
    projection = project_tfidf_vectors(
        tfidf_matrix,
        item_ids,
        n_components=settings.faiss_vector_dim,
        random_seed=settings.random_seed,
    )

    # 4. Build FAISS IndexFlatIP
    metadata = {
        "original_tfidf_dimensions": list(projection.original_shape),
        "projected_components": projection.n_components,
        "explained_variance_ratio_sum": projection.explained_variance_ratio_sum,
        "random_seed": projection.random_seed,
        "zero_vector_count": projection.zero_vector_count,
    }
    bundle = build_faiss_index(projection.vectors, projection.item_ids, metadata=metadata)

    # 5. Save all 4 artifacts under artifacts/indexes/
    saved_paths = save_faiss_artifacts(bundle, settings.indexes_dir)

    # 6. Reload and verify exact consistency
    reloaded = load_faiss_artifacts(settings.indexes_dir)
    assert reloaded.item_ids == bundle.item_ids
    assert reloaded.item_to_index == bundle.item_to_index
    assert reloaded.index.ntotal == bundle.index.ntotal
    assert np.allclose(reloaded.vectors, bundle.vectors, atol=1e-7)

    # Check normalization statistics on non-zero vectors
    norms = np.linalg.norm(reloaded.vectors, axis=1)
    non_zero_norms = norms[norms > 0.0]

    # 7. Sample retrieval & comparison with Phase 7 sparse TF-IDF neighbours (top 10)
    # Pick 5 items across the 5 categories (including cold-start item I0200)
    sample_items = ["I0001", "I0002", "I0003", "I0004", "I0200"]
    overlaps: list[float] = []

    print("\n=== Phase 8: FAISS Vector Indexing Summary ===")
    print(f"Original TF-IDF dimensions:   {projection.original_shape}")
    print(f"Projected vector dimensions:  {reloaded.vectors.shape} (dtype={reloaded.vectors.dtype})")
    print(f"SVD explained variance sum:   {projection.explained_variance_ratio_sum:.4f}")
    print(f"FAISS index type:             {reloaded.metadata['faiss_index_type']}")
    print(f"Indexed products (ntotal):    {reloaded.index.ntotal}")
    print(f"Zero vectors:                 {projection.zero_vector_count}")
    print(
        f"Non-zero vector L2 norms:     min={non_zero_norms.min():.6f}, max={non_zero_norms.max():.6f}"
    )
    print("Artifacts saved:")
    for name, path in saved_paths.items():
        print(f"  - {name}: {path.name} ({path.stat().st_size} bytes)")

    print("\n=== Sample Retrieval & Comparison vs. Sparse TF-IDF (Top 10) ===")
    for item_id in sample_items:
        orig_res = retrieve_similar_products(item_id, bundle, top_k=10)
        reload_res = retrieve_similar_products(item_id, reloaded, top_k=10)
        pd.testing.assert_frame_equal(orig_res, reload_res)
        assert item_id not in set(reload_res["item_id"]), f"Self-match returned for {item_id}!"

        faiss_set = set(reload_res["item_id"].tolist())
        sparse_top10 = (
            sparse_sim_df.loc[sparse_sim_df["item_id"] == item_id]
            .head(10)["related_item_id"]
            .tolist()
        )
        sparse_set = set(sparse_top10)
        overlap_count = len(faiss_set & sparse_set)
        overlap_ratio = overlap_count / max(1, len(sparse_set))
        overlaps.append(overlap_ratio)

        top3_preview = ", ".join(
            f"{r.item_id} ({r.similarity_score:.3f})" for r in reload_res.head(3).itertuples()
        )
        print(
            f"  {item_id}: reload_match=True | top10_overlap={overlap_count}/10 "
            f"({overlap_ratio:.0%}) | top3=[{top3_preview}]"
        )

    print(f"\nAverage Top-10 overlap vs. sparse TF-IDF: {np.mean(overlaps):.1%}")
    logger.info("Phase 8 FAISS index build, reload verification, and TF-IDF comparison completed.")


if __name__ == "__main__":
    main()
