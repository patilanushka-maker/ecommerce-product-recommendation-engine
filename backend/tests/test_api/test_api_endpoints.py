"""Comprehensive unit and integration tests for Phase 15 FastAPI backend."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.dependencies import get_recommendation_service, get_users_dataframe
from api.main import app, create_app
from recommender.services import RecommendationResponse


@pytest.fixture(scope="module")
def live_client() -> TestClient:
    """TestClient backed by the real lifespan-initialized RecommendationService."""
    with TestClient(app) as client:
        yield client


def _parse_strict_json(response) -> dict:
    """Parse response text rejecting NaN/Infinity tokens strictly."""
    return json.loads(response.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant: {c}")))


def test_health_endpoint_ready_and_safe(live_client: TestClient) -> None:
    """GET /health should return ok, app_name, service_ready=True, and no filesystem paths."""
    resp = live_client.get("/health")
    assert resp.status_code == 200
    body = _parse_strict_json(resp)
    assert body["status"] == "ok"
    assert body["service_ready"] is True
    assert "E-Commerce" in body["app_name"]
    assert "D:" not in resp.text and "artifacts" not in resp.text


def test_recommend_warm_cold_and_unknown_users_strict_json(live_client: TestClient) -> None:
    """GET /recommend/{user_id} returns strict valid JSON (NaN -> null) for warm, cold, and unknown users."""
    for uid, expected_cold in (("U0001", False), ("U0081", True), ("U9999", True)):
        resp = live_client.get(f"/recommend/{uid}?top_n=5&max_per_category=3")
        assert resp.status_code == 200
        # Strict JSON check guarantees zero NaN or Infinity literals
        body = _parse_strict_json(resp)

        assert body["user_id"] == uid
        assert body["is_cold_start"] is expected_cold
        assert body["recommendation_count"] == len(body["recommendations"]) == 5
        assert body["candidate_count"] >= 1
        assert body["latency_ms"] >= 0.0

        categories: dict[str, int] = {}
        for item in body["recommendations"]:
            assert item["score_type"] in ("lightgbm", "popularity")
            assert isinstance(item["recommendation_sources"], list)
            if item["score_type"] == "lightgbm":
                assert item["ranking_score"] is not None
                assert math.isfinite(item["ranking_score"])
                assert item["fallback_score"] is None
            else:
                assert item["ranking_score"] is None
                assert item["fallback_score"] is not None
                assert math.isfinite(item["fallback_score"])
            if item["category"]:
                categories[item["category"]] = categories.get(item["category"], 0) + 1
        assert max(categories.values()) <= 3


def test_recommend_query_parameter_validation(live_client: TestClient) -> None:
    """Invalid top_n, max_per_category, or blank user_id must return 422."""
    assert live_client.get("/recommend/U0001?top_n=0").status_code == 422
    assert live_client.get("/recommend/U0001?top_n=500").status_code == 422
    assert live_client.get("/recommend/U0001?max_per_category=0").status_code == 422
    assert live_client.get("/recommend/%20%20").status_code == 422


def test_items_listing_pagination_lookup_and_404(live_client: TestClient) -> None:
    """GET /items supports skip/limit; GET /items/{item_id} returns item or 404."""
    resp = live_client.get("/items?skip=5&limit=10")
    assert resp.status_code == 200
    body = _parse_strict_json(resp)
    assert body["total"] == 200
    assert body["skip"] == 5
    assert body["limit"] == 10
    assert len(body["items"]) == 10
    assert body["items"][0]["item_id"] == "I0006"

    single = live_client.get("/items/I0001")
    assert single.status_code == 200
    item_body = _parse_strict_json(single)
    assert item_body["item_id"] == "I0001"
    assert item_body["price"] > 0

    missing = live_client.get("/items/I9999")
    assert missing.status_code == 404
    assert "not found" in missing.json()["detail"].lower()

    # Invalid pagination rejected
    assert live_client.get("/items?skip=-1").status_code == 422
    assert live_client.get("/items?limit=0").status_code == 422


def test_users_listing_and_pagination(live_client: TestClient) -> None:
    """GET /users returns paginated synthetic users without PII."""
    resp = live_client.get("/users?skip=0&limit=15")
    assert resp.status_code == 200
    body = _parse_strict_json(resp)
    assert body["total"] == 500
    assert len(body["users"]) == 15
    assert body["users"][0]["user_id"] == "U0001"
    assert "email" not in body["users"][0]


def test_cors_allows_configured_local_origin_and_blocks_unknown_origin(
    live_client: TestClient,
) -> None:
    """CORS must allow http://localhost:5173 and not return wildcard '*'."""
    ok_resp = live_client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert ok_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"

    blocked_resp = live_client.get("/health", headers={"Origin": "https://untrusted.example.com"})
    assert "access-control-allow-origin" not in blocked_resp.headers


def test_missing_service_returns_degraded_health_and_503() -> None:
    """When RecommendationService is unavailable, /health reports degraded and endpoints return 503."""
    test_app = create_app()
    with TestClient(test_app) as client:
        test_app.state.recommendation_service = None
        test_app.state.service_ready = False
        test_app.state.users_df = None

        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "degraded"
        assert h.json()["service_ready"] is False

        assert client.get("/recommend/U0001").status_code == 503
        assert client.get("/items").status_code == 503
        assert client.get("/users").status_code == 503


def test_nan_and_inf_converted_to_null_and_unhandled_error_is_safe() -> None:
    """NaN/Infinity scores convert safely to JSON null; unexpected errors return safe 500 without tracebacks."""
    class FakeService:
        items_df = pd.DataFrame(
            {
                "item_id": ["I1", "I2"],
                "title": ["T1", "T2"],
                "category": ["Books", "Sports"],
                "brand": ["B1", "B2"],
                "price": [10.0, 20.0],
                "desc_text": ["d1", "d2"],
                "tags": ["t1", "t2"],
            }
        )

        def recommend_with_details(self, user_id, *, top_n=10, max_per_category=3):
            if user_id == "BOOM":
                raise RuntimeError("sensitive internal failure")
            recs = pd.DataFrame(
                {
                    "user_id": [user_id, user_id],
                    "item_id": ["I1", "I2"],
                    "ranking_score": [0.42, float("nan")],
                    "fallback_score": [float("nan"), 88.0],
                    "score_type": ["lightgbm", "popularity"],
                    "title": ["T1", "T2"],
                    "category": ["Books", "Sports"],
                    "brand": ["B1", "B2"],
                    "price": [10.0, 20.0],
                    "recommendation_sources": ["cooccurrence,faiss", "global_popularity"],
                }
            )
            return RecommendationResponse(
                user_id=user_id,
                recommendations=recs,
                candidate_count=2,
                is_cold_start=False,
                latency_ms=1.5,
            )

    test_app = create_app()
    test_app.dependency_overrides[get_recommendation_service] = lambda: FakeService()
    test_app.dependency_overrides[get_users_dataframe] = lambda: pd.DataFrame(
        {"user_id": ["U1"], "age_group": ["25-34"], "location": ["Mumbai"], "registration_date": ["2024-12-01"]}
    )

    with TestClient(test_app, raise_server_exceptions=False) as client:
        ok = client.get("/recommend/U1")
        assert ok.status_code == 200
        body = _parse_strict_json(ok)
        assert body["recommendations"][0]["ranking_score"] == pytest.approx(0.42)
        assert body["recommendations"][0]["fallback_score"] is None
        assert body["recommendations"][1]["ranking_score"] is None
        assert body["recommendations"][1]["fallback_score"] == pytest.approx(88.0)

        err = client.get("/recommend/BOOM")
        assert err.status_code == 500
        assert err.json() == {"detail": "An internal server error occurred."}
        assert "sensitive internal failure" not in err.text
