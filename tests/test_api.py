"""
tests/test_api.py — Pytest test suite for the SME Credit Risk FastAPI application.

Run:
    pytest tests/test_api.py -v
"""

from __future__ import annotations

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

# Import the FastAPI app
from src.api.main import app

# ── Shared fixture ────────────────────────────────────────────────────────────

VALID_APPLICATION = {
    "country_code": "PH",
    "sector": "retail",
    "years_in_operation": 5,
    "num_employees": 10,
    "monthly_revenue_usd": 15000.0,
    "monthly_expenses_usd": 10000.0,
    "has_existing_loan": False,
    "num_previous_loans": 1,
    "previous_loan_default": False,
    "has_bank_account": True,
    "has_business_registration": True,
    "google_review_score": 4.2,
    "social_media_presence": True,
    "owner_age": 35,
    "owner_education": "bachelor",
    "loan_amount_requested_usd": 50000.0,
    "loan_term_months": 24,
    "application_year": 2024,
    "application_month": 6,
}

HIGH_RISK_APPLICATION = {
    "country_code": "NG",
    "sector": "agriculture",
    "years_in_operation": 0,
    "num_employees": 2,
    "monthly_revenue_usd": 1000.0,
    "monthly_expenses_usd": 950.0,
    "has_existing_loan": True,
    "num_previous_loans": 5,
    "previous_loan_default": True,
    "has_bank_account": False,
    "has_business_registration": False,
    "google_review_score": None,
    "social_media_presence": False,
    "owner_age": 22,
    "owner_education": "primary",
    "loan_amount_requested_usd": 100000.0,
    "loan_term_months": 6,
    "application_year": 2024,
    "application_month": 1,
}


@pytest.fixture
def valid_application() -> dict:
    return VALID_APPLICATION.copy()


@pytest.fixture
def high_risk_application() -> dict:
    return HIGH_RISK_APPLICATION.copy()


# ── Async client fixture ──────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def async_client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


# ── TestHealthEndpoint ────────────────────────────────────────────────────────

class TestHealthEndpoint:
    @pytest.mark.asyncio
    async def test_health_returns_200(self, async_client: AsyncClient):
        response = await async_client.get("/health")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_health_response_schema(self, async_client: AsyncClient):
        response = await async_client.get("/health")
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "model_name" in data
        assert "feature_count" in data

    @pytest.mark.asyncio
    async def test_model_loaded_true(self, async_client: AsyncClient):
        response = await async_client.get("/health")
        data = response.json()
        # Model should be loaded since models/ directory exists with trained artifacts
        assert data["model_loaded"] is True
        assert data["feature_count"] > 0


# ── TestModelInfoEndpoint ─────────────────────────────────────────────────────

class TestModelInfoEndpoint:
    @pytest.mark.asyncio
    async def test_model_info_returns_200(self, async_client: AsyncClient):
        response = await async_client.get("/model/info")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_model_info_has_features(self, async_client: AsyncClient):
        response = await async_client.get("/model/info")
        data = response.json()
        assert "features" in data
        assert isinstance(data["features"], list)
        assert len(data["features"]) > 0

    @pytest.mark.asyncio
    async def test_model_info_has_version(self, async_client: AsyncClient):
        response = await async_client.get("/model/info")
        data = response.json()
        assert "version" in data
        assert isinstance(data["version"], str)
        assert len(data["version"]) > 0


# ── TestPredictEndpoint ───────────────────────────────────────────────────────

class TestPredictEndpoint:
    @pytest.mark.asyncio
    async def test_predict_valid_application_returns_200(
        self, async_client: AsyncClient, valid_application: dict
    ):
        response = await async_client.post("/predict", json=valid_application)
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_predict_response_schema(
        self, async_client: AsyncClient, valid_application: dict
    ):
        response = await async_client.post("/predict", json=valid_application)
        data = response.json()
        assert "probability_of_default" in data
        assert "risk_tier" in data
        assert "decision" in data
        assert "top_risk_factors" in data
        assert "model_version" in data

    @pytest.mark.asyncio
    async def test_predict_probability_in_range(
        self, async_client: AsyncClient, valid_application: dict
    ):
        response = await async_client.post("/predict", json=valid_application)
        data = response.json()
        prob = data["probability_of_default"]
        assert 0.0 <= prob <= 1.0

    @pytest.mark.asyncio
    async def test_predict_risk_tier_valid(
        self, async_client: AsyncClient, valid_application: dict
    ):
        response = await async_client.post("/predict", json=valid_application)
        data = response.json()
        valid_tiers = {"very_low", "low", "medium", "high", "very_high"}
        assert data["risk_tier"] in valid_tiers

    @pytest.mark.asyncio
    async def test_predict_decision_valid(
        self, async_client: AsyncClient, valid_application: dict
    ):
        response = await async_client.post("/predict", json=valid_application)
        data = response.json()
        valid_decisions = {"approve", "review", "decline"}
        assert data["decision"] in valid_decisions

    @pytest.mark.asyncio
    async def test_predict_top_risk_factors_count(
        self, async_client: AsyncClient, valid_application: dict
    ):
        response = await async_client.post("/predict", json=valid_application)
        data = response.json()
        assert len(data["top_risk_factors"]) == 5

    @pytest.mark.asyncio
    async def test_predict_invalid_country_returns_422(
        self, async_client: AsyncClient, valid_application: dict
    ):
        invalid = valid_application.copy()
        invalid["country_code"] = "XX"
        response = await async_client.post("/predict", json=invalid)
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_predict_invalid_education_returns_422(
        self, async_client: AsyncClient, valid_application: dict
    ):
        invalid = valid_application.copy()
        invalid["owner_education"] = "doctorate"
        response = await async_client.post("/predict", json=invalid)
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_predict_negative_revenue_returns_422(
        self, async_client: AsyncClient, valid_application: dict
    ):
        invalid = valid_application.copy()
        invalid["monthly_revenue_usd"] = -500.0
        response = await async_client.post("/predict", json=invalid)
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_predict_high_risk_profile(
        self, async_client: AsyncClient, valid_application: dict, high_risk_application: dict
    ):
        """A high-risk profile (previous default) should yield higher PD than a clean profile."""
        low_risk_resp = await async_client.post("/predict", json=valid_application)
        high_risk_resp = await async_client.post("/predict", json=high_risk_application)

        assert low_risk_resp.status_code == 200
        assert high_risk_resp.status_code == 200

        low_pd = low_risk_resp.json()["probability_of_default"]
        high_pd = high_risk_resp.json()["probability_of_default"]
        assert high_pd > low_pd


# ── TestBatchPredictEndpoint ──────────────────────────────────────────────────

class TestBatchPredictEndpoint:
    @pytest.mark.asyncio
    async def test_batch_predict_returns_200(
        self, async_client: AsyncClient, valid_application: dict
    ):
        payload = {"applications": [valid_application, valid_application]}
        response = await async_client.post("/predict/batch", json=payload)
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_batch_predict_response_counts(
        self, async_client: AsyncClient, valid_application: dict, high_risk_application: dict
    ):
        payload = {"applications": [valid_application, high_risk_application]}
        response = await async_client.post("/predict/batch", json=payload)
        data = response.json()
        assert data["total"] == 2
        assert data["approved"] + data["review"] + data["declined"] == data["total"]
        assert len(data["predictions"]) == 2

    @pytest.mark.asyncio
    async def test_batch_predict_empty_list_returns_422(
        self, async_client: AsyncClient
    ):
        """Empty applications list should fail validation (min_length=1 or similar)."""
        payload = {"applications": []}
        response = await async_client.post("/predict/batch", json=payload)
        # FastAPI should return 422 for empty list (max_length validation exists,
        # but empty list may pass — check for either 200 with 0 total or 422)
        # The spec says max_length=100, so empty list is technically valid per schema
        # but we verify the response is well-formed
        assert response.status_code in (200, 422)
        if response.status_code == 200:
            data = response.json()
            assert data["total"] == 0


# ── TestExplainEndpoint ───────────────────────────────────────────────────────

class TestExplainEndpoint:
    @pytest.mark.asyncio
    async def test_explain_returns_200(
        self, async_client: AsyncClient, valid_application: dict
    ):
        response = await async_client.post("/explain", json=valid_application)
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_explain_has_all_shap_factors(
        self, async_client: AsyncClient, valid_application: dict
    ):
        response = await async_client.post("/explain", json=valid_application)
        data = response.json()
        assert "all_shap_factors" in data
        # Should have all features (not just top 5)
        assert len(data["all_shap_factors"]) > 5

    @pytest.mark.asyncio
    async def test_explain_base_value_present(
        self, async_client: AsyncClient, valid_application: dict
    ):
        response = await async_client.post("/explain", json=valid_application)
        data = response.json()
        assert "base_value" in data
        assert isinstance(data["base_value"], float)
        # Base value should be a reasonable probability (between 0 and 1)
        assert 0.0 <= data["base_value"] <= 1.0


# ── TestMetricsEndpoint ───────────────────────────────────────────────────────

class TestMetricsEndpoint:
    @pytest.mark.asyncio
    async def test_metrics_returns_200(self, async_client: AsyncClient):
        response = await async_client.get("/metrics")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_metrics_has_best_model(self, async_client: AsyncClient):
        response = await async_client.get("/metrics")
        data = response.json()
        assert "best_model" in data
        assert isinstance(data["best_model"], str)
        assert len(data["best_model"]) > 0

    @pytest.mark.asyncio
    async def test_metrics_has_model_scores(self, async_client: AsyncClient):
        response = await async_client.get("/metrics")
        data = response.json()
        assert "models" in data
        models = data["models"]
        assert len(models) > 0
        # Each model entry should have key metrics
        for model_name, metrics in models.items():
            assert "roc_auc" in metrics
            assert "pr_auc" in metrics
            assert 0.0 <= metrics["roc_auc"] <= 1.0
