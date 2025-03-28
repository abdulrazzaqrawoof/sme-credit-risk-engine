"""
Phase 3 — FastAPI REST API for the SME Credit Risk Engine.

Endpoints:
  GET  /health              — liveness + model status
  GET  /model/info          — model metadata and feature list
  POST /predict             — score a single loan application
  POST /predict/batch       — score up to 100 applications
  POST /explain             — SHAP explanation for a single application
  GET  /metrics             — model performance metrics from report
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel, Field, field_validator

try:
    from config.settings import settings
    _MODEL_PATH = settings.MODEL_PATH
except Exception:
    _MODEL_PATH = "models/"

# ── Encoding maps (must match Phase 1 LabelEncoder output) ───────────────────
_COUNTRY_ENCODE  = {"ID": 0, "KE": 1, "NG": 2, "PH": 3, "TH": 4, "VN": 5}
_SECTOR_ENCODE   = {
    "agriculture": 0, "construction": 1, "food_beverage": 2,
    "healthcare": 3, "manufacturing": 4, "retail": 5,
    "services": 6, "transport": 7,
}
_EDU_ENCODE      = {
    "bachelor": 0, "master": 1, "phd": 2,
    "primary": 3, "secondary": 4, "vocational": 5,
}
_EDUCATION_ORDINAL = {
    "primary": 1, "secondary": 2, "vocational": 3,
    "bachelor": 4, "master": 5, "phd": 6,
}
_SECTOR_RISK = {
    "agriculture": 0.70, "construction": 0.60, "transport": 0.55,
    "manufacturing": 0.50, "food_beverage": 0.45, "retail": 0.40,
    "healthcare": 0.30, "services": 0.35,
}

# ── Pydantic schemas ──────────────────────────────────────────────────────────

class LoanApplicationInput(BaseModel):
    """Input schema for a single SME loan application."""
    country_code: str              = Field(..., examples=["PH"],
                                          description="ISO-2 country code")
    sector: str                    = Field(..., examples=["retail"])
    years_in_operation: int        = Field(..., ge=0, le=100)
    num_employees: int             = Field(..., ge=1, le=10000)
    monthly_revenue_usd: float     = Field(..., gt=0)
    monthly_expenses_usd: float    = Field(..., gt=0)
    has_existing_loan: bool
    num_previous_loans: int        = Field(..., ge=0, le=20)
    previous_loan_default: bool
    has_bank_account: bool
    has_business_registration: bool
    google_review_score: Optional[float] = Field(None, ge=1.0, le=5.0)
    social_media_presence: bool
    owner_age: int                 = Field(..., ge=18, le=100)
    owner_education: str           = Field(..., examples=["bachelor"])
    loan_amount_requested_usd: float = Field(..., gt=0)
    loan_term_months: int          = Field(..., ge=1, le=120)
    application_year: int          = Field(..., ge=2000, le=2100)
    application_month: int         = Field(..., ge=1, le=12)

    @field_validator("country_code")
    @classmethod
    def validate_country(cls, v: str) -> str:
        valid = set(_COUNTRY_ENCODE.keys())
        if v not in valid:
            raise ValueError(f"country_code must be one of {sorted(valid)}")
        return v

    @field_validator("sector")
    @classmethod
    def validate_sector(cls, v: str) -> str:
        valid = set(_SECTOR_ENCODE.keys())
        if v not in valid:
            raise ValueError(f"sector must be one of {sorted(valid)}")
        return v

    @field_validator("owner_education")
    @classmethod
    def validate_education(cls, v: str) -> str:
        valid = set(_EDUCATION_ORDINAL.keys())
        if v not in valid:
            raise ValueError(f"owner_education must be one of {sorted(valid)}")
        return v


class RiskFactor(BaseModel):
    feature: str
    shap_value: float
    direction: str   # "increases_risk" | "decreases_risk"
    description: str


class PredictionResponse(BaseModel):
    probability_of_default: float
    risk_tier: str      # very_low | low | medium | high | very_high
    decision: str       # approve | review | decline
    recommended_max_loan: Optional[float]
    top_risk_factors: list[RiskFactor]
    model_version: str


class BatchPredictionRequest(BaseModel):
    applications: list[LoanApplicationInput] = Field(..., max_length=100)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    total: int
    approved: int
    review: int
    declined: int


class ExplainResponse(BaseModel):
    probability_of_default: float
    risk_tier: str
    all_shap_factors: list[RiskFactor]
    base_value: float
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    feature_count: int


# ── Feature descriptions for human-readable explanations ─────────────────────
_FEATURE_DESCRIPTIONS: dict[str, str] = {
    "credit_history_score":        "Composite credit history (prior loans + defaults)",
    "debt_to_income_ratio":        "Loan amount relative to total income over term",
    "loan_to_monthly_revenue":     "Loan size relative to monthly revenue",
    "previous_loan_default":       "Has a prior loan default on record",
    "expense_ratio":               "Monthly expenses as a fraction of revenue",
    "monthly_net_income":          "Net monthly income (revenue minus expenses)",
    "business_maturity":           "Log-transformed years in operation",
    "sector_risk_score":           "Inherent risk level of the business sector",
    "has_bank_account":            "Formal banking relationship indicator",
    "has_business_registration":   "Formal business registration status",
    "has_online_presence":         "Digital footprint (reviews or social media)",
    "education_score":             "Owner education level (ordinal)",
    "revenue_per_employee":        "Revenue efficiency per employee",
    "num_previous_loans":          "Total number of prior loan applications",
    "monthly_revenue_usd":         "Gross monthly business revenue",
    "loan_amount_requested_usd":   "Requested loan amount",
    "years_in_operation":          "Business age in years",
    "num_employees":               "Number of employees",
    "macro_gdp_growth_pct":        "Country GDP growth rate (%)",
    "macro_inflation_pct":         "Country inflation rate (%)",
    "macro_unemployment_pct":      "Country unemployment rate (%)",
}


# ── App state ─────────────────────────────────────────────────────────────────

class ModelState:
    model: Any = None
    feature_names: list[str] = []
    model_name: str = "unknown"
    model_version: str = "0.1.0"
    report: dict = {}

    def is_loaded(self) -> bool:
        return self.model is not None


_state = ModelState()

# Load model eagerly at import time so tests and startup both work
def _load_model_from_disk() -> None:
    """Load the best model saved by Phase 2 training pipeline."""
    path = Path(_MODEL_PATH)
    report_file = path / "model_report.json"
    features_file = path / "feature_names.json"

    if not report_file.exists():
        logger.warning(f"model_report.json not found at {path}. Run training first.")
        return

    with open(report_file) as f:
        _state.report = json.load(f)

    best_name = _state.report.get("best_model", "xgboost")
    model_file = path / f"{best_name}_credit_risk.pkl"

    if not model_file.exists():
        logger.warning(f"Model file not found: {model_file}")
        return

    with open(model_file, "rb") as f:
        _state.model = pickle.load(f)

    with open(features_file) as f:
        _state.feature_names = json.load(f)

    _state.model_name = best_name
    logger.success(f"Loaded {best_name} | {len(_state.feature_names)} features")


# Load model at import time (covers both test and production startup)
_load_model_from_disk()


# ── Feature builder ───────────────────────────────────────────────────────────

def _build_feature_row(app: LoanApplicationInput) -> dict[str, float]:
    """Convert a validated LoanApplicationInput into a flat feature dict."""
    rev  = app.monthly_revenue_usd
    exp  = app.monthly_expenses_usd
    loan = app.loan_amount_requested_usd
    term = app.loan_term_months
    has_online = (app.google_review_score is not None) or app.social_media_presence

    return {
        "country_code":               float(_COUNTRY_ENCODE.get(app.country_code, 0)),
        "sector":                     float(_SECTOR_ENCODE.get(app.sector, 0)),
        "years_in_operation":         float(app.years_in_operation),
        "num_employees":              float(app.num_employees),
        "monthly_revenue_usd":        rev,
        "monthly_expenses_usd":       exp,
        "has_existing_loan":          float(app.has_existing_loan),
        "num_previous_loans":         float(app.num_previous_loans),
        "previous_loan_default":      float(app.previous_loan_default),
        "has_bank_account":           float(app.has_bank_account),
        "has_business_registration":  float(app.has_business_registration),
        "social_media_presence":      float(app.social_media_presence),
        "owner_age":                  float(app.owner_age),
        "owner_education":            float(_EDU_ENCODE.get(app.owner_education, 0)),
        "loan_amount_requested_usd":  loan,
        "loan_term_months":           float(term),
        "application_year":           float(app.application_year),
        "application_month":          float(app.application_month),
        # Engineered features
        "monthly_net_income":         rev - exp,
        "expense_ratio":              exp / (rev + 1e-9),
        "revenue_per_employee":       rev / (app.num_employees + 1e-9),
        "loan_to_monthly_revenue":    loan / (rev + 1e-9),
        "debt_to_income_ratio":       loan / (rev * term + 1e-9),
        "has_online_presence":        float(has_online),
        "education_score":            float(_EDUCATION_ORDINAL.get(app.owner_education, 1)),
        "sector_risk_score":          _SECTOR_RISK.get(app.sector, 0.5),
        "business_maturity":          float(np.log1p(app.years_in_operation)),
        "credit_history_score":       min(app.num_previous_loans / 5.0, 1.0) * 0.4
                                      + float(app.previous_loan_default) * 0.6,
        # Macro — filled with 0 at inference (model handles missing via trees)
        "macro_gdp_growth_pct":       0.0,
        "macro_inflation_pct":        0.0,
        "macro_unemployment_pct":     0.0,
        "macro_ease_of_business":     0.0,
        "macro_domestic_credit_pct_gdp": 0.0,
        "macro_gdp_per_capita":       0.0,
    }


def _to_dataframe(app: LoanApplicationInput) -> pd.DataFrame:
    row = _build_feature_row(app)
    values = [row.get(f, 0.0) for f in _state.feature_names]
    return pd.DataFrame([values], columns=_state.feature_names)


def _tier_and_decision(prob: float) -> tuple[str, str]:
    if prob < 0.10:
        return "very_low", "approve"
    elif prob < 0.20:
        return "low", "approve"
    elif prob < 0.35:
        return "medium", "review"
    elif prob < 0.50:
        return "high", "decline"
    else:
        return "very_high", "decline"


def _recommended_max_loan(prob: float, monthly_revenue: float, term: int) -> Optional[float]:
    """Simple heuristic: max loan = (1 - PD) * revenue * term * 0.5."""
    if prob >= 0.35:
        return None
    return round((1 - prob) * monthly_revenue * term * 0.5, 2)


def _compute_shap(X: pd.DataFrame) -> tuple[np.ndarray, float]:
    explainer = shap.TreeExplainer(_state.model)
    vals = explainer.shap_values(X)
    base = float(explainer.expected_value)
    return vals[0], base


def _shap_factors(shap_vals: np.ndarray, n: Optional[int] = None) -> list[RiskFactor]:
    pairs = sorted(
        zip(_state.feature_names, shap_vals),
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    if n:
        pairs = pairs[:n]
    return [
        RiskFactor(
            feature=name,
            shap_value=round(float(val), 5),
            direction="increases_risk" if val > 0 else "decreases_risk",
            description=_FEATURE_DESCRIPTIONS.get(name, name.replace("_", " ").title()),
        )
        for name, val in pairs
    ]


def _score(app: LoanApplicationInput) -> PredictionResponse:
    X = _to_dataframe(app)
    prob = float(_state.model.predict_proba(X)[0, 1])
    tier, decision = _tier_and_decision(prob)
    shap_vals, _ = _compute_shap(X)
    return PredictionResponse(
        probability_of_default=round(prob, 4),
        risk_tier=tier,
        decision=decision,
        recommended_max_loan=_recommended_max_loan(
            prob, app.monthly_revenue_usd, app.loan_term_months
        ),
        top_risk_factors=_shap_factors(shap_vals, n=5),
        model_version=_state.model_version,
    )


# ── App factory ───────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="SME Credit Risk Engine",
        description=(
            "Alternative credit scoring API for SME loan applications "
            "in emerging markets. Uses XGBoost + SHAP for explainable decisions."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        contact={"name": "SME Credit Risk Engine", "url": "https://github.com"},
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Startup ───────────────────────────────────────────────────────────────
    @app.on_event("startup")
    async def startup() -> None:
        _load_model_from_disk()

    # ── Error handlers ────────────────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled error: {exc}")
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "error": str(exc)},
        )

    # ── System routes ─────────────────────────────────────────────────────────
    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=_state.is_loaded(),
            model_name=_state.model_name,
            feature_count=len(_state.feature_names),
        )

    @app.get("/model/info", tags=["System"])
    async def model_info() -> dict:
        return {
            "version":       _state.model_version,
            "model_name":    _state.model_name,
            "model_loaded":  _state.is_loaded(),
            "feature_count": len(_state.feature_names),
            "features":      _state.feature_names,
            "report":        _state.report,
        }

    @app.get("/metrics", tags=["System"])
    async def metrics() -> dict:
        if not _state.report:
            raise HTTPException(
                status_code=404,
                detail="No model report found. Run training pipeline first.",
            )
        return _state.report

    # ── Prediction routes ─────────────────────────────────────────────────────
    @app.post(
        "/predict",
        response_model=PredictionResponse,
        status_code=status.HTTP_200_OK,
        tags=["Prediction"],
        summary="Score a single loan application",
    )
    async def predict(application: LoanApplicationInput) -> PredictionResponse:
        if not _state.is_loaded():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded. Run `python -m src.models.train` first.",
            )
        return _score(application)

    @app.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        status_code=status.HTTP_200_OK,
        tags=["Prediction"],
        summary="Score up to 100 applications in one call",
    )
    async def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
        if not _state.is_loaded():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded.",
            )
        predictions = [_score(app) for app in request.applications]
        return BatchPredictionResponse(
            predictions=predictions,
            total=len(predictions),
            approved=sum(1 for p in predictions if p.decision == "approve"),
            review=sum(1 for p in predictions if p.decision == "review"),
            declined=sum(1 for p in predictions if p.decision == "decline"),
        )

    @app.post(
        "/explain",
        response_model=ExplainResponse,
        status_code=status.HTTP_200_OK,
        tags=["Prediction"],
        summary="Full SHAP explanation for a single application",
    )
    async def explain(application: LoanApplicationInput) -> ExplainResponse:
        if not _state.is_loaded():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded.",
            )
        X = _to_dataframe(application)
        prob = float(_state.model.predict_proba(X)[0, 1])
        tier, _ = _tier_and_decision(prob)
        shap_vals, base_val = _compute_shap(X)
        return ExplainResponse(
            probability_of_default=round(prob, 4),
            risk_tier=tier,
            all_shap_factors=_shap_factors(shap_vals),
            base_value=round(base_val, 4),
            model_version=_state.model_version,
        )

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
