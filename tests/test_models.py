"""
Phase 2 unit tests — model training, evaluation, and inference.

Run with:
    pytest tests/test_models.py -v
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import FeatureEngineer
from src.ingestion.synthetic_data import SyntheticSMEGenerator
from src.models.train import CreditRiskTrainer, ks_statistic, gini_coefficient


# ── Shared fixtures ───────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def prepared_data():
    """Generate data and run feature engineering once for all model tests."""
    gen = SyntheticSMEGenerator(seed=42)
    raw = gen.generate(n=800)   # small for speed

    fe = FeatureEngineer(random_seed=42)
    featured = fe.create_features(raw)
    encoded = fe.encode_categoricals(featured)

    # Fill macro cols (absent without World Bank fetch)
    macro_cols = [c for c in fe.get_feature_columns() if c.startswith("macro_")]
    for col in macro_cols:
        if col not in encoded.columns:
            encoded[col] = 0.0

    X_train, X_test, y_train, y_test = fe.prepare_train_test(encoded)
    return X_train, X_test, y_train, y_test


@pytest.fixture(scope="module")
def trained_trainer(prepared_data, tmp_path_factory):
    """Train a minimal trainer (no SMOTE, 2-fold CV) for fast tests."""
    X_train, X_test, y_train, y_test = prepared_data
    tmp = tmp_path_factory.mktemp("models")

    trainer = CreditRiskTrainer(
        model_path=str(tmp),
        random_seed=42,
        use_smote=False,   # skip SMOTE for speed
        cv_folds=2,
    )
    # Only train XGBoost to keep tests fast
    config = CreditRiskTrainer.MODEL_CONFIGS["xgboost"]
    trainer.feature_names = list(X_train.columns)
    trainer._train_model("xgboost", config, X_train, y_train)
    trainer.metrics["xgboost"] = trainer._evaluate("xgboost", X_test, y_test)
    trainer.best_model_name = "xgboost"
    return trainer, X_test, y_test


# ── Metric helper tests ───────────────────────────────────────────────────────

class TestMetricHelpers:
    def test_ks_statistic_range(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, size=200)
        p = rng.random(size=200)
        ks = ks_statistic(y, p)
        assert 0.0 <= ks <= 1.0

    def test_ks_perfect_model(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        p = np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.9])
        assert ks_statistic(y, p) == pytest.approx(1.0, abs=0.01)

    def test_gini_range(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, size=200)
        p = rng.random(size=200)
        g = gini_coefficient(y, p)
        assert -1.0 <= g <= 1.0

    def test_gini_equals_2auc_minus_1(self):
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(2)
        y = rng.integers(0, 2, size=300)
        p = rng.random(size=300)
        expected = 2 * roc_auc_score(y, p) - 1
        assert gini_coefficient(y, p) == pytest.approx(expected, abs=1e-9)


# ── Training tests ────────────────────────────────────────────────────────────

class TestModelTraining:
    def test_model_is_fitted(self, trained_trainer):
        trainer, _, _ = trained_trainer
        assert "xgboost" in trainer.models
        assert trainer.models["xgboost"] is not None

    def test_feature_names_populated(self, trained_trainer):
        trainer, _, _ = trained_trainer
        assert len(trainer.feature_names) > 0

    def test_best_model_set(self, trained_trainer):
        trainer, _, _ = trained_trainer
        assert trainer.best_model_name == "xgboost"


# ── Evaluation tests ──────────────────────────────────────────────────────────

class TestModelEvaluation:
    def test_roc_auc_above_random(self, trained_trainer):
        trainer, _, _ = trained_trainer
        assert trainer.metrics["xgboost"]["roc_auc"] > 0.55

    def test_pr_auc_positive(self, trained_trainer):
        trainer, _, _ = trained_trainer
        assert trainer.metrics["xgboost"]["pr_auc"] > 0.0

    def test_ks_statistic_in_range(self, trained_trainer):
        trainer, _, _ = trained_trainer
        ks = trainer.metrics["xgboost"]["ks_statistic"]
        assert 0.0 <= ks <= 1.0

    def test_gini_positive(self, trained_trainer):
        trainer, _, _ = trained_trainer
        assert trainer.metrics["xgboost"]["gini"] > 0.0

    def test_brier_score_in_range(self, trained_trainer):
        trainer, _, _ = trained_trainer
        brier = trainer.metrics["xgboost"]["brier_score"]
        assert 0.0 <= brier <= 1.0

    def test_f1_score_in_range(self, trained_trainer):
        trainer, _, _ = trained_trainer
        f1 = trainer.metrics["xgboost"]["f1_score"]
        assert 0.0 <= f1 <= 1.0

    def test_classification_report_keys(self, trained_trainer):
        trainer, _, _ = trained_trainer
        report = trainer.metrics["xgboost"]["classification_report"]
        assert "0" in report or "0.0" in report
        assert "accuracy" in report

    def test_cv_metrics_present(self, trained_trainer):
        trainer, _, _ = trained_trainer
        m = trainer.metrics["xgboost"]
        assert "cv_roc_auc_mean" in m
        assert "cv_roc_auc_std" in m
        assert "cv_pr_auc_mean" in m

    def test_cv_auc_reasonable(self, trained_trainer):
        trainer, _, _ = trained_trainer
        cv_auc = trainer.metrics["xgboost"]["cv_roc_auc_mean"]
        assert 0.5 <= cv_auc <= 1.0


# ── SMOTE tests ───────────────────────────────────────────────────────────────

class TestSMOTE:
    def test_smote_balances_classes(self, prepared_data):
        X_train, _, y_train, _ = prepared_data
        trainer = CreditRiskTrainer(use_smote=True, random_seed=42)
        trainer.feature_names = list(X_train.columns)
        X_res, y_res = trainer._apply_smote(X_train, y_train)
        counts = y_res.value_counts()
        # After SMOTE minority class should equal majority
        assert counts[0] == counts[1]

    def test_smote_preserves_feature_names(self, prepared_data):
        X_train, _, y_train, _ = prepared_data
        trainer = CreditRiskTrainer(use_smote=True, random_seed=42)
        trainer.feature_names = list(X_train.columns)
        X_res, _ = trainer._apply_smote(X_train, y_train)
        assert list(X_res.columns) == list(X_train.columns)

    def test_smote_increases_minority(self, prepared_data):
        X_train, _, y_train, _ = prepared_data
        original_minority = int((y_train == 1).sum())
        trainer = CreditRiskTrainer(use_smote=True, random_seed=42)
        trainer.feature_names = list(X_train.columns)
        _, y_res = trainer._apply_smote(X_train, y_train)
        new_minority = int((y_res == 1).sum())
        assert new_minority >= original_minority


# ── Persistence tests ─────────────────────────────────────────────────────────

class TestPersistence:
    def test_save_creates_model_file(self, trained_trainer):
        trainer, _, _ = trained_trainer
        trainer._save_artefacts(trainer.models["xgboost"])
        model_file = Path(trainer.model_path) / "xgboost_credit_risk.pkl"
        assert model_file.exists()

    def test_save_creates_feature_file(self, trained_trainer):
        trainer, _, _ = trained_trainer
        features_file = Path(trainer.model_path) / "feature_names.json"
        assert features_file.exists()

    def test_feature_file_is_valid_json(self, trained_trainer):
        trainer, _, _ = trained_trainer
        features_file = Path(trainer.model_path) / "feature_names.json"
        with open(features_file) as f:
            names = json.load(f)
        assert isinstance(names, list)
        assert len(names) == len(trainer.feature_names)

    def test_model_file_is_loadable(self, trained_trainer):
        trainer, _, _ = trained_trainer
        model_file = Path(trainer.model_path) / "xgboost_credit_risk.pkl"
        with open(model_file, "rb") as f:
            loaded = pickle.load(f)
        assert hasattr(loaded, "predict_proba")


# ── Inference tests ───────────────────────────────────────────────────────────

class TestInference:
    def test_predict_proba_single_returns_dict(self, trained_trainer, prepared_data):
        trainer, X_test, _ = trained_trainer
        sample = X_test.iloc[0].to_dict()
        result = trainer.predict_proba_single(sample)
        assert isinstance(result, dict)

    def test_predict_proba_single_keys(self, trained_trainer, prepared_data):
        trainer, X_test, _ = trained_trainer
        sample = X_test.iloc[0].to_dict()
        result = trainer.predict_proba_single(sample)
        assert "probability_of_default" in result
        assert "risk_tier" in result
        assert "decision" in result
        assert "top_risk_factors" in result

    def test_probability_in_range(self, trained_trainer, prepared_data):
        trainer, X_test, _ = trained_trainer
        sample = X_test.iloc[0].to_dict()
        result = trainer.predict_proba_single(sample)
        assert 0.0 <= result["probability_of_default"] <= 1.0

    def test_risk_tier_valid(self, trained_trainer, prepared_data):
        trainer, X_test, _ = trained_trainer
        valid_tiers = {"very_low", "low", "medium", "high", "very_high"}
        for i in range(min(10, len(X_test))):
            sample = X_test.iloc[i].to_dict()
            result = trainer.predict_proba_single(sample)
            assert result["risk_tier"] in valid_tiers

    def test_decision_valid(self, trained_trainer, prepared_data):
        trainer, X_test, _ = trained_trainer
        valid_decisions = {"approve", "review", "decline"}
        sample = X_test.iloc[0].to_dict()
        result = trainer.predict_proba_single(sample)
        assert result["decision"] in valid_decisions

    def test_top_risk_factors_count(self, trained_trainer, prepared_data):
        trainer, X_test, _ = trained_trainer
        sample = X_test.iloc[0].to_dict()
        result = trainer.predict_proba_single(sample)
        assert len(result["top_risk_factors"]) == 5

    def test_top_risk_factors_structure(self, trained_trainer, prepared_data):
        trainer, X_test, _ = trained_trainer
        sample = X_test.iloc[0].to_dict()
        result = trainer.predict_proba_single(sample)
        for factor in result["top_risk_factors"]:
            assert "feature" in factor
            assert "shap_value" in factor
            assert "direction" in factor
            assert factor["direction"] in {"increases_risk", "decreases_risk"}

    def test_high_risk_profile_scores_higher(self, trained_trainer, prepared_data):
        """A clearly risky profile should score higher than a safe one."""
        trainer, X_test, _ = trained_trainer
        base = X_test.iloc[0].to_dict()

        # Safe profile
        safe = base.copy()
        safe["previous_loan_default"] = 0
        safe["credit_history_score"] = 0.0
        safe["debt_to_income_ratio"] = 0.05

        # Risky profile
        risky = base.copy()
        risky["previous_loan_default"] = 1
        risky["credit_history_score"] = 1.0
        risky["debt_to_income_ratio"] = 2.0

        safe_prob  = trainer.predict_proba_single(safe)["probability_of_default"]
        risky_prob = trainer.predict_proba_single(risky)["probability_of_default"]
        assert risky_prob > safe_prob
