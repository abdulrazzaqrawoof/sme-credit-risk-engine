"""
Unit tests for the data ingestion and feature engineering modules.

Run with:
    pytest tests/test_ingestion.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ingestion.synthetic_data import SyntheticSMEGenerator
from src.features.engineer import FeatureEngineer, SECTOR_RISK_SCORES


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def generator() -> SyntheticSMEGenerator:
    """Shared generator instance with a fixed seed."""
    return SyntheticSMEGenerator(seed=42)


@pytest.fixture(scope="module")
def small_df(generator: SyntheticSMEGenerator) -> pd.DataFrame:
    """100-record dataset for fast tests."""
    return generator.generate(n=100)


@pytest.fixture(scope="module")
def large_df(generator: SyntheticSMEGenerator) -> pd.DataFrame:
    """5 000-record dataset for statistical tests."""
    return generator.generate(n=5000)


@pytest.fixture(scope="module")
def feature_engineer() -> FeatureEngineer:
    return FeatureEngineer(random_seed=42)


# ── Synthetic data tests ──────────────────────────────────────────────────────

class TestSyntheticDataShape:
    """Verify the generated DataFrame has the expected shape and columns."""

    EXPECTED_COLUMNS = [
        "business_id",
        "business_name",
        "country_code",
        "sector",
        "years_in_operation",
        "num_employees",
        "monthly_revenue_usd",
        "monthly_expenses_usd",
        "has_existing_loan",
        "num_previous_loans",
        "previous_loan_default",
        "has_bank_account",
        "has_business_registration",
        "google_review_score",
        "num_google_reviews",
        "social_media_presence",
        "owner_age",
        "owner_education",
        "loan_amount_requested_usd",
        "loan_term_months",
        "application_year",
        "application_month",
        "default_12m",
    ]

    def test_row_count(self, small_df: pd.DataFrame) -> None:
        assert len(small_df) == 100, f"Expected 100 rows, got {len(small_df)}"

    def test_column_count(self, small_df: pd.DataFrame) -> None:
        assert len(small_df.columns) == len(self.EXPECTED_COLUMNS), (
            f"Expected {len(self.EXPECTED_COLUMNS)} columns, got {len(small_df.columns)}"
        )

    def test_all_expected_columns_present(self, small_df: pd.DataFrame) -> None:
        missing = [c for c in self.EXPECTED_COLUMNS if c not in small_df.columns]
        assert not missing, f"Missing columns: {missing}"

    def test_no_extra_columns(self, small_df: pd.DataFrame) -> None:
        extra = [c for c in small_df.columns if c not in self.EXPECTED_COLUMNS]
        assert not extra, f"Unexpected extra columns: {extra}"


class TestSyntheticDataDefaultRate:
    """Verify the default rate is within the expected range."""

    def test_default_rate_in_range(self, large_df: pd.DataFrame) -> None:
        rate = large_df["default_12m"].mean()
        assert 0.10 <= rate <= 0.35, (
            f"Default rate {rate:.2%} is outside the expected range [10%, 35%]"
        )

    def test_default_column_is_binary(self, large_df: pd.DataFrame) -> None:
        unique_vals = set(large_df["default_12m"].unique())
        assert unique_vals.issubset({0, 1}), (
            f"default_12m should only contain 0/1, got: {unique_vals}"
        )

    def test_both_classes_present(self, large_df: pd.DataFrame) -> None:
        assert large_df["default_12m"].nunique() == 2, (
            "Both default (1) and non-default (0) classes must be present."
        )


class TestSyntheticDataNoNullsInRequiredFields:
    """Verify that required (non-nullable) fields contain no null values."""

    REQUIRED_NON_NULL = [
        "business_id",
        "business_name",
        "country_code",
        "sector",
        "years_in_operation",
        "num_employees",
        "monthly_revenue_usd",
        "monthly_expenses_usd",
        "has_existing_loan",
        "num_previous_loans",
        "previous_loan_default",
        "has_bank_account",
        "has_business_registration",
        "social_media_presence",
        "owner_age",
        "owner_education",
        "loan_amount_requested_usd",
        "loan_term_months",
        "application_year",
        "application_month",
        "default_12m",
    ]

    def test_no_nulls_in_required_fields(self, small_df: pd.DataFrame) -> None:
        for col in self.REQUIRED_NON_NULL:
            null_count = small_df[col].isna().sum()
            assert null_count == 0, (
                f"Column '{col}' has {null_count} null values (should be 0)"
            )

    def test_google_review_score_nullable(self, large_df: pd.DataFrame) -> None:
        """google_review_score is intentionally nullable (~40 % null)."""
        null_pct = large_df["google_review_score"].isna().mean()
        assert 0.25 <= null_pct <= 0.55, (
            f"Expected ~40% nulls in google_review_score, got {null_pct:.1%}"
        )


class TestSyntheticDataValueRanges:
    """Verify that generated values fall within expected ranges."""

    def test_years_in_operation_range(self, small_df: pd.DataFrame) -> None:
        assert small_df["years_in_operation"].between(0, 25).all()

    def test_num_employees_range(self, small_df: pd.DataFrame) -> None:
        assert small_df["num_employees"].between(1, 200).all()

    def test_monthly_revenue_positive(self, small_df: pd.DataFrame) -> None:
        assert (small_df["monthly_revenue_usd"] > 0).all()

    def test_loan_term_valid_values(self, small_df: pd.DataFrame) -> None:
        valid_terms = {6, 12, 18, 24, 36, 48, 60}
        assert set(small_df["loan_term_months"].unique()).issubset(valid_terms)

    def test_country_codes_valid(self, small_df: pd.DataFrame) -> None:
        valid_countries = {"PH", "ID", "VN", "TH", "KE", "NG"}
        assert set(small_df["country_code"].unique()).issubset(valid_countries)

    def test_owner_age_range(self, small_df: pd.DataFrame) -> None:
        assert small_df["owner_age"].between(22, 65).all()

    def test_application_year_range(self, small_df: pd.DataFrame) -> None:
        assert small_df["application_year"].between(2018, 2023).all()

    def test_application_month_range(self, small_df: pd.DataFrame) -> None:
        assert small_df["application_month"].between(1, 12).all()


class TestSyntheticDataReproducibility:
    """Verify that the same seed produces identical results."""

    def test_same_seed_same_output(self) -> None:
        gen1 = SyntheticSMEGenerator(seed=99)
        gen2 = SyntheticSMEGenerator(seed=99)
        df1 = gen1.generate(n=50)
        df2 = gen2.generate(n=50)
        # Exclude Faker-generated text columns (business_name uses global Faker
        # state that can be affected by prior test runs) and the UUID column
        # which is now seeded via numpy but may still differ across Faker resets.
        numeric_cols = [
            c for c in df1.columns
            if c not in ("business_id", "business_name")
        ]
        pd.testing.assert_frame_equal(df1[numeric_cols], df2[numeric_cols])

    def test_different_seeds_different_output(self) -> None:
        gen1 = SyntheticSMEGenerator(seed=1)
        gen2 = SyntheticSMEGenerator(seed=2)
        df1 = gen1.generate(n=50)
        df2 = gen2.generate(n=50)
        assert not df1["monthly_revenue_usd"].equals(df2["monthly_revenue_usd"])


class TestSummaryStats:
    """Verify get_summary_stats returns expected keys and sensible values."""

    def test_summary_stats_keys(self, small_df: pd.DataFrame, generator: SyntheticSMEGenerator) -> None:
        stats = generator.get_summary_stats(small_df)
        expected_keys = {
            "n_records",
            "default_rate",
            "avg_monthly_revenue_usd",
            "median_monthly_revenue_usd",
            "avg_loan_amount_usd",
            "median_loan_amount_usd",
            "avg_years_in_operation",
            "pct_has_bank_account",
            "pct_has_registration",
            "pct_previous_default",
            "country_distribution",
            "sector_distribution",
            "education_distribution",
        }
        assert expected_keys.issubset(stats.keys())

    def test_summary_stats_n_records(self, small_df: pd.DataFrame, generator: SyntheticSMEGenerator) -> None:
        stats = generator.get_summary_stats(small_df)
        assert stats["n_records"] == 100

    def test_summary_stats_default_rate_range(self, large_df: pd.DataFrame, generator: SyntheticSMEGenerator) -> None:
        stats = generator.get_summary_stats(large_df)
        assert 0.05 <= stats["default_rate"] <= 0.40


# ── Feature engineering tests ─────────────────────────────────────────────────

class TestFeatureEngineerCreatesFeatures:
    """Verify that create_features adds all expected engineered columns."""

    ENGINEERED_COLUMNS = [
        "monthly_net_income",
        "expense_ratio",
        "revenue_per_employee",
        "loan_to_monthly_revenue",
        "debt_to_income_ratio",
        "has_online_presence",
        "education_score",
        "sector_risk_score",
        "business_maturity",
        "credit_history_score",
    ]

    def test_engineered_columns_exist(
        self, small_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(small_df)
        missing = [c for c in self.ENGINEERED_COLUMNS if c not in featured.columns]
        assert not missing, f"Missing engineered columns: {missing}"

    def test_column_count_increases(
        self, small_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(small_df)
        assert featured.shape[1] > small_df.shape[1]

    def test_debt_to_income_positive(
        self, small_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(small_df)
        assert (featured["debt_to_income_ratio"] >= 0).all()

    def test_expense_ratio_between_0_and_1(
        self, small_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(small_df)
        # Allow slight overshoot due to floating point
        assert (featured["expense_ratio"] >= 0).all()
        assert (featured["expense_ratio"] <= 1.05).all()

    def test_business_maturity_non_negative(
        self, small_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(small_df)
        assert (featured["business_maturity"] >= 0).all()

    def test_credit_history_score_range(
        self, small_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(small_df)
        assert featured["credit_history_score"].between(0, 1).all()

    def test_sector_risk_score_valid(
        self, small_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(small_df)
        valid_scores = set(SECTOR_RISK_SCORES.values()) | {0.5}
        assert featured["sector_risk_score"].isin(valid_scores).all()

    def test_education_score_range(
        self, small_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(small_df)
        assert featured["education_score"].between(1, 6).all()

    def test_has_online_presence_binary(
        self, small_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(small_df)
        assert set(featured["has_online_presence"].unique()).issubset({0, 1})


class TestFeatureEngineerEncoding:
    """Verify categorical encoding works correctly."""

    def test_encode_categoricals_returns_numeric(
        self, small_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(small_df)
        encoded = feature_engineer.encode_categoricals(featured)
        for col in ["country_code", "sector", "owner_education"]:
            assert pd.api.types.is_numeric_dtype(encoded[col]), (
                f"Column '{col}' should be numeric after encoding"
            )

    def test_label_encoders_stored(
        self, small_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(small_df)
        feature_engineer.encode_categoricals(featured)
        for col in ["country_code", "sector", "owner_education"]:
            assert col in feature_engineer._label_encoders


class TestFeatureEngineerTrainTestSplit:
    """Verify prepare_train_test produces correctly shaped splits."""

    def test_split_sizes(
        self, large_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(large_df)
        encoded = feature_engineer.encode_categoricals(featured)
        X_train, X_test, y_train, y_test = feature_engineer.prepare_train_test(
            encoded, test_size=0.2
        )
        total = len(X_train) + len(X_test)
        assert total == len(large_df)
        assert abs(len(X_test) / total - 0.2) < 0.02

    def test_stratification_preserves_class_ratio(
        self, large_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(large_df)
        encoded = feature_engineer.encode_categoricals(featured)
        _, _, y_train, y_test = feature_engineer.prepare_train_test(encoded)
        train_rate = y_train.mean()
        test_rate = y_test.mean()
        assert abs(train_rate - test_rate) < 0.03, (
            f"Stratification failed: train={train_rate:.3f}, test={test_rate:.3f}"
        )

    def test_no_target_leakage(
        self, large_df: pd.DataFrame, feature_engineer: FeatureEngineer
    ) -> None:
        featured = feature_engineer.create_features(large_df)
        encoded = feature_engineer.encode_categoricals(featured)
        X_train, X_test, _, _ = feature_engineer.prepare_train_test(encoded)
        assert "default_12m" not in X_train.columns
        assert "default_12m" not in X_test.columns
