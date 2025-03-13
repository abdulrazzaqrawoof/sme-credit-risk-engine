"""
Feature engineering pipeline for the SME Credit Risk Engine.

Loads raw SME application data and World Bank macro data, merges them,
and produces a model-ready feature matrix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

try:
    from config.settings import settings

    _SEED: int = settings.RANDOM_SEED
except Exception:  # noqa: BLE001
    _SEED = 42

# ── Sector risk scores (domain-informed priors) ───────────────────────────────
SECTOR_RISK_SCORES: dict[str, float] = {
    "agriculture": 0.70,
    "construction": 0.60,
    "transport": 0.55,
    "manufacturing": 0.50,
    "food_beverage": 0.45,
    "retail": 0.40,
    "healthcare": 0.30,
    "services": 0.35,
}

EDUCATION_ORDINAL: dict[str, int] = {
    "primary": 1,
    "secondary": 2,
    "vocational": 3,
    "bachelor": 4,
    "master": 5,
    "phd": 6,
}

# Columns that must be present in the raw SME dataset
REQUIRED_SME_COLUMNS: list[str] = [
    "business_id",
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
    "social_media_presence",
    "owner_age",
    "owner_education",
    "loan_amount_requested_usd",
    "loan_term_months",
    "application_year",
    "default_12m",
]


class FeatureEngineer:
    """
    Transforms raw SME loan application data into a model-ready feature matrix.

    Usage
    -----
    >>> fe = FeatureEngineer()
    >>> sme_df  = fe.load_sme_data("data/raw/sme_loan_applications.csv")
    >>> macro_df = fe.load_macro_data("data/external/world_bank_macro.csv")
    >>> merged  = fe.merge_macro_features(sme_df, macro_df)
    >>> featured = fe.create_features(merged)
    >>> encoded  = fe.encode_categoricals(featured)
    >>> X_train, X_test, y_train, y_test = fe.prepare_train_test(encoded)
    """

    def __init__(self, random_seed: int = _SEED) -> None:
        self.random_seed = random_seed
        self._label_encoders: dict[str, LabelEncoder] = {}

    # ── Data loading ──────────────────────────────────────────────────────────

    def load_sme_data(self, path: str) -> pd.DataFrame:
        """Load raw SME application CSV and validate required columns."""
        df = pd.read_csv(path)
        missing = [c for c in REQUIRED_SME_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"SME data is missing required columns: {missing}")
        logger.info(f"Loaded SME data: {df.shape[0]} rows from {path}")
        return df

    def load_macro_data(self, path: str) -> pd.DataFrame:
        """Load World Bank macro CSV (tidy format)."""
        df = pd.read_csv(path)
        logger.info(f"Loaded macro data: {df.shape[0]} rows from {path}")
        return df

    # ── Merging ───────────────────────────────────────────────────────────────

    def merge_macro_features(
        self, sme_df: pd.DataFrame, macro_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Pivot macro data to wide format and left-join onto the SME DataFrame
        on (country_code, application_year).

        Each indicator becomes its own column, e.g. ``macro_gdp_growth``.
        """
        # Pivot: one row per (country_code, year), one column per indicator
        pivot = macro_df.pivot_table(
            index=["country_code", "year"],
            columns="indicator_code",
            values="value",
            aggfunc="mean",
        ).reset_index()

        # Rename indicator columns to friendly snake_case names
        rename_map = {
            "NY.GDP.MKTP.KD.ZG": "macro_gdp_growth_pct",
            "FP.CPI.TOTL.ZG": "macro_inflation_pct",
            "SL.UEM.TOTL.ZS": "macro_unemployment_pct",
            "IC.BUS.EASE.XQ": "macro_ease_of_business",
            "FS.AST.DOMS.GD.ZS": "macro_domestic_credit_pct_gdp",
            "NY.GDP.PCAP.KD": "macro_gdp_per_capita",
        }
        pivot = pivot.rename(columns=rename_map)
        pivot = pivot.rename(columns={"year": "application_year"})

        merged = sme_df.merge(
            pivot,
            on=["country_code", "application_year"],
            how="left",
        )
        logger.info(
            f"Merged macro features: {merged.shape[0]} rows, "
            f"{merged.shape[1]} columns (was {sme_df.shape[1]})"
        )
        return merged

    # ── Feature creation ──────────────────────────────────────────────────────

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Derive engineered features from the raw + merged DataFrame.

        New columns added
        -----------------
        debt_to_income_ratio, monthly_net_income, expense_ratio,
        revenue_per_employee, loan_to_monthly_revenue, has_online_presence,
        education_score, sector_risk_score, business_maturity,
        credit_history_score
        """
        df = df.copy()

        # ── Financial ratios ──────────────────────────────────────────────────
        df["monthly_net_income"] = (
            df["monthly_revenue_usd"] - df["monthly_expenses_usd"]
        )
        df["expense_ratio"] = df["monthly_expenses_usd"] / (
            df["monthly_revenue_usd"] + 1e-9
        )
        df["revenue_per_employee"] = df["monthly_revenue_usd"] / (
            df["num_employees"] + 1e-9
        )
        df["loan_to_monthly_revenue"] = df["loan_amount_requested_usd"] / (
            df["monthly_revenue_usd"] + 1e-9
        )
        # Total repayment burden relative to total income over loan term
        df["debt_to_income_ratio"] = df["loan_amount_requested_usd"] / (
            df["monthly_revenue_usd"] * df["loan_term_months"] + 1e-9
        )

        # ── Online presence ───────────────────────────────────────────────────
        df["has_online_presence"] = (
            df["google_review_score"].notna() | df["social_media_presence"]
        ).astype(int)

        # ── Education ordinal score ───────────────────────────────────────────
        df["education_score"] = (
            df["owner_education"].map(EDUCATION_ORDINAL).fillna(1).astype(int)
        )

        # ── Sector risk score ─────────────────────────────────────────────────
        df["sector_risk_score"] = (
            df["sector"].map(SECTOR_RISK_SCORES).fillna(0.5)
        )

        # ── Business maturity (log-transformed years) ─────────────────────────
        df["business_maturity"] = np.log1p(df["years_in_operation"])

        # ── Credit history composite score ────────────────────────────────────
        # Range [0, 1]: 0 = clean history, 1 = high-risk history
        df["credit_history_score"] = (
            (df["num_previous_loans"] / 5.0).clip(0, 1) * 0.4
            + df["previous_loan_default"].astype(float) * 0.6
        )

        logger.info(
            f"Created engineered features. DataFrame now has {df.shape[1]} columns."
        )
        return df

    # ── Encoding ──────────────────────────────────────────────────────────────

    def encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Label-encode categorical columns: country_code, sector, owner_education.

        Encoders are stored in ``self._label_encoders`` for inverse-transform
        or inference-time use.
        """
        df = df.copy()
        for col in ["country_code", "sector", "owner_education"]:
            if col not in df.columns:
                continue
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self._label_encoders[col] = le
            logger.debug(f"Label-encoded '{col}': {list(le.classes_)}")
        return df

    # ── Feature column list ───────────────────────────────────────────────────

    def get_feature_columns(self) -> list[str]:
        """
        Return the ordered list of feature columns used for model training.

        Excludes identifier columns (business_id, business_name) and the
        target (default_12m).
        """
        return [
            # Raw features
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
            # Engineered features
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
            # Macro features (may be NaN if macro data not merged)
            "macro_gdp_growth_pct",
            "macro_inflation_pct",
            "macro_unemployment_pct",
            "macro_ease_of_business",
            "macro_domestic_credit_pct_gdp",
            "macro_gdp_per_capita",
        ]

    # ── Train / test split ────────────────────────────────────────────────────

    def prepare_train_test(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        target_col: str = "default_12m",
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split *df* into train and test sets.

        Returns
        -------
        X_train, X_test, y_train, y_test
        """
        feature_cols = [c for c in self.get_feature_columns() if c in df.columns]
        X = df[feature_cols]
        y = df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.random_seed,
            stratify=y,
        )
        logger.info(
            f"Train/test split: {len(X_train)} train / {len(X_test)} test "
            f"(stratified, test_size={test_size})"
        )
        return X_train, X_test, y_train, y_test


# ── CLI entry-point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        from config.settings import settings

        raw_path = settings.DATA_RAW_PATH
        processed_path = settings.DATA_PROCESSED_PATH
        external_path = settings.DATA_EXTERNAL_PATH
    except Exception:  # noqa: BLE001
        raw_path = "data/raw/"
        processed_path = "data/processed/"
        external_path = "data/external/"

    fe = FeatureEngineer()
    sme_df = fe.load_sme_data(f"{raw_path}sme_loan_applications.csv")

    macro_path = Path(external_path) / "world_bank_macro.csv"
    if macro_path.exists():
        macro_df = fe.load_macro_data(str(macro_path))
        sme_df = fe.merge_macro_features(sme_df, macro_df)

    featured = fe.create_features(sme_df)
    encoded = fe.encode_categoricals(featured)

    out = Path(processed_path) / "sme_features.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    encoded.to_csv(out, index=False)
    logger.success(f"Saved feature matrix → {out.resolve()}")

    X_train, X_test, y_train, y_test = fe.prepare_train_test(encoded)
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test  shape: {X_test.shape}")
