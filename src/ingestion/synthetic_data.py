"""
Synthetic SME loan application data generator.

Produces realistic, statistically coherent fake data for 5 000 SME loan
applications across six emerging-market countries.  The target variable
(default_12m) is derived from a logistic function so that the dataset
exhibits ~20 % default rate and meaningful feature-target correlations.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from faker import Faker
from loguru import logger

# Try to import settings; fall back to defaults so the module is usable
# even when run in isolation (e.g. during unit tests).
try:
    from config.settings import settings

    _SEED: int = settings.RANDOM_SEED
except Exception:  # noqa: BLE001
    _SEED = 42

# ── Constants ─────────────────────────────────────────────────────────────────

COUNTRIES: list[str] = ["PH", "ID", "VN", "TH", "KE", "NG"]

SECTORS: list[str] = [
    "retail",
    "food_beverage",
    "manufacturing",
    "services",
    "agriculture",
    "construction",
    "transport",
    "healthcare",
]

EDUCATION_LEVELS: list[str] = [
    "primary",
    "secondary",
    "vocational",
    "bachelor",
    "master",
    "phd",
]

LOAN_TERMS: list[int] = [6, 12, 18, 24, 36, 48, 60]


class SyntheticSMEGenerator:
    """
    Generates a synthetic dataset of SME loan applications.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.

    Usage
    -----
    >>> gen = SyntheticSMEGenerator()
    >>> df = gen.generate(n=5000)
    >>> gen.save_to_csv(df, "data/raw/")
    >>> stats = gen.get_summary_stats(df)
    """

    def __init__(self, seed: int = _SEED) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.fake = Faker()
        Faker.seed(seed)

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(self, n: int = 5000) -> pd.DataFrame:
        """
        Generate *n* synthetic SME loan application records.

        Returns
        -------
        pd.DataFrame
            One row per application with all feature columns and the
            binary target ``default_12m``.
        """
        logger.info(f"Generating {n} synthetic SME loan applications (seed={self.seed}) …")

        # ── Identity & geography ──────────────────────────────────────────────
        # Generate reproducible UUIDs using the seeded rng (two int64 → 128-bit UUID)
        hi = self.rng.integers(0, 2**63, size=n, dtype=np.int64)
        lo = self.rng.integers(0, 2**63, size=n, dtype=np.int64)
        business_ids = [
            str(uuid.UUID(int=(int(hi[i]) << 64) | int(lo[i])))
            for i in range(n)
        ]
        business_names = [self.fake.company() for _ in range(n)]
        country_codes = self.rng.choice(COUNTRIES, size=n)
        sectors = self.rng.choice(SECTORS, size=n)

        # ── Business profile ──────────────────────────────────────────────────
        years_in_operation = self.rng.integers(0, 26, size=n)
        num_employees = self.rng.integers(1, 201, size=n)

        # Log-normal revenue: median ~5 000 USD, clipped to [500, 500 000]
        monthly_revenue_usd = np.clip(
            self.rng.lognormal(mean=np.log(5000), sigma=1.0, size=n),
            500,
            500_000,
        )

        # Expenses: 40–90 % of revenue
        expense_ratio = self.rng.uniform(0.40, 0.90, size=n)
        monthly_expenses_usd = monthly_revenue_usd * expense_ratio

        # ── Credit history ────────────────────────────────────────────────────
        has_existing_loan = self.rng.random(size=n) < 0.45
        num_previous_loans = self.rng.integers(0, 6, size=n)

        # Higher default probability for businesses with many previous loans
        default_prob_history = np.where(num_previous_loans > 2, 0.35, 0.10)
        previous_loan_default = self.rng.random(size=n) < default_prob_history

        # ── Formal indicators ─────────────────────────────────────────────────
        has_bank_account = self.rng.random(size=n) < 0.85
        has_business_registration = self.rng.random(size=n) < 0.70

        # ── Online presence (40 % have no online presence → null) ─────────────
        has_online = self.rng.random(size=n) >= 0.40
        google_review_score: list[Optional[float]] = [
            round(float(self.rng.uniform(1.0, 5.0)), 1) if has_online[i] else None
            for i in range(n)
        ]
        num_google_reviews: list[Optional[int]] = [
            int(self.rng.integers(0, 501)) if has_online[i] else None
            for i in range(n)
        ]
        social_media_presence = self.rng.random(size=n) < 0.55

        # ── Owner profile ─────────────────────────────────────────────────────
        owner_age = self.rng.integers(22, 66, size=n)
        owner_education = self.rng.choice(EDUCATION_LEVELS, size=n)

        # ── Loan request ──────────────────────────────────────────────────────
        loan_amount_requested_usd = np.clip(
            self.rng.lognormal(mean=np.log(15_000), sigma=1.2, size=n),
            1_000,
            100_000,
        )
        loan_term_months = self.rng.choice(LOAN_TERMS, size=n)

        # ── Application date ──────────────────────────────────────────────────
        application_year = self.rng.integers(2018, 2024, size=n)
        application_month = self.rng.integers(1, 13, size=n)

        # ── Target variable: default_12m ──────────────────────────────────────
        default_12m = self._compute_default(
            monthly_revenue_usd=monthly_revenue_usd,
            loan_amount_requested_usd=loan_amount_requested_usd,
            loan_term_months=loan_term_months,
            previous_loan_default=previous_loan_default,
            years_in_operation=years_in_operation,
            has_bank_account=has_bank_account,
            has_business_registration=has_business_registration,
            google_review_score=np.array(
                [s if s is not None else 0.0 for s in google_review_score]
            ),
            has_online=has_online,
            num_employees=num_employees,
            owner_education=owner_education,
            n=n,
        )

        # ── Assemble DataFrame ────────────────────────────────────────────────
        df = pd.DataFrame(
            {
                "business_id": business_ids,
                "business_name": business_names,
                "country_code": country_codes,
                "sector": sectors,
                "years_in_operation": years_in_operation,
                "num_employees": num_employees,
                "monthly_revenue_usd": monthly_revenue_usd.round(2),
                "monthly_expenses_usd": monthly_expenses_usd.round(2),
                "has_existing_loan": has_existing_loan,
                "num_previous_loans": num_previous_loans,
                "previous_loan_default": previous_loan_default,
                "has_bank_account": has_bank_account,
                "has_business_registration": has_business_registration,
                "google_review_score": google_review_score,
                "num_google_reviews": num_google_reviews,
                "social_media_presence": social_media_presence,
                "owner_age": owner_age,
                "owner_education": owner_education,
                "loan_amount_requested_usd": loan_amount_requested_usd.round(2),
                "loan_term_months": loan_term_months,
                "application_year": application_year,
                "application_month": application_month,
                "default_12m": default_12m,
            }
        )

        actual_rate = df["default_12m"].mean()
        logger.success(
            f"Generated {len(df)} records. "
            f"Default rate: {actual_rate:.1%}  "
            f"(target ≈ 20 %)"
        )
        return df

    def save_to_csv(self, df: pd.DataFrame, path: str) -> Path:
        """Save *df* to ``{path}/sme_loan_applications.csv``."""
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "sme_loan_applications.csv"
        df.to_csv(out_file, index=False)
        logger.success(f"Saved {len(df)} rows → {out_file.resolve()}")
        return out_file.resolve()

    def get_summary_stats(self, df: pd.DataFrame) -> dict:
        """
        Return a dictionary of summary statistics for the generated dataset.

        Keys include: n_records, default_rate, avg_revenue, avg_loan_amount,
        country_distribution, sector_distribution, avg_years_in_operation.
        """
        stats = {
            "n_records": len(df),
            "default_rate": float(df["default_12m"].mean()),
            "avg_monthly_revenue_usd": float(df["monthly_revenue_usd"].mean()),
            "median_monthly_revenue_usd": float(df["monthly_revenue_usd"].median()),
            "avg_loan_amount_usd": float(df["loan_amount_requested_usd"].mean()),
            "median_loan_amount_usd": float(df["loan_amount_requested_usd"].median()),
            "avg_years_in_operation": float(df["years_in_operation"].mean()),
            "pct_has_bank_account": float(df["has_bank_account"].mean()),
            "pct_has_registration": float(df["has_business_registration"].mean()),
            "pct_previous_default": float(df["previous_loan_default"].mean()),
            "country_distribution": df["country_code"].value_counts().to_dict(),
            "sector_distribution": df["sector"].value_counts().to_dict(),
            "education_distribution": df["owner_education"].value_counts().to_dict(),
        }
        return stats

    # ── Private helpers ───────────────────────────────────────────────────────

    def _compute_default(
        self,
        monthly_revenue_usd: np.ndarray,
        loan_amount_requested_usd: np.ndarray,
        loan_term_months: np.ndarray,
        previous_loan_default: np.ndarray,
        years_in_operation: np.ndarray,
        has_bank_account: np.ndarray,
        has_business_registration: np.ndarray,
        google_review_score: np.ndarray,
        has_online: np.ndarray,
        num_employees: np.ndarray,
        owner_education: np.ndarray,
        n: int,
    ) -> np.ndarray:
        """
        Compute a binary default label using a logistic model with noise.

        The log-odds are a weighted sum of risk factors calibrated so that
        the unconditional default rate is approximately 20 %.
        """
        education_score_map = {
            "primary": 1,
            "secondary": 2,
            "vocational": 3,
            "bachelor": 4,
            "master": 5,
            "phd": 6,
        }
        edu_scores = np.array([education_score_map[e] for e in owner_education])

        # Normalised features (higher = riskier unless noted)
        log_revenue = np.log1p(monthly_revenue_usd)
        log_revenue_norm = (log_revenue - log_revenue.mean()) / log_revenue.std()

        loan_to_revenue = loan_amount_requested_usd / (
            monthly_revenue_usd * loan_term_months + 1e-9
        )
        ltr_norm = (loan_to_revenue - loan_to_revenue.mean()) / loan_to_revenue.std()

        years_norm = (years_in_operation - years_in_operation.mean()) / (
            years_in_operation.std() + 1e-9
        )

        emp_norm = (num_employees - num_employees.mean()) / (
            num_employees.std() + 1e-9
        )

        edu_norm = (edu_scores - edu_scores.mean()) / (edu_scores.std() + 1e-9)

        review_norm = (google_review_score - 3.0) / 1.5  # centred at 3.0

        # Log-odds (intercept calibrated to ~20 % base rate)
        log_odds = (
            -1.8                                    # intercept → ~20 % base rate
            - 0.6 * log_revenue_norm                # higher revenue → lower risk
            + 0.8 * ltr_norm                        # high loan-to-revenue → riskier
            + 1.5 * previous_loan_default.astype(float)  # prior default → big risk
            - 0.5 * years_norm                      # more experience → lower risk
            - 0.4 * has_bank_account.astype(float)  # bank account → lower risk
            - 0.3 * has_business_registration.astype(float)
            - 0.3 * has_online.astype(float) * review_norm  # good reviews → lower risk
            - 0.2 * emp_norm                        # more employees → lower risk
            - 0.3 * edu_norm                        # higher education → lower risk
            + self.rng.normal(0, 0.5, size=n)       # noise
        )

        prob_default = 1.0 / (1.0 + np.exp(-log_odds))
        default_12m = (self.rng.random(size=n) < prob_default).astype(int)
        return default_12m


# ── CLI entry-point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        from config.settings import settings

        raw_path = settings.DATA_RAW_PATH
    except Exception:  # noqa: BLE001
        raw_path = "data/raw/"

    gen = SyntheticSMEGenerator()
    df = gen.generate(n=5000)
    print(df.head())
    print("\nSummary stats:")
    for k, v in gen.get_summary_stats(df).items():
        print(f"  {k}: {v}")
    gen.save_to_csv(df, raw_path)
