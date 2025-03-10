"""
World Bank macroeconomic data ingester.

Fetches key indicators for target emerging-market countries using the
wbgapi library and returns a tidy pandas DataFrame.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import pandas as pd
import wbgapi as wb
from loguru import logger

# ── Constants ─────────────────────────────────────────────────────────────────

COUNTRIES: list[str] = ["PHL", "IDN", "VNM", "THA", "KEN", "NGA"]

COUNTRY_CODE_MAP: dict[str, str] = {
    "PHL": "PH",
    "IDN": "ID",
    "VNM": "VN",
    "THA": "TH",
    "KEN": "KE",
    "NGA": "NG",
}

INDICATORS: dict[str, str] = {
    "NY.GDP.MKTP.KD.ZG": "GDP Growth (%)",
    "FP.CPI.TOTL.ZG": "Inflation (%)",
    "SL.UEM.TOTL.ZS": "Unemployment (%)",
    "IC.BUS.EASE.XQ": "Ease of Doing Business Score",
    "FS.AST.DOMS.GD.ZS": "Domestic Credit to Private Sector (% GDP)",
    "NY.GDP.PCAP.KD": "GDP per Capita (constant 2015 USD)",
}

START_YEAR: int = 2015
END_YEAR: int = 2023


class WorldBankIngester:
    """
    Fetches World Bank macroeconomic indicators for a set of emerging-market
    countries and returns a clean, tidy DataFrame.

    Usage
    -----
    >>> ingester = WorldBankIngester()
    >>> df = ingester.fetch_all()
    >>> ingester.save_to_csv(df, "data/external/")
    """

    def __init__(
        self,
        countries: list[str] = COUNTRIES,
        indicators: dict[str, str] = INDICATORS,
        start_year: int = START_YEAR,
        end_year: int = END_YEAR,
    ) -> None:
        self.countries = countries
        self.indicators = indicators
        self.start_year = start_year
        self.end_year = end_year

    # ── Public API ────────────────────────────────────────────────────────────

    def fetch_all(self) -> pd.DataFrame:
        """
        Fetch all configured indicators for all configured countries.

        Returns
        -------
        pd.DataFrame
            Columns: country_code, country_name, year, indicator_code,
                     indicator_name, value
        """
        records: list[dict] = []

        for indicator_code, indicator_name in self.indicators.items():
            logger.info(f"Fetching indicator: {indicator_code} — {indicator_name}")
            chunk = self._fetch_indicator(indicator_code, indicator_name)
            records.extend(chunk)
            logger.debug(f"  → {len(chunk)} records retrieved")

        if not records:
            logger.warning("No records fetched from World Bank API.")
            return pd.DataFrame(
                columns=[
                    "country_code",
                    "country_name",
                    "year",
                    "indicator_code",
                    "indicator_name",
                    "value",
                ]
            )

        df = pd.DataFrame(records)
        df = df.dropna(subset=["value"])
        df = df.sort_values(["country_code", "indicator_code", "year"]).reset_index(
            drop=True
        )

        logger.success(
            f"Fetched {len(df)} total records across "
            f"{df['country_code'].nunique()} countries and "
            f"{df['indicator_code'].nunique()} indicators."
        )
        return df

    def save_to_csv(self, df: pd.DataFrame, path: str) -> Path:
        """
        Save the DataFrame to a CSV file in *path*.

        Parameters
        ----------
        df : pd.DataFrame
            The DataFrame returned by :meth:`fetch_all`.
        path : str
            Directory where the CSV will be written.

        Returns
        -------
        Path
            Absolute path to the saved file.
        """
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "world_bank_macro.csv"
        df.to_csv(out_file, index=False)
        logger.success(f"Saved {len(df)} rows to {out_file.resolve()}")
        return out_file.resolve()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _fetch_indicator(
        self, indicator_code: str, indicator_name: str
    ) -> list[dict]:
        """Fetch a single indicator for all countries and return as a list of dicts."""
        records: list[dict] = []
        try:
            data = wb.data.DataFrame(
                indicator_code,
                economy=self.countries,
                time=range(self.start_year, self.end_year + 1),
                labels=True,
            )

            # wbgapi returns a DataFrame with economy as index and years as columns
            # when labels=True the index contains country names; reset to get codes
            data = data.reset_index()

            # Melt from wide to long format
            id_vars = [c for c in data.columns if not str(c).startswith("YR")]
            year_cols = [c for c in data.columns if str(c).startswith("YR")]

            melted = data.melt(
                id_vars=id_vars,
                value_vars=year_cols,
                var_name="year_str",
                value_name="value",
            )

            # Determine which column holds the ISO3 economy code
            economy_col = "economy" if "economy" in melted.columns else id_vars[0]
            name_col = (
                "Economy"
                if "Economy" in melted.columns
                else (id_vars[1] if len(id_vars) > 1 else economy_col)
            )

            for _, row in melted.iterrows():
                iso3 = str(row[economy_col]).strip()
                iso2 = COUNTRY_CODE_MAP.get(iso3, iso3)
                year = int(str(row["year_str"]).replace("YR", ""))
                value = row["value"]

                if pd.isna(value):
                    continue

                records.append(
                    {
                        "country_code": iso2,
                        "country_name": str(row.get(name_col, iso3)).strip(),
                        "year": year,
                        "indicator_code": indicator_code,
                        "indicator_name": indicator_name,
                        "value": float(value),
                    }
                )

        except Exception as exc:  # noqa: BLE001
            logger.error(
                f"Failed to fetch indicator {indicator_code}: {exc}. Skipping."
            )

        return records


# ── CLI entry-point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from config.settings import settings

    ingester = WorldBankIngester()
    df = ingester.fetch_all()
    print(df.head(20))
    print(f"\nShape: {df.shape}")
    ingester.save_to_csv(df, settings.DATA_EXTERNAL_PATH)
