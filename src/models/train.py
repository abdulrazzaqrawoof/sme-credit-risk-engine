"""
Phase 2 — Model Training Pipeline for the SME Credit Risk Engine.

What this module does:
  1. Loads the processed feature matrix from Phase 1
  2. Applies SMOTE to handle class imbalance on the training set only
  3. Trains two models: XGBoost and LightGBM
  4. Runs 5-fold stratified cross-validation on both
  5. Evaluates on the held-out test set:
       - ROC-AUC, PR-AUC, KS Statistic, Brier Score, F1
       - Full classification report
       - Calibration curve
  6. Computes SHAP values (TreeExplainer) and saves plots to disk
  7. Persists the best model + artefacts to models/
  8. Writes a model_report.json with all metrics

Run:
    python -m src.models.train
"""

from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from loguru import logger
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from config.settings import settings
    _SEED: int = settings.RANDOM_SEED
    _MODEL_PATH: str = settings.MODEL_PATH
    _PROCESSED_PATH: str = settings.DATA_PROCESSED_PATH
except Exception:
    _SEED = 42
    _MODEL_PATH = "models/"
    _PROCESSED_PATH = "data/processed/"


# ── Helpers ───────────────────────────────────────────────────────────────────

def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Kolmogorov-Smirnov statistic — the maximum separation between the
    cumulative distribution of predicted scores for defaulters vs non-defaulters.
    Industry standard metric for credit scorecards. Higher is better.
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def gini_coefficient(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Gini = 2 * AUC - 1. Common in credit risk reporting."""
    return 2 * roc_auc_score(y_true, y_prob) - 1


# ── Core trainer ──────────────────────────────────────────────────────────────

class CreditRiskTrainer:
    """
    Trains, evaluates, and persists credit-risk classifiers.

    Supports XGBoost and LightGBM with SMOTE oversampling,
    cross-validation, SHAP explainability, and full metric reporting.

    Usage
    -----
    >>> trainer = CreditRiskTrainer()
    >>> trainer.run_full_pipeline("data/processed/sme_features.csv")
    """

    MODEL_CONFIGS: dict[str, Any] = {
        "xgboost": {
            "class": XGBClassifier,
            "params": {
                "n_estimators": 400,
                "max_depth": 5,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 3,
                "gamma": 0.1,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "eval_metric": "aucpr",
                "verbosity": 0,
                "n_jobs": -1,
            },
        },
        "lightgbm": {
            "class": LGBMClassifier,
            "params": {
                "n_estimators": 400,
                "max_depth": 5,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_samples": 20,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "verbose": -1,
                "n_jobs": -1,
            },
        },
    }

    def __init__(
        self,
        model_path: str = _MODEL_PATH,
        random_seed: int = _SEED,
        use_smote: bool = True,
        cv_folds: int = 5,
    ) -> None:
        self.model_path = Path(model_path)
        self.random_seed = random_seed
        self.use_smote = use_smote
        self.cv_folds = cv_folds

        self.models: dict[str, Any] = {}
        self.feature_names: list[str] = []
        self.metrics: dict[str, dict] = {}
        self.best_model_name: str = ""
        self.shap_explainer: Any = None
        self.shap_values: np.ndarray | None = None

    # ── Full pipeline ─────────────────────────────────────────────────────────

    def run_full_pipeline(self, features_csv: str) -> dict[str, Any]:
        """
        End-to-end: load data → SMOTE → train both models → evaluate →
        SHAP → save artefacts → return report dict.
        """
        logger.info("=" * 60)
        logger.info("Phase 2 — Model Training Pipeline")
        logger.info("=" * 60)

        # 1. Load feature matrix
        X_train, X_test, y_train, y_test = self._load_and_split(features_csv)

        # 2. SMOTE on training set only
        if self.use_smote:
            X_train, y_train = self._apply_smote(X_train, y_train)

        # 3. Train + cross-validate both models
        for name, config in self.MODEL_CONFIGS.items():
            self._train_model(name, config, X_train, y_train)

        # 4. Evaluate on test set
        for name in self.models:
            self.metrics[name] = self._evaluate(name, X_test, y_test)

        # 5. Pick best model by ROC-AUC
        self.best_model_name = max(
            self.metrics, key=lambda n: self.metrics[n]["roc_auc"]
        )
        logger.success(
            f"Best model: {self.best_model_name}  "
            f"(ROC-AUC={self.metrics[self.best_model_name]['roc_auc']:.4f})"
        )

        # 6. SHAP on best model
        best_model = self.models[self.best_model_name]
        self._compute_and_save_shap(best_model, X_test)

        # 7. Save plots
        self._save_roc_curves(X_test, y_test)
        self._save_pr_curves(X_test, y_test)
        self._save_calibration_curve(best_model, X_test, y_test)
        self._save_feature_importance(best_model)

        # 8. Persist artefacts
        self._save_artefacts(best_model)

        # 9. Write report
        report = self._build_report()
        report_path = self.model_path / "model_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.success(f"Model report saved → {report_path.resolve()}")

        self._print_summary()
        return report

    # ── Data loading ──────────────────────────────────────────────────────────

    def _load_and_split(
        self, features_csv: str
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        from src.features.engineer import FeatureEngineer
        from sklearn.model_selection import train_test_split

        df = pd.read_csv(features_csv)
        logger.info(f"Loaded feature matrix: {df.shape} from {features_csv}")

        fe = FeatureEngineer(random_seed=self.random_seed)
        feature_cols = [c for c in fe.get_feature_columns() if c in df.columns]
        self.feature_names = feature_cols

        # Fill macro NaNs with column medians (macro data may be missing)
        macro_cols = [c for c in feature_cols if c.startswith("macro_")]
        for col in macro_cols:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())

        X = df[feature_cols]
        y = df["default_12m"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=self.random_seed,
            stratify=y,
        )
        logger.info(
            f"Split: {len(X_train)} train / {len(X_test)} test  "
            f"| Default rate train={y_train.mean():.1%}  test={y_test.mean():.1%}"
        )
        return X_train, X_test, y_train, y_test

    # ── SMOTE ─────────────────────────────────────────────────────────────────

    def _apply_smote(
        self, X: pd.DataFrame, y: pd.Series
    ) -> tuple[pd.DataFrame, pd.Series]:
        logger.info(
            f"Applying SMOTE  |  before: {y.value_counts().to_dict()}"
        )
        smote = SMOTE(random_state=self.random_seed, k_neighbors=5)
        X_res, y_res = smote.fit_resample(X, y)
        X_res = pd.DataFrame(X_res, columns=self.feature_names)
        y_res = pd.Series(y_res, name="default_12m")
        logger.info(
            f"After SMOTE: {y_res.value_counts().to_dict()}  "
            f"({len(X_res)} total samples)"
        )
        return X_res, y_res

    # ── Training ──────────────────────────────────────────────────────────────

    def _train_model(
        self,
        name: str,
        config: dict,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> None:
        logger.info(f"Training {name} …")
        params = config["params"].copy()
        params["random_state"] = self.random_seed

        model = config["class"](**params)

        # Cross-validation
        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_seed
        )
        cv_results = cross_validate(
            model, X_train, y_train,
            cv=cv,
            scoring=["roc_auc", "average_precision"],
            n_jobs=-1,
        )
        cv_auc_mean = cv_results["test_roc_auc"].mean()
        cv_auc_std  = cv_results["test_roc_auc"].std()
        cv_ap_mean  = cv_results["test_average_precision"].mean()
        logger.info(
            f"  {name} CV ({self.cv_folds}-fold)  "
            f"ROC-AUC={cv_auc_mean:.4f} ± {cv_auc_std:.4f}  "
            f"PR-AUC={cv_ap_mean:.4f}"
        )

        # Final fit on full training set
        model.fit(X_train, y_train)
        self.models[name] = model

        # Store CV results for report
        if name not in self.metrics:
            self.metrics[name] = {}
        self.metrics[name]["cv_roc_auc_mean"] = round(float(cv_auc_mean), 4)
        self.metrics[name]["cv_roc_auc_std"]  = round(float(cv_auc_std), 4)
        self.metrics[name]["cv_pr_auc_mean"]  = round(float(cv_ap_mean), 4)

        logger.success(f"  {name} trained.")

    # ── Evaluation ────────────────────────────────────────────────────────────

    def _evaluate(
        self, name: str, X_test: pd.DataFrame, y_test: pd.Series
    ) -> dict[str, Any]:
        model = self.models[name]
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        roc_auc   = roc_auc_score(y_test, y_prob)
        pr_auc    = average_precision_score(y_test, y_prob)
        ks        = ks_statistic(y_test.values, y_prob)
        gini      = gini_coefficient(y_test.values, y_prob)
        brier     = brier_score_loss(y_test, y_prob)
        f1        = f1_score(y_test, y_pred)
        report    = classification_report(y_test, y_pred, output_dict=True)

        metrics = {
            **self.metrics.get(name, {}),   # keep CV metrics
            "roc_auc":        round(roc_auc, 4),
            "pr_auc":         round(pr_auc, 4),
            "ks_statistic":   round(ks, 4),
            "gini":           round(gini, 4),
            "brier_score":    round(brier, 4),
            "f1_score":       round(f1, 4),
            "classification_report": report,
        }

        logger.info(
            f"  {name} test  |  "
            f"ROC-AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}  "
            f"KS={ks:.4f}  Gini={gini:.4f}  Brier={brier:.4f}"
        )
        return metrics

    # ── SHAP ──────────────────────────────────────────────────────────────────

    def _compute_and_save_shap(
        self, model: Any, X_test: pd.DataFrame
    ) -> None:
        logger.info("Computing SHAP values …")
        self.model_path.mkdir(parents=True, exist_ok=True)

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_test)
        self.shap_values = shap_vals
        self.shap_explainer = explainer

        # ── Summary bar plot (mean |SHAP|) ────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 7))
        shap.summary_plot(
            shap_vals, X_test,
            plot_type="bar",
            show=False,
            max_display=20,
        )
        plt.title("SHAP Feature Importance (mean |SHAP value|)", fontsize=13)
        plt.tight_layout()
        fig.savefig(self.model_path / "shap_importance_bar.png", dpi=150)
        plt.close(fig)

        # ── Beeswarm plot (direction + magnitude) ─────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            shap_vals, X_test,
            plot_type="dot",
            show=False,
            max_display=20,
        )
        plt.title("SHAP Beeswarm — Feature Impact on Default Probability", fontsize=13)
        plt.tight_layout()
        fig.savefig(self.model_path / "shap_beeswarm.png", dpi=150)
        plt.close(fig)

        logger.success("SHAP plots saved.")

    # ── Plots ─────────────────────────────────────────────────────────────────

    def _save_roc_curves(
        self, X_test: pd.DataFrame, y_test: pd.Series
    ) -> None:
        fig, ax = plt.subplots(figsize=(8, 6))
        for name, model in self.models.items():
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = self.metrics[name]["roc_auc"]
            ax.plot(fpr, tpr, lw=2, label=f"{name}  (AUC={auc:.4f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves — SME Credit Risk Models")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(self.model_path / "roc_curves.png", dpi=150)
        plt.close(fig)
        logger.info("ROC curve plot saved.")

    def _save_pr_curves(
        self, X_test: pd.DataFrame, y_test: pd.Series
    ) -> None:
        fig, ax = plt.subplots(figsize=(8, 6))
        baseline = y_test.mean()
        for name, model in self.models.items():
            y_prob = model.predict_proba(X_test)[:, 1]
            prec, rec, _ = precision_recall_curve(y_test, y_prob)
            ap = self.metrics[name]["pr_auc"]
            ax.plot(rec, prec, lw=2, label=f"{name}  (AP={ap:.4f})")
        ax.axhline(baseline, color="k", linestyle="--", lw=1,
                   label=f"Baseline (prevalence={baseline:.2%})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curves — SME Credit Risk Models")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(self.model_path / "pr_curves.png", dpi=150)
        plt.close(fig)
        logger.info("PR curve plot saved.")

    def _save_calibration_curve(
        self, model: Any, X_test: pd.DataFrame, y_test: pd.Series
    ) -> None:
        y_prob = model.predict_proba(X_test)[:, 1]
        prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10)

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(prob_pred, prob_true, "s-", label=self.best_model_name, lw=2)
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title("Calibration Curve — Best Model")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(self.model_path / "calibration_curve.png", dpi=150)
        plt.close(fig)
        logger.info("Calibration curve saved.")

    def _save_feature_importance(self, model: Any) -> None:
        importances = model.feature_importances_
        fi = (
            pd.DataFrame({"feature": self.feature_names, "importance": importances})
            .sort_values("importance", ascending=True)
            .tail(20)
        )
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.barh(fi["feature"], fi["importance"], color="steelblue")
        ax.set_xlabel("Feature Importance (gain)")
        ax.set_title(f"Top 20 Feature Importances — {self.best_model_name}")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        fig.savefig(self.model_path / "feature_importance.png", dpi=150)
        plt.close(fig)
        logger.info("Feature importance plot saved.")

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_artefacts(self, best_model: Any) -> None:
        self.model_path.mkdir(parents=True, exist_ok=True)

        # Best model pickle
        model_file = self.model_path / f"{self.best_model_name}_credit_risk.pkl"
        with open(model_file, "wb") as f:
            pickle.dump(best_model, f)

        # Feature names
        features_file = self.model_path / "feature_names.json"
        with open(features_file, "w") as f:
            json.dump(self.feature_names, f, indent=2)

        # All models (for comparison)
        all_models_file = self.model_path / "all_models.pkl"
        with open(all_models_file, "wb") as f:
            pickle.dump(self.models, f)

        logger.success(f"Best model saved → {model_file.resolve()}")
        logger.success(f"Feature names saved → {features_file.resolve()}")

    # ── Report ────────────────────────────────────────────────────────────────

    def _build_report(self) -> dict[str, Any]:
        return {
            "best_model": self.best_model_name,
            "smote_applied": self.use_smote,
            "cv_folds": self.cv_folds,
            "random_seed": self.random_seed,
            "feature_count": len(self.feature_names),
            "models": {
                name: {k: v for k, v in m.items() if k != "classification_report"}
                for name, m in self.metrics.items()
            },
        }

    def _print_summary(self) -> None:
        logger.info("")
        logger.info("─" * 60)
        logger.info("  MODEL COMPARISON SUMMARY")
        logger.info("─" * 60)
        header = f"{'Model':<12} {'ROC-AUC':>8} {'PR-AUC':>8} {'KS':>8} {'Gini':>8} {'Brier':>8} {'F1':>8}"
        logger.info(header)
        logger.info("─" * 60)
        for name, m in self.metrics.items():
            marker = " ◀ best" if name == self.best_model_name else ""
            row = (
                f"{name:<12} "
                f"{m['roc_auc']:>8.4f} "
                f"{m['pr_auc']:>8.4f} "
                f"{m['ks_statistic']:>8.4f} "
                f"{m['gini']:>8.4f} "
                f"{m['brier_score']:>8.4f} "
                f"{m['f1_score']:>8.4f}"
                f"{marker}"
            )
            logger.info(row)
        logger.info("─" * 60)

    # ── Inference helpers ─────────────────────────────────────────────────────

    @classmethod
    def load_best(cls, model_path: str = _MODEL_PATH) -> "CreditRiskTrainer":
        """Load the best saved model + feature names for inference."""
        path = Path(model_path)
        report_file = path / "model_report.json"
        features_file = path / "feature_names.json"

        with open(report_file) as f:
            report = json.load(f)
        best_name = report["best_model"]

        model_file = path / f"{best_name}_credit_risk.pkl"
        with open(model_file, "rb") as f:
            model = pickle.load(f)

        with open(features_file) as f:
            feature_names = json.load(f)

        trainer = cls(model_path=model_path)
        trainer.models[best_name] = model
        trainer.best_model_name = best_name
        trainer.feature_names = feature_names
        logger.info(f"Loaded {best_name} from {model_file.resolve()}")
        return trainer

    def predict_proba_single(self, features: dict) -> dict[str, Any]:
        """
        Score a single application dict and return probability + SHAP explanation.

        Parameters
        ----------
        features : dict
            Keys must match self.feature_names.

        Returns
        -------
        dict with keys: probability_of_default, risk_tier, decision,
                        top_risk_factors
        """
        model = self.models[self.best_model_name]
        row = pd.DataFrame([features])[self.feature_names]

        prob = float(model.predict_proba(row)[0, 1])

        # Risk tiers
        if prob < 0.10:
            tier, decision = "very_low", "approve"
        elif prob < 0.20:
            tier, decision = "low", "approve"
        elif prob < 0.35:
            tier, decision = "medium", "review"
        elif prob < 0.50:
            tier, decision = "high", "decline"
        else:
            tier, decision = "very_high", "decline"

        # SHAP for this row
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(row)[0]
        top_factors = (
            pd.DataFrame({
                "feature": self.feature_names,
                "shap_value": shap_vals,
            })
            .assign(abs_shap=lambda d: d["shap_value"].abs())
            .sort_values("abs_shap", ascending=False)
            .head(5)
            .apply(
                lambda r: {
                    "feature": r["feature"],
                    "shap_value": round(r["shap_value"], 4),
                    "direction": "increases_risk" if r["shap_value"] > 0 else "decreases_risk",
                },
                axis=1,
            )
            .tolist()
        )

        return {
            "probability_of_default": round(prob, 4),
            "risk_tier": tier,
            "decision": decision,
            "top_risk_factors": top_factors,
        }


# ── CLI entry-point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    try:
        from config.settings import settings
        processed_path = settings.DATA_PROCESSED_PATH
        model_path = settings.MODEL_PATH
    except Exception:
        processed_path = "data/processed/"
        model_path = "models/"

    features_csv = Path(processed_path) / "sme_features.csv"

    if not features_csv.exists():
        logger.error(
            f"Feature matrix not found at {features_csv}. "
            "Run `python -m src.features.engineer` first."
        )
        sys.exit(1)

    trainer = CreditRiskTrainer(
        model_path=model_path,
        random_seed=42,
        use_smote=True,
        cv_folds=5,
    )
    report = trainer.run_full_pipeline(str(features_csv))

    print("\n" + "=" * 60)
    print("  FINAL REPORT")
    print("=" * 60)
    print(f"  Best model  : {report['best_model']}")
    for name, m in report["models"].items():
        print(f"\n  [{name}]")
        print(f"    CV ROC-AUC : {m.get('cv_roc_auc_mean', 'N/A')} ± {m.get('cv_roc_auc_std', 'N/A')}")
        print(f"    Test ROC-AUC: {m.get('roc_auc', 'N/A')}")
        print(f"    PR-AUC      : {m.get('pr_auc', 'N/A')}")
        print(f"    KS Statistic: {m.get('ks_statistic', 'N/A')}")
        print(f"    Gini        : {m.get('gini', 'N/A')}")
        print(f"    Brier Score : {m.get('brier_score', 'N/A')}")
        print(f"    F1 Score    : {m.get('f1_score', 'N/A')}")
    print("\n  Artefacts saved to:", Path(model_path).resolve())
